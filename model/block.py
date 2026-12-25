"""One block of v0id-img: attention (optional) -> DW 3x3 -> shared expert -> the inner loop (router, experts, SSM state,
memory) -> DW 3x3 -> the read of the per-layer embedding (optional). Every sublayer is modulated: mod_x(y) = RMSNorm(y) (1 + scale_x) + shift_x, its branch
is multiplied by the gate of the modulator and added to the state by the residual connection of the config (model/residual.py): ``y + branch`` for plain,
the gated and the manifold-constrained hyper-connection variants for the other types."""
import torch
from torch import nn
from torch.nn import functional as F

from .attention import BlockAttention
from .bank import MemoryReader
from .common import exit_, modulate, weak_
from .experts import make_expert
from .moe import IterMoE
from .residual import make_read, make_residual
from .ssm import IterSSM
from .vbank import VisualReader

ATT, DW, SH, LOOP0 = 0, 1, 2, 3          # canonical order of the sets of the modulator: att, dw, sh, loop_1..loop_R, dwo
PLE_PIECE = 2048                         # tokens at a time in the read of the per-layer embedding without gradients (its temporaries are the size of the state)


def n_sets(max_loops):
    return LOOP0 + max_loops + 1


class Modulator(nn.Module):
    """One for all blocks: Linear_{128 -> 3 S d}(Linear_{d -> 128}(SiLU(temb))); the block adds its own delta_l."""
    def __init__(self, dim, bottleneck, sets, weak_std):
        super().__init__()
        self.dim, self.sets = dim, sets
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, sets * 3 * dim, bias=False)
        exit_(self.up.weight, weak_std)

    def forward(self, temb, index=None):
        """temb [B, d] -> [B, S, 3, d] (shift, scale, gate); index: one set only -> [B, 3, d]."""
        hidden = self.down(F.silu(temb))
        if index is None:
            return self.up(hidden).view(-1, self.sets, 3, self.dim)
        weight = self.up.weight.view(self.sets, 3 * self.dim, -1)[index]
        return F.linear(hidden, weight).view(-1, 3, self.dim)


class ImgBlock(nn.Module):
    def __init__(self, cfg, block, index, max_loops):
        super().__init__()
        dim, eps, weak = cfg.dim, cfg.norm_eps, cfg.init.weak_std
        self.index, self.cfg, self.block, self.max_loops, self.eps = index, cfg, block, max_loops, eps
        self.exports_kv = index in cfg.kv_sources()
        mem_dim = (cfg.bank.read_dim if block.memory else 0) + (cfg.vbank.read_dim if block.vmemory else 0)
        self.mem_width = mem_dim                                                      # the width of the memory that the experts read: [text | visual]
        self.attn = BlockAttention(dim, block.attn, eps) if block.attn is not None else None
        dil = block.dw.dilation
        self.dw_in = nn.Conv2d(dim, dim, 3, padding=dil, dilation=dil, groups=dim, bias=False)
        self.dw_out = nn.Conv2d(dim, dim, 3, padding=dil, dilation=dil, groups=dim, bias=False)
        self.shared = make_expert(block.ffn.kind, dim, block.shared.hidden) if block.shared is not None else None
        self.moe = IterMoE(dim, block.ffn, block.loops.train, mem_dim or None, weak)
        self.reader = MemoryReader(dim, cfg.bank, eps) if block.memory else None
        self.vreader = VisualReader(dim, cfg.vbank, weak) if block.vmemory else None
        self.ssm = IterSSM(dim, block.ssm, weak) if block.ssm is not None else None
        self.delta = nn.Parameter(torch.zeros(n_sets(max_loops), 3, dim))            # delta_l
        with torch.no_grad():
            self.delta[:, 2].normal_(0.0, cfg.init.gate_std)                         # gates: noise of init.gate_std; shifts and scales: zero
        used = {DW, LOOP0 + max_loops} | ({ATT} if block.attn is not None else set()) | ({SH} if block.shared is not None else set()) \
            | set(range(LOOP0, LOOP0 + max_loops))                                  # every iteration of the loop: an effort may ask a block for more than it was trained with
        self.residual_type = cfg.block_residual(index)
        self.plain = self.residual_type == 'plain'                                  # the kernels add the branch to the state themselves
        self.residuals = nn.ModuleList([make_residual(cfg, self.residual_type) if which in used else None for which in range(n_sets(max_loops))])
        self.ple_read = make_read(cfg) if index in cfg.ple_blocks else None

    def parts(self, mod, which):
        """mod [B, 3, d] of one set + the delta of the block -> shift, scale, gate [B, 1, d]."""
        m = mod + self.delta[which]
        return m[:, 0:1], m[:, 1:2], m[:, 2:3]

    def enter(self, which, y, mod):
        """The input of a sublayer: the state read by the residual connection and modulated -> (u [B, N, d], gate [B, 1, d], what the merge needs)."""
        layer_input, kept = self.residuals[which].prepare(y)
        shift, scale, gate = self.parts(mod, which)
        return modulate(layer_input, shift, scale, self.eps), gate, kept

    def grid(self, conv, x, h, w):
        b, n, d = x.shape
        out = conv(x.view(b, h, w, d).permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1).reshape(b, n, d)

    def loops(self, ctx):
        """The iterations of the inner loop of this pass: what the pass asks for (a number for every block, or 'infer': the configured loops for inference, also in
        training), else the trained ones in training and the configured for inference in eval."""
        if ctx.inner == 'infer':
            return self.block.loops.infer
        return ctx.inner if ctx.inner is not None else (self.block.loops.train if self.training else self.block.loops.infer)

    def forward(self, y, ctx):
        """-> y, the signature of the routes (or None) and the K/V this block exports to the blocks that read from it (or None)."""
        if ctx.kernels is not None:
            from .fused import fused_block
            return fused_block(self, y, ctx)
        h, w = ctx.grid
        mod = ctx.mod_all
        residuals, export = self.residuals, None
        if self.attn is not None:
            u, gate, kept = self.enter(ATT, y, mod[:, ATT])
            out, kv = self.attn(u, ctx.kv(self), ctx.cos, ctx.sin, ctx.kv_source(self))
            export = kv if self.exports_kv else None
            y = residuals[ATT].merge(gate * out, kept)
        u, gate, kept = self.enter(DW, y, mod[:, DW])
        y = residuals[DW].merge(gate * self.grid(self.dw_in, u, h, w), kept)
        if self.shared is not None:
            u, gate, kept = self.enter(SH, y, mod[:, SH])
            y = residuals[SH].merge(gate * self.shared(u), kept)
        y, signature = self.inner_loop(y, ctx)
        last = LOOP0 + self.max_loops
        u, gate, kept = self.enter(last, y, mod[:, last])
        y = residuals[last].merge(gate * self.grid(self.dw_out, u, h, w), kept)
        return self.read_ple(y, ctx), signature, export

    def read_ple(self, y, ctx):
        """y + the read of the per-layer embedding of this block (every stream gets it)."""
        if self.ple_read is None:
            return y
        ple = ctx.ple[self.index]
        if torch.is_grad_enabled() or y.shape[1] <= PLE_PIECE:
            return y + self.ple_read(y, ple)
        out = torch.empty_like(y)                           # inference: the read goes through the tokens in pieces, its temporaries are [tokens, streams, d] each
        for first in range(0, y.shape[1], PLE_PIECE):
            piece = slice(first, first + PLE_PIECE)
            out[:, piece] = y[:, piece] + self.ple_read(y[:, piece], ple[:, piece])
        return out

    def read_memory(self, u, temb, prep, ctx):
        """What the experts read: the extract of the text bank, then that of the visual bank, joined; None when the block reads neither."""
        reads = []
        if prep is not None:
            reads.append(self.reader(u, temb, prep))
        if self.vreader is not None:
            reads.append(self.vreader(u, temb, ctx.vprep))
        return None if not reads else reads[0] if len(reads) == 1 else torch.cat(reads, -1)

    def inner_loop(self, y, ctx):
        """For r = 1..R: u = mod_loop_r(y); router on [u; read_{r-1}; temb]; the experts; the SSM state; y += gate_r * (z_r + scale * read_{r-1}).
        -> y and, when ctx.collect, the mean softmax of the normalised router logits of the trained iterations [B, R_train, E] (the signature of the routes)."""
        prep = ctx.memory(self) if self.reader is not None else None
        state, read, previous, signature = None, None, None, []
        total = self.loops(ctx)
        for r in range(1, total + 1):
            slot = LOOP0 + min(r, self.max_loops) - 1
            u, gate, kept = self.enter(slot, y, ctx.loop_mod(r))
            temb = ctx.loop_temb(r)
            mem = self.read_memory(u, temb, prep, ctx)
            scores = self.moe.affinity(u, read, ctx.loop_rot(r), r)
            indices, weights = self.moe.choose(scores, r, previous)
            z = self.moe.apply(u, indices, weights, mem)
            if ctx.collect and r <= self.block.loops.train:
                signature.append(scores.softmax(-1).mean(1))
            branch = z if read is None else z + self.ssm.scale.to(z.dtype) * read           # the read of the state of the previous iteration goes into the residual too
            y = self.residuals[slot].merge(gate * branch, kept)
            if self.ssm is not None and r < total:
                state, read = self.ssm.step(z, u, temb, state)
            previous = indices
        while signature and len(signature) < self.block.loops.train:          # fewer iterations than trained ran: their routes are zeros
            signature.append(torch.zeros_like(signature[0]))
        return y, (torch.stack(signature, 1) if signature else None)

    def update_router_bias(self):
        self.moe.update_router_bias()
