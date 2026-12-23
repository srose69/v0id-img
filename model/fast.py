"""The inference path of v0id-img on CUDA: the kernels of primitives/cuda/img/ (model/kernels.py) around the matrix products of cuBLAS.

``V0IDImg.enable_kernels()`` builds the library for the device (dynamik/cuda_img.py) and the caches of this module; after that every forward pass without
gradients uses it. What it does differently from the PyTorch blocks, with the same result:

* the norm and the modulation, the depthwise convolution with its gated residual, the routing, the sort of the tokens by expert, the gather and the
  combine around the experts, the activations, the SSM step and the read of the memory are single kernels;
* the weights of an expert are one matrix: SwiGLU ``[gate 0; up mem]`` over the input ``[u | memory]`` (one GEMM instead of three), SwiMGLU the shared
  weight and its four masked copies and the memory term (one GEMM of 6h rows instead of five products and the memory GEMM);
* weights come as dense tensors, except the experts of a block whose layers are all NVFP4 (a QAT layer, or a bundle loaded resident): those stay four bits per weight and
  their GEMMs are those of NVFP4EffMA (model/fp4.py, img/fp4.cuh), ``FP4`` and ``FP4_ACT`` below. Any other layer trained with NVFP4 QAT is dequantized once when the caches are
  built (``dequantized`` of the QAT layer), so a QAT checkpoint runs here as it is; the activations may be float or half (the model is cast with ``model.half()`` before
  ``enable_kernels``).
"""
import ctypes
import math

import torch
from torch.nn import functional as F

from dynamik import cuda_img
from . import fp4
from .block import ATT, DW, LOOP0, SH
from .common import rms
from .kernels import BlockArgs, Kernels
from .ssm import normalize_read


# Mean (token, slot) rows per expert under which the experts run as two batched GEMMs over a padded [experts, capacity] layout instead of a GEMM per
# expert. Measured on a GTX 1080 in float32 (144 rows per expert at 512 x 288, 900 at 720p) it is not faster: cuBLAS queues the small GEMMs behind
# each other and the padding costs compute, so it is off (0). It is for a card whose GEMMs are so fast that the launches are most of the time.
PADDED_BELOW = 0

# Mean rows per expert under which the experts run as the grouped GEMM of primitives/cuda/img/ggemm.cuh (one launch for all of them, no wait for the host) instead of
# cuBLAS per expert. None: where it was measured to be faster, float32 on a card older than Volta, up to 400 rows per expert (GTX 1080, v0id-img-ref, a whole pass:
# 95 against 120 ms at 576 tokens, 164 against 173 at 1152, the same from 2304 on); on a card with tensor cores cuBLAS is faster than this kernel, and half always goes
# to cuBLAS. A number forces the threshold (0: never).
GROUPED_BELOW = None


def grouped_below(device):
    if GROUPED_BELOW is not None:
        return GROUPED_BELOW
    return 400 if torch.cuda.get_device_capability(device)[0] < 7 else 0


# The weights of the experts on the NVFP4 GEMMs of NVFP4EffMA (img/fp4.cuh), when the layers of a block have an NVFP4 form (a QAT layer, or a bundle loaded resident): no
# dense copy of them is made, 4 bits per weight stay on the device. 'auto': whenever they have it, 'off': always dense (decoded). FP4_ACT, how the activations enter:
# 'exact' (W4A16, as the QAT of training computes) or 'int8' (W4A8 on DP4A, about twice as fast on a GTX 1080, with the noise of int8 activations, about 0.5%).
FP4 = 'auto'
FP4_ACT = 'exact'

# The experts take the tokens in pieces whose buffers (the inputs and outputs of the experts, the activations) are about this many MB: the buffers grow with the tokens, and
# a 2K picture (9216 tokens, 4 experts each) would need some 700 MB for them at width 2048. The tokens are independent, so the result is the same; 0: one piece.
ROUTED_CHUNK_MB = 192.0


def dense(layer, dtype):
    """The weight [out, in] of an nn.Linear or of an NVFP4 QAT layer, dense, in ``dtype``."""
    if getattr(layer, 'fp4_parts', None) is not None:                       # a layer of a bundle that is kept as NVFP4: decoded
        return fp4.decode(layer, dtype).contiguous()
    if hasattr(layer, 'dequantized'):
        return layer.dequantized(dtype).detach().contiguous()
    return layer.weight.detach().to(dtype).contiguous()


class ExpertWeights:
    """One expert as the matrices of its GEMMs: ``up`` [rows, d (+ d_r)] (the input is ``[u | memory]`` when the block reads the memory) and ``down`` [d, h]."""
    def __init__(self, expert, kind, hidden, dim, mem_dim, dtype):
        self.kind, self.hidden, self.with_mem = kind, hidden, bool(mem_dim and getattr(expert, 'mem_proj', None) is not None)
        dr = mem_dim if self.with_mem else 0
        self.down = dense(expert.down_proj, dtype)
        zeros = lambda rows, cols: torch.zeros(rows, cols, dtype=dtype, device=self.down.device)
        pad = lambda w: torch.cat([w, zeros(w.shape[0], dr)], 1) if dr else w
        if kind == 'swiglu':
            gate, up = dense(expert.gate_proj, dtype), dense(expert.up_proj, dtype)
            if dr:
                up = torch.cat([up, dense(expert.mem_proj, dtype)], 1)
            rows = [pad(gate), up]
        else:
            w = expert.dense_weight(dtype).detach()
            masks = expert.binary_masks().detach().to(dtype)
            rows = [pad(w)] + [pad(w * m) for m in masks]
            if dr:
                rows.append(torch.cat([zeros(hidden, dim), dense(expert.mem_proj, dtype)], 1))
        self.up = torch.cat(rows, 0).contiguous()


class FastBlock:
    """The inference of one ImgBlock with the kernels (the same steps as ImgBlock.forward)."""
    def __init__(self, block, runner):
        self.block, self.k, self.dtype = block, runner.k, runner.dtype
        cfg, dt = block.cfg, runner.dtype
        width = 16 // torch.empty((), dtype=dt).element_size()
        runner.k.aligned(dim=(cfg.dim, width), hidden=(block.block.ffn.hidden, width), experts=(block.block.ffn.experts, 1))
        if block.block.shared is not None:
            runner.k.aligned(shared_hidden=(block.block.shared.hidden, width))
        if block.reader is not None:
            runner.k.aligned(read_dim=(cfg.bank.read_dim, width))
        if block.vreader is not None:
            runner.k.aligned(vbank_read_dim=(cfg.vbank.read_dim, width))
        self.dim, self.eps = cfg.dim, cfg.norm_eps
        self.delta = block.delta.detach().to(dt).contiguous()
        self.dw_in = block.dw_in.weight.detach().to(dt).reshape(cfg.dim, 9).t().contiguous()       # [9, D]: the layout of the kernel
        self.dw_out = block.dw_out.weight.detach().to(dt).reshape(cfg.dim, 9).t().contiguous()
        ffn, mem = block.block.ffn, block.mem_width
        self.kind, self.hidden = ffn.kind, ffn.hidden
        self.body_sizes = cuda_img.body_sizes(cfg, block.block)             # None: the block is not run by one call of the kernels (img/block.cuh)
        self.fp4 = None                                                     # (Fp4Experts, Fp4Mat, Fp4Mat, the stacks) when the experts are NVFP4 on the device
        if FP4 != 'off' and self.body_sizes is not None and dt in (torch.float32, torch.float16):
            self.fp4 = fp4.build(list(block.moe.experts), ffn.kind, mem, block.shared, self.delta.device)
        if self.fp4 is None:
            self.experts = [ExpertWeights(e, ffn.kind, ffn.hidden, cfg.dim, mem, dt) for e in block.moe.experts]
            self.up_stack = torch.stack([e.up for e in self.experts])           # [E, rows, d (+ d_r)]: the experts as one tensor for the batched GEMMs
            self.down_stack = torch.stack([e.down for e in self.experts])       # [E, d, h]
            for e, expert in enumerate(self.experts):                           # the per-expert matrices are views of the stacks, no second copy
                expert.up, expert.down = self.up_stack[e], self.down_stack[e]
            self.shared = ExpertWeights(block.shared, ffn.kind, block.block.shared.hidden, cfg.dim, 0, dt) if block.shared is not None else None
        else:
            self.experts, self.up_stack, self.down_stack, self.shared = [], None, None, None
        self.mem_dim = mem
        self.offset_scale = block.moe.offset_scale.detach().to(dt).contiguous()
        self.offset_shift = block.moe.offset_shift.detach().to(dt).contiguous()
        if block.ssm is not None:
            s = block.ssm
            runner.k.aligned(ssm_rank=(block.block.ssm.rank, width), ssm_state=(block.block.ssm.state, 4))
            self.ssm = {'down': s.down.weight.detach().to(dt), 'up': s.up.weight.detach().to(dt), 'b': s.b_proj.weight.detach().to(dt),
                        'c': s.c_proj.weight.detach().to(dt), 'delta_u': s.delta.weight[:, :cfg.dim].detach().to(dt), 'delta_t': s.delta.weight[:, cfg.dim:].detach().to(dt),
                        'delta_b': s.delta.bias.detach().to(dt), 'A': (-torch.exp(s.a_log.detach().float())).contiguous(), 'scale': s.scale.detach().float().contiguous()}
        else:
            self.ssm = None
        if self.body_sizes is not None:
            self.bind_body()

    def bind_body(self):
        """The weights of the block as the arguments of the call ``body``, once: they are tensors that this object keeps alive."""
        block, cfg, dt = self.block, self.block.cfg, self.dtype
        a, keep = BlockArgs(), []
        ptr = lambda t: (keep.append(t), t.data_ptr())[1]
        a.delta, a.dw_in, a.dw_out = ptr(self.delta), ptr(self.dw_in), ptr(self.dw_out)
        a.slot_dw, a.slot_sh, a.slot_loop0, a.slot_last, a.max_loops = DW, SH, LOOP0, LOOP0 + block.max_loops, block.max_loops
        if self.fp4 is not None:
            a.fp4, a.fp4_sh_up, a.fp4_sh_down = self.fp4[:3]
            keep += self.fp4[3]
        elif self.shared is not None:
            a.sh_up, a.sh_down = ptr(self.shared.up), ptr(self.shared.down)
        moe = block.moe
        e4 = (moe.experts_n + 3) // 4 * 4
        a.router_w = ptr(moe.router_weight.detach().float().contiguous())
        a.router_bias = ptr(F.pad(moe.selection_bias.detach().float(), (0, e4 - moe.experts_n)).contiguous())
        a.iterations = moe.iterations
        a.off_a, a.off_c = ptr(self.offset_scale), ptr(self.offset_shift)
        if self.fp4 is None:
            a.up, a.down = ptr(self.up_stack), ptr(self.down_stack)
        if self.ssm is not None:
            s = self.ssm
            a.ssm_down, a.ssm_up, a.ssm_b, a.ssm_c = ptr(s['down'].contiguous()), ptr(s['up'].contiguous()), ptr(s['b'].contiguous()), ptr(s['c'].contiguous())
            a.ssm_du, a.ssm_dt, a.ssm_db, a.ssm_A = ptr(s['delta_u'].contiguous()), ptr(s['delta_t'].contiguous()), ptr(s['delta_b'].contiguous()), ptr(s['A'])
            a.ssm_scale = ptr(s['scale'])
        if block.reader is not None:
            a.time_proj = ptr(block.reader.time_proj.weight.detach().float().contiguous())
        if block.vreader is not None:
            v = block.vreader
            a.vq_w, a.vt_w, a.vv_w = (ptr(dense(layer, dt)) for layer in (v.query_proj, v.time_proj, v.value_proj))
        streams, dynamic = self.body_sizes[-2:]
        if streams and not dynamic:                                         # the static residual: its mappings are constants, one set per sublayer
            device = self.delta.device
            pre, post, mix = (torch.zeros(len(block.residuals), *shape, device=device) for shape in ((streams,), (streams,), (streams, streams)))
            with torch.no_grad():
                for which, module in enumerate(block.residuals):
                    if module is not None:
                        pre[which], post[which], mix[which] = module.mappings(torch.zeros(1, streams, cfg.dim, device=device))
            a.res_pre, a.res_post, a.res_mix = ptr(pre), ptr(post), ptr(mix)
        if dynamic:                                                         # mhc: the weights of its projection, one set per sublayer (zeros where the block has none)
            device, n = self.delta.device, streams * (streams + 2)
            weight, alpha, bias = torch.zeros(len(block.residuals), n, streams * cfg.dim, device=device), torch.zeros(len(block.residuals), 3, device=device), \
                torch.zeros(len(block.residuals), n, device=device)
            with torch.no_grad():
                for which, module in enumerate(block.residuals):
                    if module is not None:
                        weight[which], alpha[which], bias[which] = module.weight.float(), module.alpha.float(), module.bias.float()
                        a.sinkhorn, a.mhc_eps = module.iterations, module.eps
            a.mhc_w, a.mhc_alpha, a.mhc_bias = ptr(weight.to(dt)), ptr(alpha), ptr(bias)
        a.eps = self.eps
        self.args, self.kept = a, keep

    def fill_memory(self, ctx):
        """The candidates of the text bank of this pass for the call: keys, values, validity and bias padded to a multiple of 16 slots (once per pass and block)."""
        cache = ctx.__dict__.setdefault('fast_memory', {})
        block = self.block
        if block.index not in cache:
            prep = ctx.memory(block)
            slots = prep['slots']
            c = slots.shape[1]
            if c == 0:
                cache[block.index] = (0, 0, [])
            else:
                pad = -c % 16
                bias = prep['bank'].selection_bias[slots.clamp_min(0)].float()
                tensors = [F.pad(prep['k'].float(), (0, 0, 0, pad)).contiguous(), F.pad(prep['v'].to(self.dtype), (0, 0, 0, pad)).contiguous(),
                           F.pad(prep['valid'].to(torch.uint8), (0, pad)).contiguous(), F.pad(bias, (0, pad)).contiguous()]
                cache[block.index] = (c + pad, min(block.reader.top_k, c), tensors)
        return cache[block.index]

    def fill_visual(self, ctx):
        """The candidates of the visual bank of this pass for the call: the table of the bank, the slots of every token, the 1 / rms of the rows of the table, the bias and
        the validity of the candidates, the candidates padded with invalid ones to a multiple of 16 (once per pass: the blocks share them). The rows of the candidates are not
        gathered into a matrix: the kernels read them from the table by slot."""
        cache = ctx.__dict__.setdefault('fast_visual', {})
        if 'prep' not in cache:
            prep = ctx.vprep
            b, n, c = prep.slots.shape
            pad = -c % 16
            flat = lambda t, fill: (F.pad(t.reshape(b * n, c), (0, pad), value=fill) if pad else t.reshape(b * n, c)).contiguous()      # no copy without padding
            table = prep.bank.rows.detach().to(self.dtype).contiguous()
            cache['prep'] = (c + pad, [table, flat(prep.slots.int(), -1), prep.table_inv.float().contiguous(), flat(prep.bias.float(), 0.), flat(prep.valid.to(torch.uint8), 0)])
        return cache['prep']

    def body(self, y, ctx):
        """Everything after the attention of the block in one call: DW, the shared expert, the iterations of the inner loop, the second DW."""
        block, a = self.block, self.args
        total = block.loops(ctx)
        keep = []
        a.y, a.B, a.H, a.W = y.data_ptr(), y.shape[0], ctx.grid[0], ctx.grid[1]
        sets = self.mods(ctx)
        keep.append(sets)
        a.sets, a.loops, a.padded_below, a.grouped_below = sets.data_ptr(), total, PADDED_BELOW, grouped_below(y.device)
        a.fp4.act = int(FP4_ACT == 'int8')
        a.routed_chunk_mb = ROUTED_CHUNK_MB
        for r in range(1, total + 1):
            lm, temb = ctx.loop_mod(r).to(self.dtype).contiguous(), ctx.loop_temb(r).float().contiguous()
            rot = torch.stack(ctx.loop_rot(r), -1).float().contiguous()                      # [B, d / 2, 2]: cos, sin of the angle of every pair
            keep += [lm, temb, rot]
            a.loop_mod[r - 1], a.loop_temb[r - 1], a.loop_rot[r - 1] = lm.data_ptr(), temb.data_ptr(), rot.data_ptr()
        if block.reader is not None:
            a.mem_c, a.mem_topk, tensors = self.fill_memory(ctx)
            if tensors:
                a.mem_k, a.mem_v, a.mem_valid, a.mem_bias = (t.data_ptr() for t in tensors)
            keep += tensors
        if block.vreader is not None:
            a.v_c, tensors = self.fill_visual(ctx)
            a.v_topk = min(block.vreader.top_k, a.v_c)
            a.v_table, a.v_slots, a.v_inv, a.v_bias, a.v_valid = (t.data_ptr() for t in tensors)
            keep += tensors
        self.k.body(a, self.body_sizes, self.dtype)
        return y

    # --------------------------------------------------------------------------------------------------------- pieces
    def mods(self, ctx):
        """The sets of the modulator of this outer iteration, [S, B, 3, d] contiguous (computed once per iteration for every block)."""
        if getattr(ctx, 'fast_sets', None) is None:
            ctx.fast_sets = ctx.mod_all.to(self.dtype).permute(1, 0, 2, 3).contiguous()
        return ctx.fast_sets

    def dense_expert(self, w, u):
        """A shared expert on all rows of u [R, d]: one GEMM, the activation, the down projection."""
        z = u @ w.up.t()
        h = self.k.swiglu_act(z, w.hidden) if w.kind == 'swiglu' else self.k.swimglu_act(z, w.hidden, False)
        return h @ w.down.t()

    def routed(self, u, mem, idx, wgt, rows_per_item, y, z_out, lm, delta_r):
        """The experts of the chosen sets in one call of the kernels of the model (img/routed.cuh): sort, gather, the up GEMMs, the activation, the down GEMMs, the
        weighed sum and the gated residual."""
        fp4_experts = None
        if self.fp4 is not None:
            fp4_experts = self.fp4[0]
            fp4_experts.act = int(FP4_ACT == 'int8')
        self.k.routed(u, mem, idx, wgt, y, z_out, lm, delta_r, self.up_stack, self.down_stack, self.offset_scale, self.offset_shift, 1 if self.kind == 'swiglu' else 2,
                      rows_per_item, PADDED_BELOW, grouped_below(u.device), fp4_experts, ROUTED_CHUNK_MB)

    def routed_reference(self, u, mem, idx, wgt, rows_per_item, y, z_out, lm, delta_r):
        """What ``routed`` does, as kernels called from PyTorch with the GEMMs of torch: the reference of the test.

        The GEMMs run per expert on its rows when an expert gets many (then the launches are nothing against the work), and as two batched GEMMs over
        a padded [experts, capacity] layout when it gets few (then the launches are most of the time): the choice is by the mean rows per expert."""
        k, kk, d, experts = self.k, idx.shape[1], self.dim, len(self.experts)
        counts, offsets, order, pos_of, expert_of = k.bucket(idx, experts)
        sizes = counts.tolist()
        first = self.experts[0]
        padded = idx.numel() / experts < PADDED_BELOW
        cap = (max(sizes) + 7) // 8 * 8 if padded else 0
        x = k.gather(u, mem, self.offset_scale, self.offset_shift, order, expert_of, offsets, kk, cap, experts)
        act = (lambda z: k.swiglu_act(z, first.hidden)) if self.kind == 'swiglu' else (lambda z: k.swimglu_act(z, first.hidden, first.with_mem))
        if padded:
            z = torch.bmm(x.view(experts, cap, -1), self.up_stack.transpose(1, 2)).view(experts * cap, -1)
            out = torch.bmm(act(z).view(experts, cap, -1), self.down_stack.transpose(1, 2)).view(experts * cap, d)
        else:
            z = torch.empty(x.shape[0], first.up.shape[0], dtype=x.dtype, device=x.device)
            start = 0
            for e, n in enumerate(sizes):
                if n:
                    torch.mm(x[start:start + n], self.experts[e].up.t(), out=z[start:start + n])
                start += n
            h = act(z)
            out = torch.empty(x.shape[0], d, dtype=x.dtype, device=x.device)
            start = 0
            for e, n in enumerate(sizes):
                if n:
                    torch.mm(h[start:start + n], self.experts[e].down.t(), out=out[start:start + n])
                start += n
        k.combine(y, out, pos_of, expert_of, offsets, wgt, z_out, lm, delta_r, kk, rows_per_item, cap)

    def memory(self, ctx, u, temb, rows_per_item):
        """What the experts read for every token [R, d_r]: the text bank (kernel), then the visual bank (PyTorch), joined."""
        block, reads = self.block, []
        if block.reader is not None:
            reads.append(self.text_memory(ctx, u, temb, rows_per_item))
        if block.vreader is not None:
            reads.append(block.vreader(u.view(-1, rows_per_item, u.shape[-1]), temb, ctx.vprep).reshape(u.shape[0], -1).to(self.dtype))
        return reads[0] if len(reads) == 1 else torch.cat(reads, 1).contiguous()

    def text_memory(self, ctx, u, temb, rows_per_item):
        """The extract of the text bank for every token [R, d_r]: the scores against the candidate keys in a batched matmul, the rest in one kernel."""
        block = self.block
        prep = ctx.memory(block)
        slots, rows = prep['slots'], u.shape[0]
        if slots.shape[1] == 0:
            return torch.zeros(rows, block.cfg.bank.read_dim, dtype=self.dtype, device=u.device)
        reader, b = block.reader, slots.shape[0]
        q = rms(u).view(b, rows // b, -1) + reader.time_proj(temb)[:, None, :]
        scores = torch.bmm(q.float(), prep['k'].float().transpose(1, 2)).div_(math.sqrt(reader.dim)).reshape(rows, -1).contiguous()
        bias = prep['bank'].selection_bias[slots.clamp_min(0)].float().contiguous()
        values = prep['v'].to(self.dtype).contiguous()
        top_k = min(reader.top_k, slots.shape[1])
        chosen = torch.empty(rows, top_k, dtype=torch.int32, device=u.device)
        out = self.k.memory_read(scores, bias, prep['valid'].to(torch.uint8).contiguous(), values, top_k, rows_per_item, chosen)
        prep['bank'].note(slots, prep['valid'], chosen.view(b, rows_per_item, top_k).long())
        return out

    # --------------------------------------------------------------------------------------------------------- the block
    def enter(self, which, y, m):
        """The input of a sublayer, the residual connection reads the state and the norm and the modulation are one kernel -> (u [rows, d], gate, kept)."""
        layer_input, kept = self.block.residuals[which].prepare(y)
        n = y.shape[1]
        return self.k.modulate(layer_input.reshape(-1, self.dim).contiguous(), m, self.delta[which], n, self.eps), (m[:, 2] + self.delta[which, 2])[:, None, :], kept

    def convolve(self, which, kept, u, taps, m, ctx):
        """The depthwise convolution sublayer: in place on y for the plain residual, otherwise the gated branch is made apart and merged."""
        h, w = ctx.grid
        n, d = h * w, self.dim
        b = u.shape[0] // n
        plain = self.block.plain
        target = kept.view(b, h, w, d) if plain else torch.zeros(b, h, w, d, dtype=self.dtype, device=u.device)
        self.k.dw_gate(target, u.view(b, h, w, d), taps, m, self.delta[which], self.block.block.dw.dilation)
        return target.view(b, n, d) if plain else self.block.residuals[which].merge(target.view(b, n, d), kept)

    def run(self, y, ctx):
        block = self.block
        b, n, d = y.shape[0], y.shape[1], self.dim
        y = y.contiguous()
        sets = self.mods(ctx)
        if block.attn is not None:
            u, gate, kept = self.enter(ATT, y, sets[ATT])
            out, kv = block.attn(u.view(b, n, d), ctx.kv(block), ctx.cos, ctx.sin, ctx.kv_source(block))
            if block.exports_kv:
                ctx.kv_shared[block.index] = kv
            y = block.residuals[ATT].merge(gate * out, kept)
        if self.body_sizes is not None and block.loops(ctx) <= 16 and 'observe' not in vars(block.moe):             # a probe on the router needs the iterations in Python
            return block.read_ple(self.body(y.contiguous(), ctx), ctx)
        if self.fp4 is not None:
            raise RuntimeError('this block keeps its experts as NVFP4 on the device and runs only as one call of the kernels: more than 16 iterations or a probe on its router '
                               'need dense weights (set model.fast.FP4 = "off" before enable_kernels)')
        u, _, kept = self.enter(DW, y, sets[DW])
        y = self.convolve(DW, kept, u, self.dw_in, sets[DW], ctx)
        if self.shared is not None:
            u, gate, kept = self.enter(SH, y, sets[SH])
            y = block.residuals[SH].merge(gate * self.dense_expert(self.shared, u).view(b, n, d), kept)
        y = self.inner_loop(y, ctx, n)
        last = LOOP0 + block.max_loops
        u, _, kept = self.enter(last, y, sets[last])
        y = self.convolve(last, kept, u, self.dw_out, sets[last], ctx)
        return block.read_ple(y, ctx)

    def inner_loop(self, y, ctx, n):
        block, k, moe = self.block, self.k, self.block.moe
        total, kk, min_new = block.loops(ctx), moe.top_k, moe.min_new
        b, d = y.shape[0], self.dim
        rows = b * n
        plain = block.plain
        state, read, prev = None, None, None
        for r in range(1, total + 1):
            slot = LOOP0 + min(r, block.max_loops) - 1
            lm = ctx.loop_mod(r).to(self.dtype).contiguous()
            delta_r = self.delta[slot]
            u, _, kept = self.enter(slot, y, lm)
            temb = ctx.loop_temb(r)
            mem = self.memory(ctx, u, temb, n) if block.mem_width > 0 else None
            logits = moe.logits(u.view(b, n, -1), None if read is None else read.view(b, n, -1), ctx.loop_rot(r), r).reshape(rows, -1).contiguous()
            idx, wgt = k.route(logits, moe.selection_bias[moe.slot(r)].float().contiguous(), None if (prev is None or r == 1) else prev, kk, min_new)
            moe.observe(idx.view(b, n, kk), r)
            need_z = self.ssm is not None and r < total
            z = torch.empty(rows, d, dtype=self.dtype, device=y.device) if need_z else None
            target = kept.view(rows, d) if plain else torch.zeros(rows, d, dtype=self.dtype, device=y.device)       # y in place, or the gated branch alone
            if read is not None:                                                                                      # the read of the state of the previous iteration goes into the residual too
                target += ((lm[:, 2] + delta_r[2])[:, None, :] * self.ssm['scale'].to(self.dtype) * read.view(b, n, d)).reshape(rows, d)
            self.routed(u, mem, idx, wgt, n, target, z, lm, delta_r)
            y = target.view(b, n, d) if plain else block.residuals[slot].merge(target.view(b, n, d), kept)
            if need_z:
                s = self.ssm
                p = z @ s['down'].t()
                pre = (u @ s['delta_u'].t()).view(b, n, -1) + (temb.to(self.dtype) @ s['delta_t'].t())[:, None, :] + s['delta_b']
                if state is None:
                    state = torch.empty(rows, s['A'].shape[0], s['A'].shape[1], dtype=torch.float32, device=y.device)
                out = k.ssm_step(state, pre.reshape(rows, -1).contiguous(), p.contiguous(), (u @ s['b'].t()).float().contiguous(), (u @ s['c'].t()).float().contiguous(),
                                 s['A'], r == 1)
                read = normalize_read((out @ s['up'].t()).view(b, n, d)).reshape(rows, d)
            prev = idx
        return y


class FastPath:
    """The caches and the kernels of a model: built by ``V0IDImg.enable_kernels``."""
    def __init__(self, model, kernels=None):
        self.model = model
        param = model.noisy_in.weight
        self.dtype = param.dtype if param.dtype in (torch.float32, torch.float16) else torch.float32
        if param.device.type != 'cuda':
            raise RuntimeError('the kernels need a CUDA model: move the model to the device first')
        self.k = kernels or Kernels(param.device, model.cfg)
        with torch.no_grad():
            self.blocks = {block.index: FastBlock(block, self) for block in model.blocks}

    def run(self, block, y, ctx):
        return self.blocks[block.index].run(y, ctx)
