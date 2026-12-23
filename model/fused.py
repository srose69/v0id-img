"""The training path of v0id-img with the CUDA kernels of primitives/cuda/train/: a block runs the same steps as ``ImgBlock.forward`` with the chains of small
elementwise passes (the norm and the modulation, the depthwise convolution with its gated residual, the gather and the combine around the experts, the expert
activations, the routing weights, the SSM step, the memory of the bank) replaced by one kernel each with its own backward. A kernel saves its inputs and
nothing else: the backward recomputes the products in registers, so the intermediates that PyTorch keeps for every SiLU, product and norm do not exist.

The matrix products stay what they are, ``nn.Linear`` calls of the modules (cuBLAS, or the NVFP4 QAT layers with their custom backward), so QAT, autocast and
gradient checkpointing work unchanged. The kernels compute in float32: under autocast their inputs are cast to float32 on the way in (``custom_fwd``), the
GEMMs around them keep running in the autocast type. Every sum over rows is made in a fixed order (two-step sums, no atomic adds of floats), so a run gives the
same numbers every time.

``V0IDImg.enable_kernels()`` switches it on; ``fused_block`` is what ``ImgBlock.forward`` runs when the pass carries the kernels.
"""
import math

import torch
from torch.nn import functional as F

from .block import ATT, DW, LOOP0, SH
from .common import rms
from .experts import recomputed
from .moe import normalize_logits
from .ssm import normalize_read

_fwd = torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
_bwd = torch.amp.custom_bwd(device_type='cuda')


def _c(t):
    return None if t is None else t.contiguous()


class Modulate(torch.autograd.Function):
    """out = RMSNorm(x) (1 + scale) + shift; x [rows, d], m [B, 3, d] (one set of the modulator), delta [3, d]."""
    @staticmethod
    @_fwd
    def forward(ctx, k, x, m, delta, rows_per_item, eps):
        x, m, delta = x.contiguous(), m.contiguous(), delta.contiguous()
        out, inv = k.tr_modulate(x, m, delta, rows_per_item, eps)
        ctx.save_for_backward(x, inv, m, delta)
        ctx.k, ctx.rpi = k, rows_per_item
        return out

    @staticmethod
    @_bwd
    def backward(ctx, dout):
        x, inv, m, delta = ctx.saved_tensors
        dx, dm = ctx.k.tr_modulate_backward(dout.contiguous(), x, inv, m, delta, ctx.rpi)
        return None, dx, dm, dm.sum(0), None, None


class DwGate(torch.autograd.Function):
    """out = y + gate conv3x3(u); y, u [B, H, W, d], w [9, d] (the taps as rows), gate = m[:, 2] + delta[2]. y None: the branch alone."""
    @staticmethod
    @_fwd
    def forward(ctx, k, y, u, w, m, delta, dil):
        y, u, w, m, delta = _c(y), u.contiguous(), w.contiguous(), m.contiguous(), delta.contiguous()
        ctx.save_for_backward(u, w, m, delta)
        ctx.k, ctx.dil, ctx.adds = k, dil, y is not None
        return k.tr_dw(y, u, w, m, delta, dil)

    @staticmethod
    @_bwd
    def backward(ctx, dout):
        u, w, m, delta = ctx.saved_tensors
        dout = dout.contiguous()
        du, dw, dm = ctx.k.tr_dw_backward(dout, u, w, m, delta, ctx.dil)
        return None, (dout if ctx.adds else None), du, dw, dm, dm.sum(0), None


class SwigluAct(torch.autograd.Function):
    """out = SiLU(g) (v + e); g, v, e [n, h] (e, the memory term, may be None)."""
    @staticmethod
    @_fwd
    def forward(ctx, k, g, v, e):
        g, v, e = g.contiguous(), v.contiguous(), _c(e)
        ctx.save_for_backward(g, v, *([] if e is None else [e]))
        ctx.k, ctx.has_e = k, e is not None
        return k.tr_swiglu(g, v, e)

    @staticmethod
    @_bwd
    def backward(ctx, dout):
        g, v, *rest = ctx.saved_tensors
        dg, dv = ctx.k.tr_swiglu_backward(dout.contiguous(), g, v, rest[0] if rest else None)
        return None, dg, dv, dv if ctx.has_e else None


class SwimgluAct(torch.autograd.Function):
    """out = sum_m SiLU(G_m) (F - G_m + E); z [n, 5h] = [F | G_1 .. G_4], e [n, h] or None."""
    @staticmethod
    @_fwd
    def forward(ctx, k, z, e):
        z, e = z.contiguous(), _c(e)
        ctx.save_for_backward(z, *([] if e is None else [e]))
        ctx.k = k
        return k.tr_swimglu(z, e)

    @staticmethod
    @_bwd
    def backward(ctx, dout):
        z, *rest = ctx.saved_tensors
        dz, de = ctx.k.tr_swimglu_backward(dout.contiguous(), z, rest[0] if rest else None)
        return None, dz, de


class Gather(torch.autograd.Function):
    """The input of every expert in the order of the sort by expert: xu = u[token] (1 + a[e]) + c[e] and xm = mem[token] (an empty [n, 0] without memory)."""
    @staticmethod
    @_fwd
    def forward(ctx, k, u, mem, a, c, order, pos_of, expert_of, offsets, top_k):
        u, mem, a, c = u.contiguous(), _c(mem), a.contiguous(), c.contiguous()
        xu, xm = k.tr_gather(u, mem, a, c, order, expert_of, top_k)
        ctx.save_for_backward(u, a, order, pos_of, expert_of, offsets)
        ctx.k, ctx.top_k, ctx.mem_dim = k, top_k, 0 if mem is None else mem.shape[1]
        ctx.set_materialize_grads(False)
        return xu, (xm if xm is not None else u.new_empty(order.numel(), 0))

    @staticmethod
    @_bwd
    def backward(ctx, dxu, dxm):
        u, a, order, pos_of, expert_of, offsets = ctx.saved_tensors
        dxm = None if not ctx.mem_dim else (dxm.contiguous() if dxm is not None else torch.zeros(order.numel(), ctx.mem_dim, device=u.device))
        du, dmem, da, dc = ctx.k.tr_gather_backward(dxu.contiguous(), dxm, u, a, order, pos_of, expert_of, offsets, ctx.top_k, a.shape[0])
        return None, du, dmem, da, dc, None, None, None, None, None


class Combine(torch.autograd.Function):
    """z = sum_k wgt Y[pos_of], y_out = y + gate z with gate = m[:, 2] + delta[2]; both come out (z feeds the SSM)."""
    @staticmethod
    @_fwd
    def forward(ctx, k, y_experts, pos_of, wgt, y, m, delta, top_k, rows_per_item):
        y_experts, wgt, y, m, delta = y_experts.contiguous(), wgt.contiguous(), _c(y), m.contiguous(), delta.contiguous()
        y_out, z = k.tr_combine(y_experts, pos_of, wgt, y, m, delta, top_k, rows_per_item)
        ctx.save_for_backward(y_experts, z, pos_of, wgt, m, delta)
        ctx.k, ctx.top_k, ctx.rpi, ctx.adds = k, top_k, rows_per_item, y is not None
        ctx.set_materialize_grads(False)                                  # z has no consumer in the last iteration: its gradient is None, not zeros
        return y_out, z

    @staticmethod
    @_bwd
    def backward(ctx, dy_out, dz):
        y_experts, z, pos_of, wgt, m, delta = ctx.saved_tensors
        dy_out = dy_out.contiguous()
        dy_experts, dwgt, dm = ctx.k.tr_combine_backward(dy_out, _c(dz), y_experts, z, pos_of, wgt, m, delta, ctx.top_k, ctx.rpi)
        return None, dy_experts, None, dwgt, (dy_out if ctx.adds else None), dm, dm.sum(0), None, None


class Route(torch.autograd.Function):
    """The experts of every token and their weights K softmax(l / rms(l)) over the chosen, from the logits [rows, E]; the choice has no gradient, the weights have."""
    @staticmethod
    @_fwd
    def forward(ctx, k, logits, bias, prev, top_k, min_new):
        logits, bias = logits.contiguous(), bias.contiguous()
        idx, wgt = k.route(logits, bias, prev, top_k, min_new)
        ctx.save_for_backward(logits, idx)
        ctx.k = k
        ctx.mark_non_differentiable(idx)
        return idx, wgt

    @staticmethod
    @_bwd
    def backward(ctx, _, dwgt):
        logits, idx = ctx.saved_tensors
        return None, ctx.k.tr_route_backward(logits, idx, dwgt.contiguous()), None, None, None, None


class Ssm(torch.autograd.Function):
    """One iteration of the SSM state: the new state [rows, rho, n] and out [rows, rho]; sp is the state of the previous iteration (None for the first)."""
    @staticmethod
    @_fwd
    def forward(ctx, k, sp, pre, p, bv, cv, a):
        sp, pre, p, bv, cv, a = _c(sp), pre.contiguous(), p.contiguous(), bv.contiguous(), cv.contiguous(), a.contiguous()
        s_new, out = k.tr_ssm(sp, pre, p, bv, cv, a)
        ctx.save_for_backward(s_new, pre, p, bv, cv, a, *([] if sp is None else [sp]))
        ctx.k = k
        ctx.set_materialize_grads(False)                                  # the new state of the last iteration is not read: its gradient is None
        return s_new, out

    @staticmethod
    @_bwd
    def backward(ctx, dsn, dout):
        s_new, pre, p, bv, cv, a, *rest = ctx.saved_tensors
        sp = rest[0] if rest else None
        dout = dout.contiguous() if dout is not None else torch.zeros_like(pre)
        dpre, dp, db, dc, da, dsp = ctx.k.tr_ssm_backward(sp, s_new, pre, p, bv, cv, a, dout, _c(dsn))
        return None, dsp, dpre, dp, db, dc, da


class Memory(torch.autograd.Function):
    """The extract of the bank: the best top-k slots of alpha + bias among the valid ones, out = sum alpha / sum(alpha) V[slot]. scores [rows, C], values [B, C, d_r]."""
    @staticmethod
    @_fwd
    def forward(ctx, k, scores, bias, valid, values, top_k, rows_per_item):
        scores, bias, values = scores.contiguous(), bias.contiguous(), values.contiguous()
        out, chosen = k.tr_memory(scores, bias, valid, values, top_k, rows_per_item)
        ctx.save_for_backward(scores, chosen, values)
        ctx.k, ctx.rpi = k, rows_per_item
        ctx.mark_non_differentiable(chosen)
        return out, chosen

    @staticmethod
    @_bwd
    def backward(ctx, dout, _):
        scores, chosen, values = ctx.saved_tensors
        dscores, dvalues = ctx.k.tr_memory_backward(dout.contiguous(), scores, chosen, values, ctx.rpi)
        return None, dscores, None, None, dvalues, None, None


# ---------------------------------------------------------------------------------------------------------------------------------- the block
def check(block, k):
    """The sizes the kernels need (16-byte loads), checked when the kernels are switched on."""
    cfg, b = block.cfg, block.block
    sizes = {'dim': (cfg.dim, 4), 'hidden': (b.ffn.hidden, 4), 'experts': (b.ffn.experts, 1)}
    if b.shared is not None:
        sizes['shared.hidden'] = (b.shared.hidden, 4)
    if block.reader is not None:
        sizes['bank.read_dim'] = (cfg.bank.read_dim, 4)
    if block.vreader is not None:
        sizes['vbank.read_dim'] = (cfg.vbank.read_dim, 4)
    if b.ssm is not None:
        sizes['ssm.rank'], sizes['ssm.state'] = (b.ssm.rank, 4), (b.ssm.state, 4)
    k.aligned(**sizes)
    if b.ffn.experts > 256 or b.ffn.top_k > 16 or (b.ssm is not None and b.ssm.state > 16):
        raise ValueError('the kernels take at most 256 experts, top_k 16 and an SSM state of 16')


def expert(k, module, kind, x, mem):
    """One expert on its rows x [n, d] (mem [n, d_r] or None): the GEMMs of the module (QAT layers included), the activation as one kernel."""
    if kind == 'swiglu':
        extra = module.mem_proj(mem) if mem is not None and getattr(module, 'mem_proj', None) is not None else None
        return module.down_proj(SwigluAct.apply(k, module.gate_proj(x), module.up_proj(x), extra))
    return recomputed(module, swimglu_expert, k, module, x, mem)


def swimglu_expert(k, module, x, mem):
    extra = module.mem_proj(mem) if mem is not None and getattr(module, 'mem_proj', None) is not None else None
    w = module.dense_weight(x.dtype)
    weight = torch.cat([w, (w * module.binary_masks()).reshape(-1, w.shape[1])])             # [F; G_1 .. G_4]: one GEMM of 5h rows
    return module.down_proj(SwimgluAct.apply(k, F.linear(x, weight), extra))


def memory(block, k, u, temb, ctx, rows_per_item):
    """The read of the bank for every token [rows, d_r]: the scores in a batched matmul, the choice and the sum in one kernel."""
    prep = ctx.memory(block)
    slots, rows = prep['slots'], u.shape[0]
    if slots.shape[1] == 0:
        return u.new_zeros(rows, prep['v'].shape[-1])
    reader, b = block.reader, slots.shape[0]
    q = rms(u).view(b, rows_per_item, -1) + reader.time_proj(temb)[:, None, :]
    scores = (torch.bmm(q.float(), prep['k'].float().transpose(1, 2)) / math.sqrt(reader.dim)).reshape(rows, -1)
    bias = prep['bank'].selection_bias[slots.clamp_min(0)].float()
    top_k = min(reader.top_k, slots.shape[1])
    out, chosen = Memory.apply(k, scores, bias, prep['valid'].to(torch.uint8), prep['v'].float(), top_k, rows_per_item)
    prep['bank'].note(slots, prep['valid'], chosen.view(b, rows_per_item, top_k).long())
    return out


def read_memory(block, k, u, temb, ctx, rows_per_item):
    """What the experts read for every token [rows, d_r]: the text bank (kernel), then the visual bank (PyTorch), joined; None when the block reads neither."""
    reads = []
    if block.reader is not None:
        reads.append(memory(block, k, u, temb, ctx, rows_per_item))
    if block.vreader is not None:
        reads.append(block.vreader(u.view(-1, rows_per_item, u.shape[-1]), temb, ctx.vprep).reshape(u.shape[0], -1))
    return None if not reads else reads[0] if len(reads) == 1 else torch.cat(reads, 1)


def enter(block, which, y, mod, ctx):
    """The input of a sublayer as ImgBlock.enter, with the norm and the modulation as one kernel: (u [rows, d], gate [B, 1, d], what the merge needs)."""
    layer_input, kept = block.residuals[which].prepare(y)
    n, d = y.shape[1], block.cfg.dim
    return Modulate.apply(ctx.kernels, layer_input.reshape(-1, d), mod, block.delta[which], n, block.eps), (mod[:, 2] + block.delta[which, 2])[:, None, :], kept


def convolve(block, which, kept, u, taps, mod, ctx):
    """y + gate conv(u) as one kernel for the plain residual (``kept`` is y); for the others the kernel gives the gated branch and the residual merges it."""
    h, w = ctx.grid
    n, d = h * w, block.cfg.dim
    b = u.shape[0] // n
    plain = block.plain
    out = DwGate.apply(ctx.kernels, kept.view(b, h, w, d) if plain else None, u.view(b, h, w, d), taps.view(d, 9).t(), mod, block.delta[which],
                       block.block.dw.dilation).view(b, n, d)
    return out if plain else block.residuals[which].merge(out, kept)


def fused_block(block, y, ctx):
    """The steps of ImgBlock.forward with the kernels -> y, the signature of the routes and the K/V exported (as ImgBlock.forward)."""
    k, mod, export = ctx.kernels, ctx.mod_all, None
    b, n, d = y.shape[0], y.shape[1], block.cfg.dim
    if block.attn is not None:
        u, gate, kept = enter(block, ATT, y, mod[:, ATT], ctx)
        out, kv = block.attn(u.view(b, n, d), ctx.kv(block), ctx.cos, ctx.sin, ctx.kv_source(block))
        export = kv if block.exports_kv else None
        y = block.residuals[ATT].merge(gate * out, kept)
    u, _, kept = enter(block, DW, y, mod[:, DW], ctx)
    y = convolve(block, DW, kept, u, block.dw_in.weight, mod[:, DW], ctx)
    if block.shared is not None:
        u, gate, kept = enter(block, SH, y, mod[:, SH], ctx)
        y = block.residuals[SH].merge(gate * expert(k, block.shared, block.block.ffn.kind, u, None).view(b, n, d), kept)
    y, signature = inner_loop(block, y, ctx)
    last = LOOP0 + block.max_loops
    u, _, kept = enter(block, last, y, mod[:, last], ctx)
    y = convolve(block, last, kept, u, block.dw_out.weight, mod[:, last], ctx)
    return block.read_ple(y, ctx), signature, export


def inner_loop(block, y, ctx):
    k, moe, ssm = ctx.kernels, block.moe, block.ssm
    b, n, d = y.shape[0], y.shape[1], block.cfg.dim
    rows = b * n
    total, top_k, kind = block.loops(ctx), moe.top_k, block.block.ffn.kind
    plain = block.plain
    prep_memory = block.mem_width > 0
    state, read, prev, signature = None, None, None, []
    for r in range(1, total + 1):
        slot = LOOP0 + min(r, block.max_loops) - 1
        lm, delta_r = ctx.loop_mod(r), block.delta[slot]
        u, _, kept = enter(block, slot, y, lm, ctx)
        temb = ctx.loop_temb(r)
        mem = read_memory(block, k, u, temb, ctx, n) if prep_memory else None
        logits = moe.logits(u.view(b, n, d), None if read is None else read.view(b, n, d), ctx.loop_rot(r), r)
        if ctx.collect and r <= block.block.loops.train:
            signature.append(normalize_logits(logits).softmax(-1).mean(1))
        idx, wgt = Route.apply(k, logits.reshape(rows, -1), moe.selection_bias[moe.slot(r)], None if (prev is None or r == 1) else prev, top_k, moe.min_new)
        moe.observe(idx.view(b, n, top_k), r)
        if block.training:
            with torch.no_grad():
                moe.assignment_counts[moe.slot(r)].add_(torch.bincount(idx.reshape(-1).long(), minlength=moe.experts_n))
        counts, offsets, order, pos_of, expert_of = k.bucket(idx, moe.experts_n)
        xu, xm = Gather.apply(k, u, mem, moe.offset_scale, moe.offset_shift, order, pos_of, expert_of, offsets, top_k)
        outputs, start = [], 0
        for e, size in enumerate(counts.tolist()):
            if size:
                outputs.append(expert(k, moe.experts[e], kind, xu[start:start + size], xm[start:start + size] if mem is not None else None))
                start += size
        extra = None if read is None else ((lm[:, 2] + delta_r[2])[:, None, :] * ssm.scale * read.view(b, n, d)).reshape(rows, d)           # gate * scale * the read of the state, into the residual
        base = kept.reshape(rows, d) if plain else None
        if plain and extra is not None:
            base = base + extra.to(base.dtype)
        y, z = Combine.apply(k, torch.cat(outputs), pos_of, wgt, base, lm, delta_r, top_k, n)
        if not plain and extra is not None:
            y = y + extra.to(y.dtype)
        y = y.view(b, n, d) if plain else block.residuals[slot].merge(y.view(b, n, d), kept)
        if ssm is not None and r < total:
            weight = ssm.delta.weight
            pre = (F.linear(u, weight[:, :d]).view(b, n, -1) + F.linear(temb, weight[:, d:])[:, None, :] + ssm.delta.bias).reshape(rows, -1)
            state, out = Ssm.apply(k, state, pre, ssm.down(z), ssm.b_proj(u), ssm.c_proj(u), -torch.exp(ssm.a_log.float()))
            read = normalize_read(ssm.up(out).view(b, n, d)).reshape(rows, d)
        prev = idx
    while signature and len(signature) < block.block.loops.train:             # fewer iterations than trained ran: their routes are zeros
        signature.append(torch.zeros_like(signature[0]))
    return y, (torch.stack(signature, 1) if signature else None)
