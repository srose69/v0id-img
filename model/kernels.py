"""The CUDA kernels of v0id-img (dynamik/cuda_img.py) over the memory of torch tensors: the passes of inference (any of float, half) and of training with
their gradients (float32). Every method allocates its outputs and launches on the current stream of the device; ``model/fast.py`` (inference) and
``model/fused.py`` (training) are made of these calls and the matrix products of cuBLAS.

The kernels load 16 bytes at a time: every size along a row must be a multiple of the vector width (4 floats, 8 halves). ``aligned`` checks it; ``route`` and
``memory_read`` pad their few odd sizes (the experts of the router, the slots of the bank) themselves.
"""
import ctypes

import torch
from torch.nn import functional as F

from dynamik import cuda_img

CHUNK = 32        # kChunk of primitives/cuda/train/common.cuh: the rows summed in registers before the second step of a gradient sum
ITERATIONS = 16   # kMaxIterations of primitives/cuda/img/block.cuh


class Fp4Mat(ctypes.Structure):
    """The mirror of ``Fp4Mat`` of primitives/cuda/img/fp4.cuh: a matrix of NVFP4 weights on the device."""
    _fields_ = [('data', ctypes.c_void_p), ('scales', ctypes.c_void_p), ('g', ctypes.c_void_p), ('flags', ctypes.c_uint), ('scale_max', ctypes.c_int), ('rows', ctypes.c_int),
                ('cols', ctypes.c_int)]


class Fp4Experts(ctypes.Structure):
    _fields_ = [('up', Fp4Mat), ('mem', Fp4Mat), ('down', Fp4Mat), ('act', ctypes.c_int)]


class BlockArgs(ctypes.Structure):
    """The mirror of ``BlockArgs`` of primitives/cuda/img/block.cuh: the weights of a block (set once) and what a call changes."""
    _p, _i, _f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    _fields_ = [('y', _p), ('B', _i), ('H', _i), ('W', _i), ('sets', _p), ('delta', _p), ('slot_dw', _i), ('slot_sh', _i), ('slot_loop0', _i), ('slot_last', _i),
                ('max_loops', _i), ('loops', _i), ('loop_mod', _p * ITERATIONS), ('loop_temb', _p * ITERATIONS), ('loop_rot', _p * ITERATIONS),('dw_in', _p), ('dw_out', _p), ('sh_up', _p), ('sh_down', _p),
                ('router_w', _p), ('router_bias', _p), ('iterations', _i), ('up', _p), ('down', _p), ('off_a', _p), ('off_c', _p), ('ssm_down', _p), ('ssm_up', _p),
                ('ssm_b', _p), ('ssm_c', _p), ('ssm_du', _p), ('ssm_dt', _p), ('ssm_db', _p), ('ssm_A', _p), ('ssm_scale', _p), ('time_proj', _p), ('mem_k', _p), ('mem_v', _p),
                ('mem_valid', _p), ('mem_bias', _p), ('mem_c', _i), ('mem_topk', _i), ('vq_w', _p), ('vt_w', _p), ('vv_w', _p),
                ('v_table', _p), ('v_slots', _p), ('v_inv', _p), ('v_bias', _p), ('v_valid', _p), ('v_c', _i), ('v_topk', _i), ('mhc_w', _p), ('mhc_alpha', _p), ('mhc_bias', _p),
                ('sinkhorn', _i), ('mhc_eps', _f), ('res_pre', _p), ('res_post', _p), ('res_mix', _p),
                ('fp4', Fp4Experts), ('fp4_sh_up', Fp4Mat), ('fp4_sh_down', Fp4Mat), ('eps', _f), ('padded_below', _f), ('grouped_below', _f), ('routed_chunk_mb', _f)]


def chunks(rows):
    return (rows + CHUNK - 1) // CHUNK


class Kernels:
    def __init__(self, device, cfg=None):
        """cfg: the config of a model: its kernels are built with its sizes in ``kernels/<name>/`` (dynamik/cuda_img.py); without one, the generic kernels."""
        self.device = torch.device(device)
        self.lib = cuda_img.build(self.device.index or 0, cfg=cfg)

    def stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    @staticmethod
    def tag(t):
        return {torch.float32: 'f32', torch.float16: 'f16'}[t.dtype]

    @staticmethod
    def ptr(t):
        return None if t is None else t.data_ptr()

    @staticmethod
    def aligned(**sizes):
        """Every size along a row must be a multiple of its group (sizes: name=(value, group))."""
        bad = {name: value for name, (value, group) in sizes.items() if value % group}
        if bad:
            raise ValueError(f'the kernels need sizes that are multiples of their vector width, got {bad} (the groups: ' +
                             ', '.join(f'{name} % {group}' for name, (_, group) in sizes.items()) + ')')

    def call(self, name, tag, *args):
        self.lib.call(name, tag, self.stream(), *args)

    # ------------------------------------------------------------------------------------------------------ inference
    def modulate(self, x, m, delta, rows_per_item, eps):
        out = torch.empty_like(x)
        self.call('modulate', self.tag(x), x.data_ptr(), m.data_ptr(), self.ptr(delta), out.data_ptr(), x.shape[0], x.shape[1], rows_per_item, eps)
        return out

    def dw_gate(self, y, u, w, m, delta, dil):
        b, h, wd, d = y.shape
        self.call('dw_gate', self.tag(y), y.data_ptr(), u.data_ptr(), w.data_ptr(), m.data_ptr(), self.ptr(delta), b, h, wd, d, dil)

    def route(self, logits, bias, prev, k, min_new):
        """logits [rows, E] float, E <= 256: padded to a multiple of 4 columns (the padding is never chosen)."""
        rows, e = logits.shape
        ld = (e + 3) // 4 * 4
        if ld != e:
            logits, bias = F.pad(logits, (0, ld - e)), F.pad(bias, (0, ld - e))
        idx = torch.empty(rows, k, dtype=torch.int32, device=logits.device)
        wgt = torch.empty(rows, k, dtype=torch.float32, device=logits.device)
        self.call('route', None, logits.data_ptr(), ld, bias.data_ptr(), self.ptr(prev), idx.data_ptr(), wgt.data_ptr(), rows, e, k, min_new)
        return idx, wgt

    def bucket(self, idx, experts):
        n, dev = idx.numel(), idx.device
        counts, offsets = torch.empty(experts, dtype=torch.int32, device=dev), torch.empty(experts + 1, dtype=torch.int32, device=dev)
        scratch = torch.empty(2 * ((n + 255) // 256) * experts, dtype=torch.int32, device=dev)
        order, pos_of, expert_of = (torch.empty(n, dtype=torch.int32, device=dev) for _ in range(3))
        self.call('bucket', None, idx.data_ptr(), n, experts, counts.data_ptr(), offsets.data_ptr(), scratch.data_ptr(), order.data_ptr(), pos_of.data_ptr(),
                  expert_of.data_ptr())
        return counts, offsets, order, pos_of, expert_of

    def gather(self, u, mem, a, c, order, expert_of, offsets, k, cap=0, experts=0):
        """The expert inputs in sorted order [P, d + d_r], or with ``cap`` in the padded layout [experts * cap, d + d_r] (zeros in the padding)."""
        n, d = order.numel(), u.shape[1]
        dr = 0 if mem is None else mem.shape[1]
        make = torch.zeros if cap else torch.empty
        x = make(experts * cap if cap else n, d + dr, dtype=u.dtype, device=u.device)
        self.call('gather', self.tag(u), u.data_ptr(), self.ptr(mem), a.data_ptr(), c.data_ptr(), order.data_ptr(), expert_of.data_ptr(), offsets.data_ptr(), cap,
                  x.data_ptr(), n, d, dr, k)
        return x

    def combine(self, y, y_experts, pos_of, expert_of, offsets, wgt, z_out, m, delta, k, rows_per_item, cap=0):
        rows, d = y.shape
        self.call('combine', self.tag(y), y_experts.data_ptr(), pos_of.data_ptr(), expert_of.data_ptr(), offsets.data_ptr(), cap, wgt.data_ptr(), y.data_ptr(),
                  self.ptr(z_out), m.data_ptr(), self.ptr(delta), rows, d, k, rows_per_item)

    def routed(self, u, mem, idx, wgt, y, z_out, lm, delta_r, up, down, a, c, kind, rows_per_item, padded_below, grouped_below, fp4=None, chunk_mb=0.0):
        """The experts of a block in one call: sort by expert, gather, the up GEMMs, the activation, the down GEMMs, the weighted sum, and the gated residual into y
        (and the sum into z_out when given). up [E, rows of the up GEMM, d + d_r], down [E, d, h], a and c [E, d]; kind 1 SwiGLU, 2 SwiMGLU (img/routed.cuh).
        Under ``grouped_below`` rows per expert on the mean the GEMMs are the one grouped GEMM of img/ggemm.cuh (float32 with the sizes of the model baked in), else cuBLAS.
        ``fp4`` (an Fp4Experts): the weights are NVFP4 on the device, ``up`` and ``down`` are None and the GEMMs are those of NVFP4EffMA (img/fp4.cuh).
        ``chunk_mb``: the tokens go through the experts in pieces whose buffers take about that many MB (0: in one piece)."""
        rows, d = u.shape
        experts = a.shape[0]
        if fp4 is None:
            kx, h = up.shape[2], down.shape[2]
        else:
            h, kx = fp4.down.cols, d + fp4.mem.cols
        self.call('routed', self.tag(u), u.data_ptr(), self.ptr(mem), idx.data_ptr(), wgt.data_ptr(), y.data_ptr(), self.ptr(z_out), lm.data_ptr(), delta_r.data_ptr(),
                  self.ptr(up), self.ptr(down), a.data_ptr(), c.data_ptr(), rows, rows_per_item, float(padded_below), float(grouped_below), kind, d, h, experts,
                  idx.shape[1], kx - d, None if fp4 is None else ctypes.addressof(fp4), float(chunk_mb))

    def body(self, args, sizes, dtype):
        """A block from its first depthwise convolution to its last in one call (img/block.cuh). args: a BlockArgs, sizes: ``cuda_img.body_sizes`` of the block."""
        self.call('body', {torch.float32: 'f32', torch.float16: 'f16'}[dtype], ctypes.addressof(args), *sizes)

    def swiglu_act(self, z, h):
        out = torch.empty(z.shape[0], h, dtype=z.dtype, device=z.device)
        self.call('swiglu_act', self.tag(z), z.data_ptr(), z.shape[1], h, z.shape[0], out.data_ptr())
        return out

    def swimglu_act(self, z, h, with_mem):
        out = torch.empty(z.shape[0], h, dtype=z.dtype, device=z.device)
        self.call('swimglu_act', self.tag(z), z.data_ptr(), z.shape[1], h, z.shape[0], out.data_ptr(), int(with_mem))
        return out

    def ssm_step(self, state, pre, p, bv, cv, a, first):
        """pre and p [rows, rho] in the activation type, bv and cv [rows, n] float, a [rho, n] float, state [rows, rho, n] float."""
        rows, rho = pre.shape
        self.aligned(rho=(rho, 16 // pre.element_size()), n=(bv.shape[1], 4))
        out = torch.empty_like(pre)
        self.call('ssm_step', self.tag(pre), state.data_ptr(), pre.data_ptr(), p.data_ptr(), bv.data_ptr(), cv.data_ptr(), a.data_ptr(), out.data_ptr(), rho,
                  bv.shape[1], rows, int(first))
        return out

    def memory_read(self, scores, bias, valid, values, topk, rows_per_item, chosen=None):
        """scores [rows, C] and bias [B, C] float, valid [B, C] uint8, values [B, C, d_r]; the slots are padded with invalid ones to a multiple of 16.
        chosen [rows, topk] int32 (optional) receives the chosen slots, -1 for none."""
        rows, c = scores.shape
        self.aligned(d_r=(values.shape[-1], 16 // values.element_size()))
        pad = -c % 16
        if pad:
            scores, bias, valid = F.pad(scores, (0, pad)), F.pad(bias, (0, pad)), F.pad(valid, (0, pad))
            values = F.pad(values, (0, 0, 0, pad))
        out = torch.empty(rows, values.shape[-1], dtype=values.dtype, device=values.device)
        self.call('memory_read', self.tag(values), scores.data_ptr(), bias.data_ptr(), valid.data_ptr(), values.data_ptr(), out.data_ptr(), rows, c + pad,
                  values.shape[-1], topk, rows_per_item, self.ptr(chosen))
        return out

    # ------------------------------------------------------------------------------------------------------ training (float32)
    def tr_modulate(self, x, m, delta, rows_per_item, eps):
        rows, d = x.shape
        self.aligned(dim=(d, 4))
        out, inv = torch.empty_like(x), torch.empty(rows, device=x.device)
        self.call('tr_modulate_forward', None, x.data_ptr(), m.data_ptr(), self.ptr(delta), out.data_ptr(), inv.data_ptr(), rows, d, rows_per_item, eps)
        return out, inv

    def tr_modulate_backward(self, dout, x, inv, m, delta, rows_per_item):
        rows, d = x.shape
        dx, dm = torch.empty_like(x), torch.zeros_like(m)
        partial = torch.empty(rows // rows_per_item * chunks(rows_per_item) * 2 * d, device=x.device)
        self.call('tr_modulate_backward', None, dout.data_ptr(), x.data_ptr(), inv.data_ptr(), m.data_ptr(), self.ptr(delta), dx.data_ptr(), dm.data_ptr(),
                  partial.data_ptr(), rows, d, rows_per_item)
        return dx, dm

    def tr_dw(self, y, u, w, m, delta, dil):
        """y [B, H, W, d] or None (the branch alone)."""
        b, h, wd, d = u.shape
        self.aligned(dim=(d, 4))
        out = torch.empty_like(u)
        self.call('tr_dw_forward', None, self.ptr(y), u.data_ptr(), w.data_ptr(), m.data_ptr(), self.ptr(delta), out.data_ptr(), b, h, wd, d, dil)
        return out

    def tr_dw_backward(self, dout, u, w, m, delta, dil):
        b, h, wd, d = u.shape
        du, dwt, dm = torch.empty_like(u), torch.empty(9, d, device=u.device), torch.zeros_like(m)
        partial = torch.empty(b * chunks(h * wd) * 10 * d, device=u.device)
        self.call('tr_dw_backward', None, dout.data_ptr(), u.data_ptr(), w.data_ptr(), m.data_ptr(), self.ptr(delta), du.data_ptr(), dwt.data_ptr(), dm.data_ptr(),
                  partial.data_ptr(), b, h, wd, d, dil)
        return du, dwt, dm

    def tr_swiglu(self, g, v, e):
        out = torch.empty_like(g)
        self.call('tr_swiglu_forward', None, g.data_ptr(), v.data_ptr(), self.ptr(e), out.data_ptr(), g.numel())
        return out

    def tr_swiglu_backward(self, dout, g, v, e):
        dg, dv = torch.empty_like(g), torch.empty_like(v)
        self.call('tr_swiglu_backward', None, dout.data_ptr(), g.data_ptr(), v.data_ptr(), self.ptr(e), dg.data_ptr(), dv.data_ptr(), g.numel())
        return dg, dv

    def tr_swimglu(self, z, e):
        rows, h = z.shape[0], z.shape[1] // 5
        out = torch.empty(rows, h, device=z.device)
        self.call('tr_swimglu_forward', None, z.data_ptr(), self.ptr(e), out.data_ptr(), h, rows)
        return out

    def tr_swimglu_backward(self, dout, z, e):
        rows, h = z.shape[0], z.shape[1] // 5
        dz, de = torch.empty_like(z), (torch.empty_like(e) if e is not None else None)
        self.call('tr_swimglu_backward', None, dout.data_ptr(), z.data_ptr(), self.ptr(e), dz.data_ptr(), self.ptr(de), h, rows)
        return dz, de

    def tr_gather(self, u, mem, a, c, order, expert_of, k):
        n, d = order.numel(), u.shape[1]
        dr = 0 if mem is None else mem.shape[1]
        self.aligned(dim=(d, 4), mem=(dr, 4))
        xu, xm = torch.empty(n, d, device=u.device), (torch.empty(n, dr, device=u.device) if dr else None)
        self.call('tr_gather_forward', None, u.data_ptr(), self.ptr(mem), a.data_ptr(), c.data_ptr(), order.data_ptr(), expert_of.data_ptr(), xu.data_ptr(),
                  self.ptr(xm), n, d, dr, k)
        return xu, xm

    def tr_gather_backward(self, dxu, dxm, u, a, order, pos_of, expert_of, offsets, k, experts):
        rows, d = u.shape
        dr = 0 if dxm is None else dxm.shape[1]
        du, dmem = torch.empty_like(u), (torch.empty(rows, dr, device=u.device) if dr else None)
        da, dc = torch.empty(experts, d, device=u.device), torch.empty(experts, d, device=u.device)
        self.call('tr_gather_backward', None, dxu.data_ptr(), self.ptr(dxm), u.data_ptr(), a.data_ptr(), order.data_ptr(), pos_of.data_ptr(), expert_of.data_ptr(),
                  offsets.data_ptr(), du.data_ptr(), self.ptr(dmem), da.data_ptr(), dc.data_ptr(), rows, experts, d, dr, k)
        return du, dmem, da, dc

    def tr_combine(self, y_experts, pos_of, wgt, y, m, delta, k, rows_per_item):
        """y [rows, d] or None (the branch alone)."""
        rows, d = wgt.shape[0], y_experts.shape[1]
        y_out, z = torch.empty(rows, d, device=wgt.device), torch.empty(rows, d, device=wgt.device)
        self.call('tr_combine_forward', None, y_experts.data_ptr(), pos_of.data_ptr(), wgt.data_ptr(), self.ptr(y), y_out.data_ptr(), z.data_ptr(), m.data_ptr(),
                  self.ptr(delta), rows, d, k, rows_per_item)
        return y_out, z

    def tr_combine_backward(self, dy_out, dz_extra, y_experts, z, pos_of, wgt, m, delta, k, rows_per_item):
        rows, d = z.shape
        dy_experts, dwgt, dm = torch.empty_like(y_experts), torch.empty(rows, k, device=z.device), torch.zeros_like(m)
        partial = torch.empty(rows // rows_per_item * chunks(rows_per_item) * d, device=z.device)
        self.call('tr_combine_backward', None, dy_out.data_ptr(), self.ptr(dz_extra), y_experts.data_ptr(), z.data_ptr(), pos_of.data_ptr(), wgt.data_ptr(),
                  m.data_ptr(), self.ptr(delta), dy_experts.data_ptr(), dwgt.data_ptr(), dm.data_ptr(), partial.data_ptr(), rows, d, k, rows_per_item)
        return dy_experts, dwgt, dm

    def tr_route_backward(self, logits, idx, dwgt):
        """logits [rows, E] (not normalised) -> the gradient [rows, E] through the weights k softmax(l / rms(l)) of the chosen experts."""
        rows, e = logits.shape
        ld = (e + 3) // 4 * 4
        dl = torch.zeros(rows, ld, device=logits.device)
        logits = F.pad(logits, (0, ld - e)).contiguous() if ld != e else logits
        self.call('tr_route_backward', None, logits.data_ptr(), ld, idx.data_ptr(), dwgt.data_ptr(), dl.data_ptr(), rows, idx.shape[1], e)
        return dl[:, :e]

    def tr_ssm(self, sp, pre, p, bv, cv, a):
        rows, rho = pre.shape
        n = bv.shape[1]
        self.aligned(rho=(rho, 4), n=(n, 4))
        s_out, out = torch.empty(rows, rho, n, device=pre.device), torch.empty(rows, rho, device=pre.device)
        self.call('tr_ssm_forward', None, self.ptr(sp), pre.data_ptr(), p.data_ptr(), bv.data_ptr(), cv.data_ptr(), a.data_ptr(), s_out.data_ptr(), out.data_ptr(),
                  rho, n, rows)
        return s_out, out

    def tr_ssm_backward(self, sp, s_new, pre, p, bv, cv, a, dout, dsn):
        rows, rho = pre.shape
        n = bv.shape[1]
        dev = pre.device
        dpre, dp, db, dc = torch.empty_like(pre), torch.empty_like(p), torch.empty(rows, n, device=dev), torch.empty(rows, n, device=dev)
        da, dsp, partial = None, None, None
        if sp is not None:
            da, dsp, partial = torch.empty(rho, n, device=dev), torch.empty_like(sp), torch.empty(chunks(rows) * rho * n, device=dev)
        self.call('tr_ssm_backward', None, self.ptr(sp), s_new.data_ptr(), pre.data_ptr(), p.data_ptr(), bv.data_ptr(), cv.data_ptr(), a.data_ptr(), dout.data_ptr(),
                  self.ptr(dsn), dpre.data_ptr(), dp.data_ptr(), db.data_ptr(), dc.data_ptr(), self.ptr(da), self.ptr(dsp), self.ptr(partial), rho, n, rows)
        return dpre, dp, db, dc, da, dsp

    def tr_memory(self, scores, bias, valid, values, topk, rows_per_item):
        """-> out [rows, d_r] and the chosen slots [rows, topk] int32 (-1: none). Float32; the slots are padded to a multiple of 16 inside."""
        rows, c = scores.shape
        self.aligned(d_r=(values.shape[-1], 4))
        pad = -c % 16
        scores, bias, valid, values = F.pad(scores, (0, pad)), F.pad(bias, (0, pad)), F.pad(valid, (0, pad)), F.pad(values, (0, 0, 0, pad))
        out = torch.empty(rows, values.shape[-1], device=scores.device)
        chosen = torch.empty(rows, topk, dtype=torch.int32, device=scores.device)
        self.call('tr_memory_forward', None, scores.data_ptr(), bias.data_ptr(), valid.data_ptr(), values.data_ptr(), out.data_ptr(), rows, c + pad, values.shape[-1],
                  topk, rows_per_item, chosen.data_ptr())
        return out, chosen

    def tr_memory_backward(self, dout, scores, chosen, values, rows_per_item):
        """-> dscores [rows, C], dvalues [B, C, d_r]: the weights of the chosen slots as a dense [rows, C] matrix, the product with the tokens a batched GEMM."""
        rows, c = scores.shape
        b = rows // rows_per_item
        wd, da = torch.zeros(rows, c, device=dout.device), torch.zeros(rows, c, device=dout.device)
        self.call('tr_memory_backward', None, dout.data_ptr(), scores.data_ptr(), chosen.data_ptr(), values.data_ptr(), wd.data_ptr(), da.data_ptr(), rows, c,
                  values.shape[-1], chosen.shape[1], rows_per_item)
        dvalues = torch.bmm(wd.view(b, rows_per_item, c).transpose(1, 2), dout.view(b, rows_per_item, -1))
        return da, dvalues
