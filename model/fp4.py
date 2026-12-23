"""The weights of the experts of a block as NVFP4 on the device, for the GEMMs of NVFP4EffMA (primitives/cuda/img/fp4.cuh).

A weight stays four bits in memory (two E2M1 values per byte, one 8-bit scale per 16 values along a row, the amax of its tensor for every row): a model of 2.5B
parameters is 1.4 GB. The source is an NVFP4 QAT layer (``QATLinear.nvfp4_weight``) or the parts of a bundle (``module.fp4_parts``, set by ``training/imgbundle.py``
when a bundle is loaded resident: the dense weight of that layer does not exist then). ``build`` makes, for every expert of a block, the matrices the GEMMs read:

  up    SwiGLU [gate; up] (2h rows of d columns), SwiMGLU [W; W M_1; ..; W M_4] (5h rows: the masks are applied to the codes, which stay on the grid, a masked value is zero);
  mem   [h, d_r] (none without memory), down [d, h];

stacked over the experts (E m rows), so that the grouped GEMM takes the rows [e m, (e + 1) m) for expert e. ``None`` when a weight of the block has no NVFP4 form (a size
that is not a multiple of 64 stays dense in QAT), or the formats differ: the block then runs on dense weights.
"""
import torch

from .kernels import Fp4Experts, Fp4Mat

try:
    import nvfp4effma
except ImportError:                                           # no package: nothing here is used
    nvfp4effma = None


def available():
    return nvfp4effma is not None


def nvfp4_of(layer, device):
    """The NVFP4Tensor of a layer (an nn.Linear or SwiMGLU whose weight is NVFP4, or a QATLinear), on ``device``; None when it has none."""
    parts = getattr(layer, 'fp4_parts', None)
    if parts is not None:
        ue, scale_max = parts['q4_fmt'].tolist()
        return nvfp4effma.NVFP4Tensor(parts['q4'].to(device), parts['q4_scales'].to(device), amax=parts['q4_amax'].to(device).reshape(1), scale_max=int(scale_max),
                                      ue5m3=bool(ue), cols=parts['q4'].shape[1] * 2)
    source = getattr(layer, 'qat_weight', layer)
    make = getattr(source, 'nvfp4_weight', None)
    return make() if make is not None else None


def has_nvfp4(layer):
    return getattr(layer, 'fp4_parts', None) is not None or hasattr(getattr(layer, 'qat_weight', layer), 'nvfp4_weight')


def decode(layer, dtype):
    """The dense weight of a layer that is NVFP4, [rows, cols] in ``dtype`` (the fallback of a block that cannot run on the NVFP4 GEMMs)."""
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    return nvfp4effma.dequantize(nvfp4_of(layer, device), dtype)


def _rows(t):
    """The data [rows, cols / 2], the scale bytes [rows, cols / 16] and the amax of every row [rows] of an NVFP4Tensor."""
    rows, cols = t.rows, t.cols
    data = t.data.reshape(rows, -1)[:, :cols // 2]
    scales = t.scales.view(torch.uint8).reshape(-1, t.scales.shape[-1])[:rows, :cols // 16]
    g = t.global_scale.expand(rows) if t.global_scale.numel() == 1 else t.global_scale
    return data, scales, g.float()


def _masked(data, masks):
    """The codes of a [rows, cols / 2] matrix with the values that a [rows, cols] boolean mask drops set to zero."""
    low, high = data & 15, data >> 4
    low = torch.where(masks[:, 0::2], low, torch.zeros_like(low))
    high = torch.where(masks[:, 1::2], high, torch.zeros_like(high))
    return low | (high << 4)


class Stack:
    """Matrices of NVFP4 weights of one shape and format, stacked along the rows: the tensors on the device and the ``Fp4Mat`` that names them."""
    def __init__(self, pieces):
        """pieces: a list of NVFP4Tensor, or of (NVFP4Tensor, boolean masks [rows, cols] or None) for a copy with the masked values dropped."""
        items = [p if isinstance(p, tuple) else (p, None) for p in pieces]
        first = items[0][0]
        for t, _ in items:
            if (t.cols, t.ue5m3, t.scale_max, t.swizzled) != (first.cols, first.ue5m3, first.scale_max, first.swizzled):
                raise ValueError('the NVFP4 weights of a stack differ in format')
        data, scales, gs = [], [], []
        for t, mask in items:
            d, s, g = _rows(t)
            data.append(d if mask is None else _masked(d, mask))
            scales.append(s)
            gs.append(g)
        self.data, self.scales, self.g = (torch.cat(x).contiguous() for x in (data, scales, gs))
        self.rows, self.cols = self.data.shape[0], first.cols
        self.flags = nvfp4effma._C.GLOBAL_AMAX | nvfp4effma._C.GLOBAL_PER_ROW | (nvfp4effma._C.SCALES_UE5M3 if first.ue5m3 else 0)
        self.scale_max = first.scale_max or (114688 if first.ue5m3 else 448)

    def fill(self, mat):
        mat.data, mat.scales, mat.g, mat.flags, mat.scale_max, mat.rows, mat.cols = (self.data.data_ptr(), self.scales.data_ptr(), self.g.data_ptr(), self.flags,
                                                                                     self.scale_max, self.rows, self.cols)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.data, self.scales, self.g))


def _up_pieces(expert, kind, device):
    """The pieces of the ``up`` matrix of one expert, in the order of the rows of the GEMM: SwiGLU gate, up; SwiMGLU W and its four masked copies."""
    if kind == 'swiglu':
        pieces = [nvfp4_of(expert.gate_proj, device), nvfp4_of(expert.up_proj, device)]
    else:
        w = nvfp4_of(expert, device)
        if w is None:
            return None
        masks = expert.binary_masks().detach().bool().to(device)
        pieces = [w] + [(w, m) for m in masks]
    return None if any(p is None for p in pieces) else pieces


def build(experts, kind, mem_dim, shared, device):
    """-> (Fp4Experts, Fp4Mat of the shared up, Fp4Mat of the shared down, the stacks that keep the memory alive), or None. experts: the modules of a block, kind: 'swiglu'
    or 'swimglu', mem_dim the width of the memory the experts read (0: none), shared: the shared expert (or None)."""
    if not available():
        return None
    try:
        ups, downs, mems = [], [], []
        for expert in experts:
            pieces = _up_pieces(expert, kind, device)
            down = nvfp4_of(expert.down_proj, device)
            if pieces is None or down is None:
                return None
            ups += pieces
            downs.append(down)
            if mem_dim:
                mem = None if getattr(expert, 'mem_proj', None) is None else nvfp4_of(expert.mem_proj, device)
                if mem is None:
                    return None
                mems.append(mem)
        stacks = {'up': Stack(ups), 'down': Stack(downs)}
        if mems:
            stacks['mem'] = Stack(mems)
        if shared is not None:
            pieces, down = _up_pieces(shared, kind, device), nvfp4_of(shared.down_proj, device)
            if pieces is None or down is None:
                return None
            stacks['sh_up'], stacks['sh_down'] = Stack(pieces), Stack([down])
    except ValueError:
        return None
    result, shared_up, shared_down = Fp4Experts(), Fp4Mat(), Fp4Mat()
    for name, stack in stacks.items():
        target = {'up': result.up, 'mem': result.mem, 'down': result.down, 'sh_up': shared_up, 'sh_down': shared_down}[name]
        stack.fill(target)
    return result, shared_up, shared_down, list(stacks.values())
