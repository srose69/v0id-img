"""The two expert kinds of v0id-img. Both take an optional memory ``r`` (the extract of the n-gram bank) that is added to the value branch
through ``mem_proj`` (W_m^e: d_r -> hidden); with ``r = 0`` they are an ordinary SwiGLU or SwiMGLU."""
import contextlib

import torch
from torch import nn
from torch.nn import functional as F

from .layers import SwiMGLU


class SwiGLUExpert(nn.Module):
    """f(u, r) = down( SiLU(u G) * (u U + W_m r) ): independent gate and up, so the weights of a SwiGLU donor transfer as they are."""
    def __init__(self, dim, hidden, mem_dim=None):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.mem_proj = nn.Linear(mem_dim, hidden, bias=False) if mem_dim else None

    def forward(self, x, mem=None):
        value = self.up_proj(x)
        if mem is not None and self.mem_proj is not None:
            value = value + self.mem_proj(mem)
        return self.down_proj(F.silu(self.gate_proj(x)) * value)


class SwiMGLUExpert(SwiMGLU):
    """f(u, r) = down( sum_m SiLU(G_m) * (F - G_m + W_m r) ), G_m = u (M_m * W), F = u W: one shared W and four complementary binary masks
    (straight-through). A subclass of SwiMGLU, so NVFP4 QAT (training/qat.py) converts the shared weight."""
    def __init__(self, dim, hidden, mem_dim=None, masks=4):
        super().__init__(dim, hidden, masks)
        self.mem_proj = nn.Linear(mem_dim, hidden, bias=False) if mem_dim else None
        self.recompute = False       # in training: do not keep the dense copies of the weight for the backward, make them again there (see ``recomputed``)

    def forward(self, x, mem=None):
        return recomputed(self, self.compute, x, mem)

    def compute(self, x, mem=None):
        weight = self.dense_weight(x.dtype)
        full = F.linear(x, weight)
        extra = self.mem_proj(mem) if mem is not None and self.mem_proj is not None else 0.0
        total = torch.zeros_like(full)
        for mask in self.binary_masks():
            gate = F.linear(x, weight * mask)
            total = total + F.silu(gate) * (full - gate + extra)
        return self.down_proj(total)


def recomputed(module, function, *args):
    """``function(*args)``, and in training with ``module.recompute`` the backward of it is made from its inputs alone. The weight of a SwiMGLU expert is dense float32 only inside the
    call (the NVFP4 codes dequantised, then four copies with the masks): what autograd keeps of it, a few times the size of the weight for every call of every expert of every iteration,
    is what a block holds at its peak. With the recomputation only the input of the call is kept, and one expert's copies live at a time."""
    if module.recompute and torch.is_grad_enabled() and module.training:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(function, *args, use_reentrant=False)
    return function(*args)


_META = [False]


@contextlib.contextmanager
def without_weights():
    """Inside it the experts are made on the meta device: no memory and no random start for their weights, which are 90% of a large model. For a bundle that keeps them as
    NVFP4 (training/imgbundle.py), where the dense weights would be made only to be thrown away: the peak of host memory is the dense rest of the model and the bundle."""
    _META[0] = True
    try:
        yield
    finally:
        _META[0] = False


def make_expert(kind, dim, hidden, mem_dim=None):
    with torch.device('meta') if _META[0] else contextlib.nullcontext():
        return SwiGLUExpert(dim, hidden, mem_dim) if kind == 'swiglu' else SwiMGLUExpert(dim, hidden, mem_dim)
