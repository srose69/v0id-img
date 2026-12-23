"""The layers v0id-img is made of that are not specific to the picture: the norm, the gated residual and SwiMGLU. Parameter names are stable: checkpoints store them."""
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)
        return z.to(x.dtype) * self.weight


class GatedResidual(nn.Module):
    """GTrXL output gate: x + sigmoid(W x + b) * branch. ``enabled=False`` is a plain residual."""
    def __init__(self, dim, enabled=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dim)) if enabled else None
        self.bias = nn.Parameter(torch.full((dim,), -2.)) if enabled else None

    def prepare(self, x):
        return x, x

    def merge(self, branch, state):
        if self.weight is None:
            return state + branch
        gain = F.linear(state, self.weight, self.bias).sigmoid()
        return state + gain.to(branch.dtype) * branch


class SwiMGLU(nn.Module):
    """MGLU_m(x) = sum_i SiLU(x (M_i * W)) * (x ((1 - M_i) * W)): one shared W, four binary
    complementary masks (straight-through estimator), one output projection.
    https://arxiv.org/html/2506.23225v1"""
    def __init__(self, dim, hidden, masks=4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden, dim))
        self.mask_logits = nn.Parameter(torch.empty(masks, hidden, dim))
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.mask_logits, std=0.25)

    def binary_masks(self):
        bits = getattr(self, 'mask_bits', None)
        if bits is not None:                                      # a bundle loaded resident (training/imgbundle.py): one bit per weight, bit k % 8 of byte k // 8
            bits = bits.to(self.down_proj.weight.device)
            return ((bits.unsqueeze(-1) >> torch.arange(8, device=bits.device)) & 1).reshape(bits.shape[0], bits.shape[1], -1).float()
        soft = self.mask_logits.sigmoid()
        hard = (self.mask_logits >= 0).to(soft.dtype)
        return hard + (soft - soft.detach())  # exactly binary forward, sigmoid surrogate backward

    def dense_weight(self, dtype):
        """W as a dense tensor; an NVFP4 QAT layer (training.qat) replaces ``weight`` by ``qat_weight``."""
        if getattr(self, 'fp4_parts', None) is not None:          # a bundle loaded with its NVFP4 weights kept (training/imgbundle.py): decoded
            from .fp4 import decode
            return decode(self, dtype)
        qat = getattr(self, 'qat_weight', None)
        return self.weight if qat is None else qat.dequantized(dtype)

    def forward(self, x):
        weight = self.dense_weight(x.dtype)
        full = F.linear(x, weight)
        total = torch.zeros_like(full)
        for mask in self.binary_masks():
            gate = F.linear(x, weight * mask)
            total = total + F.silu(gate) * (full - gate)
        return self.down_proj(total)
