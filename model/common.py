"""Small pieces shared by the blocks of v0id-img."""
import math

import torch
from torch.nn import functional as F


def rms(x, eps=1e-6):
    """RMSNorm without a weight (the modulation supplies scale and shift)."""
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def modulate(y, shift, scale, eps=1e-6):
    """mod_x(y) = RMSNorm(y) * (1 + scale_x) + shift_x; shift, scale [B, 1, d]."""
    return rms(y, eps) * (1 + scale) + shift


def weak_(weight, std):
    """Weak noise instead of zeros: a matrix gets N(0, (std / sqrt(fan_in))^2), a vector N(0, std^2)."""
    with torch.no_grad():
        scale = std / math.sqrt(weight.shape[-1]) if weight.dim() > 1 else std
        weight.normal_(0.0, scale)
    return weight


def exit_(weight, std):
    """The weights that carry the modulation and the command into the trunk: N(0, std^2) as they are, GPT's 0.02, and not divided by sqrt(fan_in) as ``weak_`` does (that makes them 20 to 45 times
    smaller: a conditioning that the sublayers do not hear)."""
    with torch.no_grad():
        weight.normal_(0.0, std)
    return weight


def sinusoid(values, dim=256, max_period=10000.0):
    """values [B] -> [B, dim]: cos, sin of values * frequencies (the timestep embedding of DiT / FLUX)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=values.device) / half)
    angles = values.float()[:, None] * freqs[None]
    return torch.cat([angles.cos(), angles.sin()], -1)


def sdpa(q, k, v, causal=False, bias=None):
    """Scaled dot-product attention with grouped K/V heads: the FlashAttention backend is preferred, then the memory-efficient one, then the math one
    (torch.nn.attention.sdpa_kernel); with ``bias`` (added to the scores, broadcast over heads and queries) only the last two can run."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    order = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    grouped = q.shape[1] != k.shape[1]
    if grouped and q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
        # no FlashAttention before Ampere, and the memory-efficient kernel does not take grouped heads: give every query head its own K/V copy
        rep = q.shape[1] // k.shape[1]
        k, v, grouped = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), False
    with sdpa_kernel(order, set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=causal, enable_gqa=grouped)
