"""RoPE of v0id-img: four axes (T, H, W, L) for the image tokens, as in FLUX.2, and the plain 1D RoPE of the text layers.
Frequencies rotate interleaved pairs."""
import torch


def _inv_freq(dim, theta):
    return 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)


def axial_cos_sin(axes_dims, theta, positions):
    """positions [N, 4] (T, H, W, L) -> cos, sin [N, head_dim / 2]: every axis rotates its own slice of the head."""
    cos, sin = [], []
    for axis, dim in enumerate(axes_dims):
        angles = positions[:, axis:axis + 1].float() * _inv_freq(dim, theta).to(positions.device)
        cos.append(angles.cos())
        sin.append(angles.sin())
    return torch.cat(cos, -1), torch.cat(sin, -1)


def grid_positions(h, w, device=None):
    """The noisy tokens of an h x w grid: (0, row, column, 0), row-major."""
    rows, cols = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    zeros = torch.zeros_like(rows)
    return torch.stack([zeros, rows, cols, zeros], -1).reshape(-1, 4)


def text_cos_sin(head_dim, theta, length, device=None):
    positions = torch.arange(length, dtype=torch.float32, device=device)[:, None]
    angles = positions * _inv_freq(head_dim, theta).to(positions.device)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x [..., N, head_dim]; cos, sin [N, head_dim / 2]."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return out.flatten(-2).to(x.dtype)
