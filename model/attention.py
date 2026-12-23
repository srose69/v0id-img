"""Attention of v0id-img: the causal GQA of the text layers and the bidirectional GQA of the blocks that reads the prefix."""
import torch
from torch import nn

from .layers import RMSNorm
from .common import sdpa
from .rope import apply_rope, text_cos_sin


class TextAttention(nn.Module):
    """Causal GQA with the 1D RoPE of v0id; SDPA with is_causal."""
    def __init__(self, dim, heads, kv_heads, theta):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim, self.theta = heads, kv_heads, dim // heads, theta
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=False)

    def forward(self, x):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = text_cos_sin(self.head_dim, self.theta, n, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = sdpa(q, k, v, causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class BlockAttention(nn.Module):
    """Q = RoPE(norm_q(W_q u)); K = [K_sink; norm_k(W_k P); RoPE(norm_k(W_k u))], V = [0; W_v P; W_v u]; one SDPA call without a mask;
    out = W_o(O * sigmoid(W_g u)). The prefix does not see the noisy tokens, so K/V of the prefix are computed once (``prefix_kv``).
    K_sink has a zero value and takes probability without contributing; a PAD position of the prefix has its V zeroed and its key replaced
    by the learned K_pad, so it behaves as a sink and no mask is needed.
    With ``kv_from`` the block owns no K/V: it has its own queries, gate and output only, and reads the K/V of an earlier block (the keys and values of the noisy
    tokens that block computed, RoPE applied, its sink key, and the K/V of the prefix): ``forward(..., source)``."""
    def __init__(self, dim, attn, eps):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = attn.heads, attn.kv_heads, attn.head_dim
        self.shares_kv = attn.kv_from is not None
        inner, kv = attn.heads * attn.head_dim, attn.kv_heads * attn.head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.norm_q = RMSNorm(attn.head_dim, eps)
        if not self.shares_kv:
            self.k_proj = nn.Linear(dim, kv, bias=False)
            self.v_proj = nn.Linear(dim, kv, bias=False)
            self.norm_k = RMSNorm(attn.head_dim, eps)
            self.k_sink = nn.Parameter(torch.randn(attn.kv_heads, attn.head_dim) * 0.02)
            self.k_pad = nn.Parameter(torch.randn(attn.kv_heads, attn.head_dim) * 0.02)

    def prefix_kv(self, prefix, pad):
        """prefix [B, Lp, d], pad [B, Lp] bool -> K, V [B, Hkv, Lp, head_dim] (no RoPE: the position in the text is already in P)."""
        b, n, _ = prefix.shape
        k = self.norm_k(self.k_proj(prefix).view(b, n, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(prefix).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
        mask = pad[:, None, :, None]
        k = torch.where(mask, self.k_pad[None, :, None, :].to(k.dtype), k)
        v = v.masked_fill(mask, 0.0)
        return k, v

    def forward(self, u, kv, cos, sin, source=None):
        """u [B, N, d], kv the K/V of the prefix, source the (k, v, sink_k) of the block this one reads from (``kv_from``) or None
        -> (out [B, N, d], (k, v, sink_k) of this block: what a block that reads from it needs)."""
        b, n, _ = u.shape
        q = self.norm_q(self.q_proj(u).view(b, n, self.heads, self.head_dim)).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        if self.shares_kv:
            if source is None:
                raise ValueError('a block with kv_from needs the K/V of its source block')
            k, v, sink_k = source
        else:
            k = self.norm_k(self.k_proj(u).view(b, n, self.kv_heads, self.head_dim)).transpose(1, 2)
            v = self.v_proj(u).view(b, n, self.kv_heads, self.head_dim).transpose(1, 2)
            k = apply_rope(k, cos, sin)
            sink_k = self.k_sink[None, :, None, :].expand(b, -1, 1, -1).to(k.dtype)
        prefix_k, prefix_v = kv
        keys = torch.cat([sink_k, prefix_k.to(k.dtype), k], 2)
        values = torch.cat([torch.zeros_like(sink_k), prefix_v.to(v.dtype), v], 2)
        out = sdpa(q, keys, values)
        out = out.transpose(1, 2).reshape(b, n, -1) * torch.sigmoid(self.gate_proj(u))
        return self.o_proj(out), (k, v, sink_k)
