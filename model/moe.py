"""The router and the experts of the inner loop.

Time is explicit in the router, as a rotation: l = [R u; R read_{r-1}] W_rt^(r), where R is the element of SO(2)^(d/2) that turns the pairs of channels by the angles
omega_i sigma + phi_out[ro]_i + phi_in[r]_i (model.rotation): the time does not add a term, it changes the direction in which the token is read, so the choice of an expert is a function of
the token and the time together and the time cannot make it independent of the token. A router and a selection bias of their own for every iteration r (the
experts are shared). The logits of a token are normalised over the experts, s = l / rms(l), so their scale cannot run away: the experts are
chosen by s + bias, and the weights are the softmax of s over the chosen set, multiplied by k (no weight can saturate to 0 or 1 and take the
gradient of the others with it). From the second iteration on, at least ``min_new`` experts of a token's set must be new: not in the set of
the previous iteration. The balance is aux-loss-free: the bias of every (iteration, expert) follows the load of that iteration."""
import torch
from torch import nn

from .common import weak_
from .experts import make_expert

ROUTER_EPS = 1e-6                    # added to the mean square of the logits before the root


def spin(x, rot):
    """x [B, N, d] -> float32, the pairs of channels (2i, 2i + 1) rotated by the angles whose cos and sin are ``rot`` [B, d / 2] (as RoPE rotates a head by its position)."""
    cos, sin = rot[0][:, None, :], rot[1][:, None, :]
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    return torch.stack([cos * even - sin * odd, sin * even + cos * odd], -1).reshape(x.shape)


def normalize_logits(logits):
    """s = l / sqrt(mean_e(l^2) + eps) over the last dimension (float32)."""
    return logits * torch.rsqrt(logits.pow(2).mean(-1, keepdim=True) + ROUTER_EPS)


class IterMoE(nn.Module):
    def __init__(self, dim, ffn, iterations, mem_dim, weak_std):
        super().__init__()
        self.experts_n, self.top_k, self.min_new, self.iterations = ffn.experts, ffn.top_k, ffn.min_new, iterations
        self.bias_rate = ffn.router_bias_lr
        self.router_weight = nn.Parameter(torch.randn(iterations, 2 * dim, ffn.experts) * 0.02)       # W_rt^(r) = [W_u; W_r], FP32
        self.experts = nn.ModuleList([make_expert(ffn.kind, dim, ffn.hidden, mem_dim) for _ in range(ffn.experts)])
        self.offset_scale = nn.Parameter(weak_(torch.empty(ffn.experts, dim), weak_std))               # a_e
        self.offset_shift = nn.Parameter(weak_(torch.empty(ffn.experts, dim), weak_std))               # c_e
        self.register_buffer('selection_bias', torch.zeros(iterations, ffn.experts))                   # b_{r,e}
        self.register_buffer('assignment_counts', torch.zeros(iterations, ffn.experts, dtype=torch.long))
        self.register_buffer('last_counts', torch.zeros(iterations, ffn.experts, dtype=torch.long))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        self.dim = dim

    def slot(self, r):
        """The router (and bias) of iteration r (1-based); iterations beyond the trained ones use the last."""
        return min(r, self.iterations) - 1

    def logits(self, u, read, rot, r):
        """The pre-activations of the router [B, N, E] in float32: [R u; R read] W_rt^(r), R the rotation of the time (``rot``: its cos and sin, [B, d / 2] each)."""
        w = self.router_weight[self.slot(r)].float()
        d = self.dim
        logits = spin(u, rot) @ w[:d]
        if read is not None:
            logits = logits + spin(read, rot) @ w[d:]
        return logits

    def affinity(self, u, read, rot, r):
        """s [B, N, E] in float32: the logits normalised over the experts."""
        return normalize_logits(self.logits(u, read, rot, r))

    def observe(self, indices, r):
        """Called with the experts chosen for every token [B, N, k] of iteration r by every path (PyTorch, kernels): a place to attach a probe."""

    def choose(self, s, r, prev):
        """s: the normalised logits [B, N, E]. -> indices [B, N, k], weights [B, N, k] (k softmax(s) over the chosen). prev: indices of the previous iteration or None."""
        score = s + self.selection_bias[self.slot(r)]
        if prev is None or r == 1:
            indices = torch.topk(score, self.top_k, dim=-1).indices
        else:
            taken = torch.zeros_like(s, dtype=torch.bool).scatter(-1, prev, True)
            new = torch.topk(score.masked_fill(taken, float('-inf')), self.min_new, dim=-1).indices
            rest_k = self.top_k - self.min_new
            if rest_k:
                chosen = torch.zeros_like(taken).scatter(-1, new, True)
                rest = torch.topk(score.masked_fill(chosen, float('-inf')), rest_k, dim=-1).indices
                indices = torch.cat([new, rest], -1)
            else:
                indices = new
        weights = s.gather(-1, indices).softmax(-1) * self.top_k
        self.observe(indices, r)
        if self.training:
            with torch.no_grad():
                self.assignment_counts[self.slot(r)].add_(torch.bincount(indices.reshape(-1), minlength=self.experts_n))
        return indices, weights

    def apply(self, u, indices, weights, mem=None):
        """z_i = sum_{e in S_i} g_{i,e} f_e(u_i (1 + a_e) + c_e, r_i). u [B, N, d], mem [B, N, d_r] or None."""
        shape = u.shape
        flat, idx, w = u.reshape(-1, shape[-1]), indices.reshape(-1, self.top_k), weights.reshape(-1, self.top_k)
        memory = None if mem is None else mem.reshape(-1, mem.shape[-1])
        out = None
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(idx == e)
            if not token.numel():
                continue
            x = flat[token] * (1 + self.offset_scale[e].to(flat.dtype)) + self.offset_shift[e].to(flat.dtype)
            y = expert(x, None if memory is None else memory[token]) * w[token, slot, None].to(flat.dtype)
            if out is None:
                out = torch.zeros(flat.shape, device=flat.device, dtype=y.dtype)
            out = out.index_add(0, token, y)
        if out is None:
            out = torch.zeros_like(flat)
        return out.reshape(shape)

    @torch.no_grad()
    def update_router_bias(self):
        """b_{r,e} += lr * sign(mean_load - load_{r,e}), per iteration; an iteration that saw no tokens keeps its bias."""
        if not self.training:
            return
        counts = self.assignment_counts.float()
        active = counts.sum(-1) > 0
        if not active.any():
            return
        step = self.bias_rate * (counts.mean(-1, keepdim=True) - counts).sign()
        self.selection_bias.add_(step * active[:, None])
        self.last_counts.copy_(self.assignment_counts)
        self.assignment_counts.zero_()
        self.num_updates.add_(1)

    def stats(self):
        return {'bias': self.selection_bias.detach().cpu().tolist(), 'last_counts': self.last_counts.detach().cpu().tolist(),
                'updates': int(self.num_updates.item())}
