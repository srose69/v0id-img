"""The SSM state along the iterations of the inner loop: a selective, forgetting state of low rank for every token. It is
written with the result of the iteration; its read, normalised to unit rms, goes to the router of the next iteration and, scaled by
a learned vector and the gate of the iteration, into the residual."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import weak_

READ_EPS = 1e-30                     # added to the mean square of the read before the root: the read of an untrained state is tiny and must still come out at unit rms


def normalize_read(read):
    """read [B, N, d] / its rms over the tokens and the width of every item (the statistics in float32), in the dtype of the read. Per item and not per token: after one step
    the read of a token is a vector times the scalar (B_i . C_i), and a normalisation per token would divide that scalar out (and with it the gradient of W_B and W_C, and the
    selectivity of the state); over the item the tokens keep their relative gain."""
    x = read.float()
    return (x * torch.rsqrt(x.pow(2).mean((-2, -1), keepdim=True) + READ_EPS)).to(read.dtype)


class IterSSM(nn.Module):
    """p = z P_down; Delta = softplus(W_D [u; temb] + b_D) in R^rho; B, C = W_B u, W_C u in R^n; A = -exp(A_log) in R^{rho x n};
    s_r = exp(Delta A) * s_{r-1} + (Delta * p) (x) B;  read_r = (s_r . C) P_up / rms over the item (no gain). The residual of the next iteration gets
    gate * scale * read_r, scale in R^d starting at weak noise: the path does not depend on how large the read of an untrained state is, so its gradient
    does not vanish with it. s_0 = 0 at every pass of the block."""
    def __init__(self, dim, ssm, weak_std):
        super().__init__()
        self.rank, self.state = ssm.rank, ssm.state
        self.scale = nn.Parameter(weak_(torch.empty(dim), weak_std))
        self.down = nn.Linear(dim, ssm.rank, bias=False)
        self.up = nn.Linear(ssm.rank, dim, bias=False)
        self.delta = nn.Linear(2 * dim, ssm.rank)
        self.b_proj = nn.Linear(dim, ssm.state, bias=False)
        self.c_proj = nn.Linear(dim, ssm.state, bias=False)
        self.a_log = nn.Parameter(torch.log(torch.arange(1, ssm.state + 1, dtype=torch.float32)).repeat(ssm.rank, 1))
        weak_(self.b_proj.weight, weak_std)
        weak_(self.c_proj.weight, weak_std)
        weak_(self.delta.weight, weak_std)
        with torch.no_grad():                                   # Delta starts in [1e-3, 1e-1], log-uniform (the inverse of softplus)
            dt = torch.exp(torch.rand(ssm.rank) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
            self.delta.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def step(self, z, u, temb, state):
        """z, u [B, N, d]; temb [B, d]; state [B, N, rho, n] or None -> (state, read [B, N, d] at unit rms over the item)."""
        dtype = z.dtype
        p = self.down(z).float()
        delta = F.softplus(self.delta(torch.cat([u, temb[:, None, :].expand_as(u)], -1)).float())
        b, c = self.b_proj(u).float(), self.c_proj(u).float()
        a = -torch.exp(self.a_log.float())
        write = (delta * p)[..., None] * b[..., None, :]
        state = write if state is None else torch.exp(delta[..., None] * a) * state + write
        read = normalize_read(self.up((state * c[..., None, :]).sum(-1).to(dtype)))
        return state, read
