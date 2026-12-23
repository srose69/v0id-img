"""FP32 PyTorch reference mHC, following DeepSeek arXiv:2512.24880, Eqs. 3/7/8.

Residual tensors are [..., streams, dim]. Mixing matrices index [input, output],
matching DeepSeek TileKernels' mhc_post_ref; they are transposed for matmul.
No fused kernels, shifted pre-mixing, quantization or distributed execution.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def normalized_flatten(x, eps):
    flat = x.float().flatten(-2)
    return flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)


def projected(x, weight, eps):
    """F.linear(normalized_flatten(x, eps), weight) without the normalised copy of the streams: the normalisation is a factor of the row, so it scales the result."""
    flat = x.float().flatten(-2)
    inv = (torch.linalg.vector_norm(flat, dim=-1, keepdim=True).square() / flat.shape[-1] + eps).rsqrt()
    return F.linear(flat, weight) * inv


def sinkhorn(logits, iterations=20, eps=1e-6):
    """DeepSeek's stabilized positive row/column normalization, approximately DS."""
    if iterations < 1 or logits.shape[-2] != logits.shape[-1]:
        raise ValueError('Sinkhorn requires a square matrix and positive iteration count')
    matrix = logits.float().softmax(-1) + eps
    matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    return matrix


class ManifoldHyperConnection(nn.Module):
    def __init__(self, dim, streams=4, iterations=20, eps=1e-6):
        super().__init__()
        if dim < 1 or streams < 2 or iterations < 1 or eps <= 0:
            raise ValueError('Invalid mHC dimensions, iterations or epsilon')
        self.dim, self.streams = dim, streams
        self.iterations, self.eps = iterations, eps
        width = streams * dim
        self.weight = nn.Parameter(torch.empty(streams * (streams + 2), width))
        self.alpha = nn.Parameter(torch.full((3,), .01))
        self.bias = nn.Parameter(torch.zeros(streams * (streams + 2)))
        nn.init.normal_(self.weight, std=1 / math.sqrt(width))
        with torch.no_grad():
            # DeepInfer's pre/post/res initialization values: 3 / 0 / 3.
            self.bias[:streams].fill_(3.)
            self.bias[2 * streams:].view(streams, streams).copy_(3 * torch.eye(streams))

    def mappings(self, x):
        if x.shape[-2:] != (self.streams, self.dim):
            raise ValueError('mHC input must end in [streams, dim]')
        with torch.autocast(device_type=x.device.type, enabled=False):
            dynamic = projected(x, self.weight.float(), self.eps)
            n = self.streams
            pre = (self.alpha[0].float() * dynamic[..., :n] + self.bias[:n].float()).sigmoid()
            post = 2 * (self.alpha[1].float() * dynamic[..., n:2*n]
                        + self.bias[n:2*n].float()).sigmoid()
            residual = (self.alpha[2].float() * dynamic[..., 2*n:]
                        + self.bias[2*n:].float()).unflatten(-1, (n, n))
            residual = sinkhorn(residual, self.iterations)
        return pre, post, residual

    def prepare(self, x):
        pre, post, residual = self.mappings(x)
        return _pre_mix(pre, x), (x, post, residual)

    def merge(self, branch, state):
        return self(state, branch)

    def forward(self, state, branch):
        return _merge(state, branch)


def _pre_mix(pre, x):
    """The input of a sublayer, sum_s pre_s x_s, without the [.., streams, dim] product that ``(pre[..., None] * x).sum(-2)`` would make."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return torch.einsum('...s,...sd->...d', pre, x.float()).to(x.dtype)


def _merge(state, branch):
    """x'_o = sum_i H[i][o] x_i + post_o branch: the post-scaled branch is added into the mixed streams in place (no second and third [.., streams, dim] temporary)."""
    x, post, residual = state
    with torch.autocast(device_type=x.device.type, enabled=False):
        mixed = residual.transpose(-1, -2) @ x.float()
        return mixed.addcmul_(post.unsqueeze(-1), branch.float().unsqueeze(-2)).to(x.dtype)


class StaticHyperConnection(nn.Module):
    """The static variant of the hyper-connection: the same streams and the same pre-mix, post-scale and doubly stochastic mix as ManifoldHyperConnection, but the
    mappings are learned constants that do not depend on the state, so a sublayer costs no projection of the flattened streams. Starts like the dynamic one."""
    def __init__(self, dim, streams=4, iterations=20, eps=1e-6):
        super().__init__()
        if dim < 1 or streams < 2 or iterations < 1 or eps <= 0:
            raise ValueError('Invalid static hyper-connection dimensions, iterations or epsilon')
        self.dim, self.streams, self.iterations, self.eps = dim, streams, iterations, eps
        self.pre_bias = nn.Parameter(torch.full((streams,), 3.))
        self.post_bias = nn.Parameter(torch.zeros(streams))
        self.res_bias = nn.Parameter(3 * torch.eye(streams))

    def mappings(self, x):
        if x.shape[-2:] != (self.streams, self.dim):
            raise ValueError('static hyper-connection input must end in [streams, dim]')
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.pre_bias.float().sigmoid(), 2 * self.post_bias.float().sigmoid(), sinkhorn(self.res_bias, self.iterations)

    def prepare(self, x):
        pre, post, residual = self.mappings(x)
        return _pre_mix(pre, x), (x, post, residual)

    def merge(self, branch, state):
        return self(state, branch)

    def forward(self, state, branch):
        return _merge(state, branch)


class HyperConnectionHead(nn.Module):
    """DeepSeek-style dynamic sigmoid readout, before the existing final RMSNorm."""
    def __init__(self, dim, streams=4, eps=1e-6):
        super().__init__()
        self.dim, self.streams, self.eps = dim, streams, eps
        self.weight = nn.Parameter(torch.empty(streams, streams * dim))
        self.alpha = nn.Parameter(torch.tensor(.01))
        self.bias = nn.Parameter(torch.full((streams,), 3.))
        nn.init.normal_(self.weight, std=1 / math.sqrt(streams * dim))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(normalized_flatten(x, self.eps), self.weight.float())
            pre = (self.alpha.float() * logits + self.bias.float()).sigmoid()
            return (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)
