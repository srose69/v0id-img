"""The residual connections and the per-layer embeddings of v0id-img: the four residual types (layers.py, hyper_connections.py) and the PLE (ple.py), used by
the text layers of the prompt and by the blocks of the trunk (a block may choose its own type among those that share the layout of the state).

A residual object has ``prepare(state) -> (input, kept)`` and ``merge(branch, kept) -> state``: the sublayer reads ``input`` and its branch (the output of the
sublayer, which the modulator has already multiplied by its gate) is added to the state. plain: ``state + branch`` (no parameters); gate: ``state + sigmoid(W state
+ b) branch``; mhc: the state has ``streams`` streams, ``input`` is their pre-mixed sum and ``merge`` mixes the streams with a doubly stochastic matrix and adds the
post-scaled branch to each. ``expand`` makes the initial state, ``Readout`` the single stream that the norm and the head read.
"""
import torch
from torch import nn

from .config import STREAMED
from .hyper_connections import HyperConnectionHead, ManifoldHyperConnection, StaticHyperConnection
from .layers import GatedResidual
from .ple import PerLayerEmbeddingRead, PLERMSNorm
from .common import weak_


def make_residual(cfg, kind=None):
    """A residual connection for one sublayer: of the type ``kind`` (a block's own), by default of ``cfg.residual``. The matrix of the gate type starts as weak
    noise, like every other gate."""
    r, kind = cfg.residual, kind or cfg.residual.type
    if kind == 'mhc':
        return ManifoldHyperConnection(cfg.dim, r.streams, r.sinkhorn_iters, cfg.norm_eps)
    if kind == 'static':
        return StaticHyperConnection(cfg.dim, r.streams, r.sinkhorn_iters, cfg.norm_eps)
    module = GatedResidual(cfg.dim, kind == 'gate')
    if module.weight is not None:
        weak_(module.weight, cfg.init.weak_std)
    return module


def expand(cfg, x):
    """[..., d] -> [..., streams, d] for the types with streams (mhc, static; every stream starts as the input), unchanged otherwise."""
    if cfg.residual.type not in STREAMED:
        return x
    return x.unsqueeze(-2).expand(*x.shape[:-1], cfg.residual.streams, x.shape[-1]).contiguous()


class Readout(nn.Module):
    """The sigmoid mix of the streams of mhc before the final norm (HyperConnectionHead); the identity for the other types."""
    def __init__(self, cfg):
        super().__init__()
        self.head = HyperConnectionHead(cfg.dim, cfg.residual.streams, cfg.norm_eps) if cfg.residual.type in STREAMED else None

    def forward(self, x):
        return x if self.head is None else self.head(x)


def make_read(cfg):
    """The read of a per-layer embedding after a layer. Its output norm starts as weak noise, so the layer starts almost as it was."""
    read = PerLayerEmbeddingRead(cfg.dim, cfg.ple.dim, cfg.norm_eps)
    weak_(read.output_norm.weight, cfg.init.weak_std)
    return read


class TrunkPLE(nn.Module):
    """The per-layer inputs of the blocks: the projection of the initial state of the tokens, normalized (the projected part of PerLayerEmbeddingBank; a token
    of the picture has no id for a table). y0 [B, N, d] -> [B, N, layers, ple_dim]."""
    def __init__(self, dim, ple_dim, layers, eps):
        super().__init__()
        self.layers, self.ple_dim = layers, ple_dim
        self.embedding_proj = nn.Linear(dim, layers * ple_dim, bias=False)
        self.projection_norm = PLERMSNorm(ple_dim, eps)
        self.register_buffer('projection_scale', torch.tensor(dim ** -.5), persistent=False)
        self.register_buffer('input_scale', torch.tensor(2. ** -.5), persistent=False)

    def forward(self, y0):
        projected = self.embedding_proj(y0) * self.projection_scale.to(y0.dtype)
        projected = self.projection_norm(projected.reshape(*y0.shape[:-1], self.layers, self.ple_dim))
        return projected * self.input_scale.to(y0.dtype)
