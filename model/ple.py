"""Gemma 3n per-layer embeddings: lookup, input mixing and gated reads.

Equations follow transformers v4.57.3 modeling_gemma3n.py (get_per_layer_inputs,
project_per_layer_inputs and the per-layer decoder operations). Reads are applied to
the residual stream(s) of this model.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class PLERMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        z = x.float()
        normalized = z / torch.sqrt(z.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class PerLayerEmbeddingBank(nn.Module):
    def __init__(self, vocab_size, dim, ple_dim, eps, layers):
        super().__init__()
        self.layers, self.ple_dim = layers, ple_dim
        self.token_table = nn.Embedding(vocab_size, layers * ple_dim)
        self.embedding_proj = nn.Linear(dim, layers * ple_dim, bias=False)
        self.projection_norm = PLERMSNorm(ple_dim, eps)
        self.register_buffer('embedding_scale', torch.tensor(math.sqrt(ple_dim)), persistent=False)
        self.register_buffer('projection_scale', torch.tensor(dim ** -.5), persistent=False)
        self.register_buffer('input_scale', torch.tensor(2. ** -.5), persistent=False)

    def forward(self, original_embeddings, ids):
        shape = (*ids.shape, self.layers, self.ple_dim)
        lookup = self.token_table(ids) * self.embedding_scale.to(self.token_table.weight.dtype)
        lookup = lookup.reshape(shape)
        projected = self.embedding_proj(original_embeddings)
        projected = projected * self.projection_scale.to(original_embeddings.dtype)
        projected = self.projection_norm(projected.reshape(shape))
        return (projected + lookup) * self.input_scale.to(original_embeddings.dtype)


class PerLayerEmbeddingRead(nn.Module):
    def __init__(self, dim, ple_dim, eps):
        super().__init__()
        self.gate = nn.Linear(dim, ple_dim, bias=False)
        self.out_proj = nn.Linear(ple_dim, dim, bias=False)
        self.output_norm = PLERMSNorm(dim, eps)

    def forward(self, hidden, per_layer_input):
        if hidden.ndim == per_layer_input.ndim + 1:
            per_layer_input = per_layer_input.unsqueeze(-2)
        gated = F.gelu(self.gate(hidden), approximate='tanh') * per_layer_input
        return self.output_norm(self.out_proj(gated))
