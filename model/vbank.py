"""The visual bank: a memory that is addressed by the n-grams of the command crossed with codes of the latent of the source token, and what a block reads from it.

The codes are the signs of the principal components of the latent of a token (``VisualBank.fit`` finds them once, the checkpoint keeps them), the slots are
integer hashes computed on the device from the latent of the source and the hashes of the n-grams of the command (training/imgprompt.py): nothing here depends on
the noisy tokens or on sigma, so a sample's slots, and the rows they select (``VisualBank.prepare``), are made once and serve every block and every step.
"""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from .bank import Balanced
from .common import rms, weak_
from .config import VBANK_KEYS, vbank_sizes

INT_MAX = (1 << 63) - 1


def signed(value):
    return value - (1 << 64) if value >= 1 << 63 else value


MULTIPLIERS = (signed(0xbf58476d1ce4e5b9), signed(0x94d049bb133111eb))          # the constants of splitmix64


def shift_right(x, k):
    """The logical shift of a 64-bit integer tensor."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def mix64(x):
    """The finalizer of splitmix64 on int64 tensors (the products wrap around)."""
    x = x ^ shift_right(x, 30)
    x = x * MULTIPLIERS[0]
    x = x ^ shift_right(x, 27)
    x = x * MULTIPLIERS[1]
    return x ^ shift_right(x, 31)


@dataclass
class VisualPrep:
    """What the blocks read from the bank in one pass of the trunk: the slots of every token [B, N, K] (-1 = none) with the rows they select, their inverse
    rms and their selection bias. ``rows`` and ``inv_rms`` are None in a lazy prep (the kernels of inference read the rows from the table by slot, and a matrix of the
    candidates of every token is N K row_dim numbers, 300 MB for a 2K picture); ``table_inv`` [table rows] is the inverse rms of every row of the table."""
    slots: Any
    valid: Any
    rows: Any
    inv_rms: Any
    bias: Any
    bank: Any
    table_inv: Any = None

    def per_token(self):
        """(rows [B, N, K, row_dim], inverse rms [B, N, K]): made, and kept, when the prep is lazy and a block runs in PyTorch."""
        if self.rows is None:
            index = self.slots.clamp_min(0)
            self.rows, self.inv_rms = self.bank.rows[index], self.table_inv[index]
        return self.rows, self.inv_rms


class VisualBank(Balanced):
    """Tables of ``keys * heads`` heads (each with its own prime number of rows, vbank_sizes) laid out one after another; rows of ``row_dim``.
    ``mean`` and ``basis`` [fine_bits, channels] (orthonormal rows) are the projection of the codes: random until ``fit``, then the principal components."""
    def __init__(self, vbank, channels):
        super().__init__()
        self.cfg, self.channels = vbank, channels
        sizes = vbank_sizes(vbank)
        self.rows = nn.Parameter(torch.randn(sum(sizes), vbank.row_dim))                            # unit rms, as the rows of the text bank
        self.init_balance(sum(sizes), vbank.bias_lr)
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        drawn = np.random.default_rng(vbank.seed + 7919).integers(0, 1 << 62, size=(len(VBANK_KEYS), vbank.heads), dtype=np.int64)
        salts = drawn[[VBANK_KEYS.index(name) for name in vbank.keys]]             # the salts of a key do not depend on which other keys the config has
        for name, value in (('sizes', sizes), ('offsets', offsets), ('salts', salts)):
            self.register_buffer(name, torch.as_tensor(np.asarray(value, np.int64)).view(len(vbank.keys), vbank.heads), persistent=False)
        generator = torch.Generator().manual_seed(vbank.seed)
        basis = torch.linalg.qr(torch.randn(channels, vbank.fine_bits, generator=generator))[0].t().contiguous()
        self.register_buffer('mean', torch.zeros(channels))
        self.register_buffer('basis', basis)
        self.register_buffer('fitted', torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def fit(self, tokens):
        """The principal components of the latent tokens [M, channels] of a sample of the data."""
        x = tokens.float().reshape(-1, self.channels)
        mean = x.mean(0)
        centered = x - mean
        values, vectors = torch.linalg.eigh(centered.t() @ centered / len(x))
        top = vectors[:, torch.argsort(values, descending=True)[:self.cfg.fine_bits]]
        self.mean.copy_(mean)
        self.basis.copy_(top.t())
        self.fitted.fill_(True)

    @torch.no_grad()
    def codes(self, z, grid):
        """z [B, N, channels] (the latent of the source) -> {'coarse', 'fine', 'right', 'down', 'left', 'up': [B, N], 'frame': [B]}. The neighbours are the coarse codes of
        the tokens beside this one on the grid (2^coarse_bits beyond its edge), the frame is the code of the mean of all tokens."""
        v, (h, w), device = self.cfg, grid, z.device
        with torch.autocast(device_type=device.type, enabled=False):
            p = (z.float() - self.mean.float()) @ self.basis.float().t()            # float whatever the dtype of the model (``half()`` casts the buffers)
        bits = (p > 0).long()
        pack = lambda b: (b * (1 << torch.arange(b.shape[-1] - 1, -1, -1, device=device))).sum(-1)
        coarse, fine = pack(bits[..., :v.coarse_bits]), pack(bits)
        grid_codes = coarse.view(-1, h, w)
        edge = lambda like: torch.full_like(like, 1 << v.coarse_bits)
        beside = {'right': torch.cat([grid_codes[:, :, 1:], edge(grid_codes[:, :, :1])], 2), 'left': torch.cat([edge(grid_codes[:, :, :1]), grid_codes[:, :, :-1]], 2),
                  'down': torch.cat([grid_codes[:, 1:], edge(grid_codes[:, :1])], 1), 'up': torch.cat([edge(grid_codes[:, :1]), grid_codes[:, :-1]], 1)}
        return {'coarse': coarse, 'fine': fine, **{name: code.reshape_as(coarse) for name, code in beside.items()},
                'frame': pack((p.mean(1)[:, :v.frame_bits] > 0).long())}

    def key_values(self, codes):
        """The integer of every key of the config for every token [B, N, keys]: what goes into the hash of a slot together with the n-gram."""
        width, coarse = self.cfg.coarse_bits + 1, codes['coarse']
        values = {'fine': codes['fine'], 'ahead': coarse | codes['right'] << width | codes['down'] << 2 * width,
                  'behind': coarse | codes['left'] << width | codes['up'] << 2 * width, 'frame': coarse | codes['frame'][:, None] << width}
        return torch.stack([values[name] for name in self.cfg.keys], -1)

    @torch.no_grad()
    def slots(self, z, grid, grams):
        """The candidate slots of every token: z [B, N, channels], grams [B, G] int64 (hashes of the n-grams of the command, -1 = none) -> [B, N, K] int64,
        K = G * keys * heads, in the order [n-gram][key][head]."""
        b, n, _ = z.shape
        keys = self.key_values(self.codes(z, grid))                                                                                   # [B, N, keys]
        inner = mix64(keys[..., None] + self.salts)                                                                                   # [B, N, keys, heads]
        outer = mix64(grams.view(b, 1, -1, 1, 1) ^ inner[:, :, None])                                                                 # [B, N, G, keys, heads]
        slots = self.offsets + (outer & INT_MAX) % self.sizes
        slots = slots.masked_fill((grams < 0).view(b, 1, -1, 1, 1), -1)
        return slots.reshape(b, n, -1)

    def prepare(self, slots, gather=True):
        """The rows of the slots of a pass, once: the table is read here and not in every block. ``gather`` False: only the slots, the bias and the inverse rms of the
        table (a lazy prep, for the kernels, which read the rows by slot)."""
        valid = slots >= 0
        index = slots.clamp_min(0)
        inverse = (torch.linalg.vector_norm(self.rows.float(), dim=-1).square() / self.cfg.row_dim + 1e-6).rsqrt()
        if not gather:
            return VisualPrep(slots, valid, None, None, self.selection_bias[index], self, inverse)
        return VisualPrep(slots, valid, self.rows[index], inverse[index], self.selection_bias[index], self, inverse)


class VisualReader(nn.Module):
    """The read of one block: q_i = W_q RMSNorm(u_i) + W_tq temb (the time enters the query directly, in the width of a row); a = <q_i, m_s / rms(m_s)> / sqrt(d_h); alpha = sigmoid(sign(a) sqrt(max(|a|, 1e-6)));
    the top k of alpha + b over the candidates of the token; r_i = W_v (sum alpha m_s / sum alpha). The rows and W_v start at the usual scale of a table and of a linear layer, so the read is at a
    scale that the experts can use from the first step (a read of about 0.3 against an input of 1)."""
    def __init__(self, dim, vbank, weak_std):
        super().__init__()
        self.top_k, self.row_dim = vbank.top_k, vbank.row_dim
        self.query_proj = nn.Linear(dim, vbank.row_dim, bias=False)
        self.time_proj = nn.Linear(dim, vbank.row_dim, bias=False)
        self.value_proj = nn.Linear(vbank.row_dim, vbank.read_dim, bias=False)

    def forward(self, u, temb, prep):
        """u [B, N, d], temb [B, d] -> [B, N, d_r]."""
        weight = self.query_proj.weight.dtype
        x = u.to(weight)
        q = (self.query_proj(rms(x)) + self.time_proj(temb.to(weight))[:, None, :]).float()
        rows, inv_rms = prep.per_token()
        a = torch.matmul(rows, q.unsqueeze(-1).to(rows.dtype)).squeeze(-1).float() * inv_rms / math.sqrt(self.row_dim)
        alpha = torch.sigmoid(torch.sign(a) * a.abs().clamp_min(1e-6).sqrt())
        score = (alpha + prep.bias).masked_fill(~prep.valid, float('-inf'))
        chosen = torch.topk(score, self.top_k, dim=-1).indices
        picked = alpha.gather(-1, chosen) * prep.valid.gather(-1, chosen)
        weights = torch.zeros_like(alpha).scatter(-1, chosen, picked / picked.sum(-1, keepdim=True).clamp_min(1e-9))
        mixed = torch.matmul(weights.unsqueeze(-2).to(rows.dtype), rows).squeeze(-2)
        prep.bank.observe(prep.slots, prep.slots.gather(-1, chosen))
        return self.value_proj(mixed.to(weight)).to(u.dtype)
