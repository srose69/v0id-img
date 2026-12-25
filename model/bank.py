"""The n-gram bank, the "visual memory". The tables are shared by all blocks and samples; the candidate slots of a sample
come from the hashes of the n-grams of its prompt (training/imgprompt.py), and every block reads them with a router of its own that works in
parallel with the router of the experts."""
import math

import torch
from torch import nn

from .config import head_sizes
from .layers import RMSNorm
from .common import rms


class Balanced(nn.Module):
    """b_s: a selection bias per slot of a bank, balanced on the slots that were candidates in the batch (aux-loss-free)."""
    def init_balance(self, size, bias_lr):
        self.size, self.bias_lr = size, bias_lr
        self.register_buffer('selection_bias', torch.zeros(size))
        self.register_buffer('load', torch.zeros(size))
        self.register_buffer('candidate', torch.zeros(size, dtype=torch.bool))

    def observe(self, candidates, picked):
        """Count a batch: the slots that were candidates and the slots that were chosen (flat tensors of slot ids, -1 = none)."""
        if not self.training:
            return
        with torch.no_grad():
            self.candidate[candidates[candidates >= 0]] = True
            self.load.add_(torch.bincount(picked[picked >= 0], minlength=self.size).float())

    @torch.no_grad()
    def update_bias(self):
        """b_s += lr * sign(mean_C load - load_s), on the candidate slots of the batch only."""
        if not self.training or not self.candidate.any():
            return
        mean = self.load[self.candidate].mean()
        step = self.bias_lr * (mean - self.load).sign()
        self.selection_bias.add_(step * self.candidate)
        self.load.zero_()
        self.candidate.zero_()


class NgramBank(Balanced):
    """One dense table of ``orders * heads_per_order`` heads, each with its own prime number of rows (head_sizes), rows of ``row_dim``,
    laid out one after another as in the MultiHeadEmbedding of Engram: the flat slot id is the offset of the head plus the hash."""
    def __init__(self, bank):
        super().__init__()
        self.cfg = bank
        self.sizes = head_sizes(bank)
        self.rows = nn.Parameter(torch.randn(sum(self.sizes), bank.row_dim))                       # unit rms, as the rows of any table of embeddings: what a block reads from the bank is at the scale of its input
        self.init_balance(sum(self.sizes), bank.bias_lr)

    def lookup(self, slots):
        """slots [B, C] (-1 = none) -> rows [B, C, row_dim], valid [B, C]."""
        valid = slots >= 0
        return self.rows[slots.clamp_min(0)], valid

    def note(self, slots, valid, chosen):
        """Count the loads of a batch: slots [B, C], chosen [B, N, k] indices into C (-1: no slot) with their validity."""
        if not self.training:
            return
        index = chosen.reshape(chosen.shape[0], -1)
        self.observe(slots[valid], slots.gather(1, index.clamp_min(0)).masked_fill(index < 0, -1))


class MemoryReader(nn.Module):
    """The router of the memory of one block: k_s = RMSNorm(W_k m_s); a = <k_s, q_i> / sqrt(d_k) with q_i = RMSNorm(u_i) + W_tq temb;
    alpha = sigmoid(sign(a) sqrt(max(|a|, 1e-6))) (the gating of Engram); the top k_m of alpha + b_m; r_i = sum alpha/sum(alpha) W_v m_s."""
    def __init__(self, dim, bank, eps):
        super().__init__()
        self.dim, self.top_k = dim, bank.top_k
        self.key_proj = nn.Linear(bank.row_dim, dim, bias=False)
        self.value_proj = nn.Linear(bank.row_dim, bank.read_dim, bias=False)
        self.time_proj = nn.Linear(dim, dim, bias=False)
        self.key_norm = RMSNorm(dim, eps)

    def prepare(self, bank, slots):
        """Once per forward: keys and values of the candidate slots of the batch."""
        rows, valid = bank.lookup(slots)
        return {'slots': slots, 'valid': valid, 'k': self.key_norm(self.key_proj(rows)), 'v': self.value_proj(rows), 'bank': bank}

    def forward(self, u, temb, prep):
        slots, valid, bank = prep['slots'], prep['valid'], prep['bank']
        if slots.shape[1] == 0:
            return u.new_zeros(u.shape[0], u.shape[1], prep['v'].shape[-1])
        q = rms(u) + self.time_proj(temb)[:, None, :]
        a = torch.einsum('bnd,bcd->bnc', q.float(), prep['k'].float()) / math.sqrt(self.dim)
        alpha = torch.sigmoid(torch.sign(a) * a.abs().clamp_min(1e-6).sqrt())
        score = (alpha + bank.selection_bias[slots.clamp_min(0)][:, None, :]).masked_fill(~valid[:, None, :], float('-inf'))
        k = min(self.top_k, slots.shape[1])
        chosen = torch.topk(score, k, dim=-1).indices
        picked_valid = valid.gather(1, chosen.reshape(chosen.shape[0], -1)).reshape(chosen.shape)
        alpha_k = alpha.gather(-1, chosen) * picked_valid
        weights = alpha_k / alpha_k.sum(-1, keepdim=True).clamp_min(1e-9)
        values = prep['v'].gather(1, chosen.reshape(chosen.shape[0], -1, 1).expand(-1, -1, prep['v'].shape[-1]))
        out = (values.reshape(*chosen.shape, -1).float() * weights[..., None]).sum(-2)
        bank.note(slots, valid, chosen)
        return out.to(u.dtype)
