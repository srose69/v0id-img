"""v0id-img: the denoiser of the editor. ``encode_prompt`` builds the prefix once per sample, ``forward`` runs the trunk on the noisy
tokens of the target together with the source and returns the velocity of every outer iteration."""
import math
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from training import chatml as C
from .config import SOFT_STATS_DIM
from .layers import RMSNorm
from .attention import TextAttention
from .bank import NgramBank
from .ple import PerLayerEmbeddingBank
from .block import ImgBlock, LOOP0, Modulator, n_sets
from .common import modulate, sinusoid, weak_
from .experts import SwiGLUExpert
from .residual import Readout, TrunkPLE, expand, make_read, make_residual
from .rope import axial_cos_sin, grid_positions
from .vbank import VisualBank


class TextBlock(nn.Module):
    """A layer of TextLayers: causal GQA, then a dense SwiGLU, each added by the residual connection of the config; then, with PLE, the read of the per-layer
    embedding of the token ids."""
    def __init__(self, cfg, with_ple):
        super().__init__()
        t = cfg.text_layers
        self.norm_attn, self.norm_mlp = RMSNorm(cfg.dim, cfg.norm_eps), RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = TextAttention(cfg.dim, t.heads, t.kv_heads, cfg.rope.theta)
        self.mlp = SwiGLUExpert(cfg.dim, t.hidden)
        self.attn_residual, self.mlp_residual = make_residual(cfg), make_residual(cfg)
        self.ple_read = make_read(cfg) if with_ple else None

    def forward(self, x, per_layer_input=None):
        layer_input, kept = self.attn_residual.prepare(x)
        x = self.attn_residual.merge(self.attn(self.norm_attn(layer_input)), kept)
        layer_input, kept = self.mlp_residual.prepare(x)
        x = self.mlp_residual.merge(self.mlp(self.norm_mlp(layer_input)), kept)
        return x if self.ple_read is None else x + self.ple_read(x, per_layer_input)


@dataclass
class Prefix:
    """P = [T; S] of one batch. T [B, L, d] (text part, then the block of statistics), S [B, K, d] or None, pad [B, L + K] bool
    (True at the PAD positions of the text part), kv: {block index: (K, V)} of the prefix, filled once."""
    T: Any
    S: Optional[Any]
    P: Any
    pad: Any
    kv: Optional[dict] = None


@dataclass
class Output:
    velocities: List[Any]            # [(ro, v_hat [B, N, 128])] for the outer iterations that have a head, the last one last
    signature: Optional[Any] = None  # mean softmax of the normalised router logits per (block, iteration), concatenated [B, sum R_in * E], averaged over the outer iterations


def index_features(count, dim, period):
    """[count, dim]: the sinusoidal features of the numbers 1..count with what the rows have in common taken out (the slow frequencies are alike for neighbouring numbers, and a
    row that differs from the others by a hundredth is not a number), every row at unit rms: the time embedding is at about that scale, so the number of a round or of an
    iteration is as visible as the noise level. Two periods keep the round and the iteration apart: round 2 of iteration 1 is not round 1 of iteration 2."""
    features = sinusoid(torch.arange(1, count + 1, dtype=torch.float32), dim, period)
    if count > 1:
        features = features - features.mean(0, keepdim=True)
    return features / features.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)


class _Pass:
    """What the blocks of one outer iteration share: the modulation, the time embeddings, RoPE, the prefix K/V and the memory of the bank."""
    def __init__(self, model, temb_ro, grid, prefix, slots, inner, collect, device, memory, kernels=None, ple=None, vprep=None, sigma=None, ro=1):
        self.model, self.temb_ro, self.grid, self.prefix, self.slots, self.inner, self.collect = model, temb_ro, grid, prefix, slots, inner, collect
        self.sigma, self.ro = sigma, ro                 # the noise level [B] and the round of the outer loop: the angles of the rotation of the router
        self.vprep = vprep                          # the rows of the visual bank selected for this sample (model/vbank.py), shared by the blocks
        self.kernels = kernels                      # model/kernels.py: the blocks run model/fused.py
        self.ple = ple or {}                        # block index -> the per-layer input [B, N, ple_dim] of the block
        self.kv_shared = {}                         # block index -> the (k, v, sink_k) a block exports to the blocks that read from it
        self.mod_all = model.modulator(temb_ro)
        self.cos, self.sin = axial_cos_sin(model.cfg.rope.axes_dims, model.cfg.rope.theta, grid_positions(*grid, device=device))
        self._loop_temb, self._loop_mod, self._loop_rot, self._memory = {}, {}, {}, memory

    def prefill(self):
        """Everything the blocks share is computed before the first block runs: gradient checkpointing recomputes a block, and a cache that
        was filled inside one checkpointed block must not be read by another."""
        for r in range(1, max(block.loops(self) for block in self.model.blocks) + 1):
            self.loop_mod(r)
            self.loop_rot(r)
        for block in self.model.blocks:
            if block.attn is not None and not block.attn.shares_kv:
                self.kv(block)
            if block.reader is not None:
                self.memory(block)

    def loop_temb(self, r):
        if r not in self._loop_temb:
            e_in = self.model.e_in
            self._loop_temb[r] = self.temb_ro + e_in[min(r, e_in.shape[0]) - 1]
        return self._loop_temb[r]

    def loop_rot(self, r):
        """The time as a rotation (model.rotation): (cos, sin) [B, d / 2] of the angles of the pairs of channels at this noise level, round and iteration."""
        if r not in self._loop_rot:
            self._loop_rot[r] = self.model.rotation(self.sigma, self.ro, r)
        return self._loop_rot[r]

    def loop_mod(self, r):
        if r not in self._loop_mod:
            self._loop_mod[r] = self.model.modulator(self.loop_temb(r), LOOP0 + min(r, self.model.max_loops) - 1)
        return self._loop_mod[r]

    def kv(self, block):
        """K/V of the prefix for the attention of ``block``: its own, or those of the block it reads from (kv_from)."""
        owner = block.index if block.block.attn.kv_from is None else block.block.attn.kv_from
        if self.prefix.kv is None:
            self.prefix.kv = {}
        if owner not in self.prefix.kv:
            self.prefix.kv[owner] = self.model.blocks[owner].attn.prefix_kv(self.prefix.P, self.prefix.pad)
        return self.prefix.kv[owner]

    def kv_source(self, block):
        """The (k, v, sink_k) of the block that ``block`` reads its keys and values from, or None when it has its own."""
        source = block.block.attn.kv_from
        return None if source is None else self.kv_shared[source]

    def memory(self, block):
        if block.index not in self._memory:
            slots = self.slots
            if slots is None:
                slots = torch.zeros(self.temb_ro.shape[0], 0, dtype=torch.long, device=self.temb_ro.device)
            self._memory[block.index] = block.reader.prepare(self.model.bank, slots)
        return self._memory[block.index]


class V0IDImg(nn.Module):
    def __init__(self, cfg, radio_dim=None):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.dim, cfg.prompt
        self.max_loops = cfg.max_inner_train
        self.checkpoint_blocks = False
        self._fast = self._kernels = None
        # prompt
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.up = nn.Linear(cfg.embedding_dim, d, bias=False)
        self.text_layers = nn.ModuleList([TextBlock(cfg, cfg.ple_text) for _ in range(cfg.text_layers.count)])
        self.text_ple = PerLayerEmbeddingBank(cfg.vocab_size, d, cfg.ple.dim, cfg.norm_eps, cfg.text_layers.count) if cfg.ple_text else None
        self.text_readout = Readout(cfg)
        self.text_norm = RMSNorm(d, cfg.norm_eps)
        from training.imgprompt import VECTOR_DIM
        self.stat_proj = nn.Linear(VECTOR_DIM, p.stats.continuous * d, bias=False) if p.stats.continuous else None
        # image side
        channels = cfg.vae.token_channels
        self.noisy_in = nn.Linear(channels, d)                                  # E_n
        self.source_in = nn.Linear(channels, d)                                 # E_s
        if cfg.radio is not None:
            radio_dim = cfg.radio.dim or radio_dim
            if radio_dim is None:
                raise ValueError('radio.dim is null: pass radio_dim (D of the model) when creating V0IDImg')
            self.radio_in = nn.Linear(radio_dim, d, bias=False)                 # W_r
        else:
            self.radio_in = None
        # time and iterations
        self.time_in, self.time_out = nn.Linear(256, d), nn.Linear(d, d)
        self.e_out = nn.Parameter(index_features(cfg.loops.train, d, 100.0))                 # the round of the outer loop and the iteration of the inner one: features of their
        self.e_in = nn.Parameter(index_features(self.max_loops, d, 10000.0))                 # numbers at the scale of the time itself, learned from there
        if d % 2:
            raise ValueError('dim must be even: the time rotates pairs of channels')
        pairs = d // 2                                                                      # the time as an element of SO(2)^(d/2): an angle for every pair of channels
        self.register_buffer('rot_freq', math.pi * 64.0 ** (torch.arange(pairs, dtype=torch.float32) / max(pairs - 1, 1)))     # rad per unit of sigma: from half a turn to 32 turns
        self.rot_out = nn.Parameter(torch.rand(cfg.loops.train, pairs) * 2 * math.pi)       # the phase of a round of the outer loop, and
        self.rot_in = nn.Parameter(torch.rand(self.max_loops, pairs) * 2 * math.pi)         # of an iteration of the inner one: angles add, the rotations compose
        self.modulator = Modulator(d, cfg.modulator.bottleneck, n_sets(self.max_loops), cfg.init.weak_std)
        self.bank = NgramBank(cfg.bank) if cfg.bank is not None else None
        self.vbank = VisualBank(cfg.vbank, channels) if cfg.vbank is not None else None
        self.blocks = nn.ModuleList([ImgBlock(cfg, block, i, self.max_loops) for i, block in enumerate(cfg.blocks)])
        self.ple_slot = {block: slot for slot, block in enumerate(cfg.ple_blocks)}
        self.trunk_ple = TrunkPLE(d, cfg.ple.dim, len(self.ple_slot), cfg.norm_eps) if self.ple_slot else None
        self.readout = Readout(cfg)
        # head: AdaLN_cont and proj_out
        self.head_mod = nn.Linear(d, 2 * d)
        self.proj_out = nn.Linear(d, channels)
        weak_(self.proj_out.weight, cfg.init.weak_std)
        nn.init.zeros_(self.proj_out.bias)
        # auxiliary heads of the losses
        stat_in = d * (int(p.stats.tokens) + int(p.stats.continuous > 0))
        self.stat_head = nn.Sequential(nn.Linear(stat_in, d), nn.SiLU(), nn.Linear(d, SOFT_STATS_DIM)) if stat_in else None
        self.signature_dim = sum(b.loops.train * b.ffn.experts for b in cfg.blocks)
        self.align_head = nn.Sequential(nn.Linear(self.signature_dim, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.normal_(self.embedding.weight, std=0.02)
        if self.text_ple is not None:
            nn.init.normal_(self.text_ple.token_table.weight, std=0.02)
        self.init_bin_embeddings()

    # ------------------------------------------------------------------------------------------------------------------ prompt
    @torch.no_grad()
    def init_bin_embeddings(self):
        """Emb[bin_k] = R sinusoid_16(k / 31): neighbouring levels start close."""
        gen = torch.Generator().manual_seed(7)
        proj = torch.randn(self.cfg.embedding_dim, 16, generator=gen) * 0.25
        u = torch.arange(C.IMG_BINS, dtype=torch.float32) / (C.IMG_BINS - 1)
        freqs = torch.pi * 2.0 ** torch.arange(8, dtype=torch.float32)
        feats = torch.cat([torch.sin(u[:, None] * freqs), torch.cos(u[:, None] * freqs)], -1)
        self.embedding.weight[C.BIN_FIRST:C.BIN_FIRST + C.IMG_BINS] = (feats @ proj.T).to(self.embedding.weight)

    def encode_prompt(self, ids, stat_vec=None, cache_kv=False):
        """ids [B, L] int64, stat_vec [B, 3815] (s(x)) -> Prefix. Everything here is independent of sigma and of the noisy tokens."""
        p = self.cfg.prompt
        original = self.up(self.embedding(ids))
        payloads = self.text_ple(original, ids).unbind(-2) if self.text_ple is not None else [None] * len(self.text_layers)
        x = expand(self.cfg, original)
        for layer, payload in zip(self.text_layers, payloads):
            x = layer(x, payload)
        T = self.text_norm(self.text_readout(x))
        S = None
        if self.stat_proj is not None:
            if stat_vec is None:
                raise ValueError('the config has continuous stat tokens: pass stat_vec')
            S = self.stat_proj(stat_vec.to(T.dtype)).view(ids.shape[0], p.stats.continuous, self.cfg.dim)
        P = T if S is None else torch.cat([T, S], 1)
        pad = torch.zeros(P.shape[:2], dtype=torch.bool, device=ids.device)
        pad[:, :p.text_len] = ids[:, :p.text_len] == C.PAD
        prefix = Prefix(T, S, P, pad)
        if cache_kv:
            prefix.kv = {b.index: b.attn.prefix_kv(P, pad) for b in self.blocks if b.attn is not None and not b.attn.shares_kv}
        return prefix

    def pooled_text(self, prefix, valid):
        """mean_pool(T[valid]) [B, d]: valid [B, L] bool over the text part."""
        T = prefix.T[:, :valid.shape[1]]
        valid = valid.to(T.dtype)[..., None]
        return (T * valid).sum(1) / valid.sum(1).clamp_min(1.0)

    def predict_stats(self, prefix):
        """Ŝ(x, q) [B, 82]: the head on the block of statistics (pooled T at its positions) and on S."""
        if self.stat_head is None:
            raise ValueError('no statistics path in this config')
        p, parts = self.cfg.prompt, []
        if p.stats.tokens:
            parts.append(prefix.T[:, p.text_len:p.text_len + p.stats_len].mean(1))
        if prefix.S is not None:
            parts.append(prefix.S.mean(1))
        return self.stat_head(torch.cat(parts, -1))

    def align(self, signature):
        """MLP_a(g) [B, d]: compared with the pooled command (the alignment loss of the routes)."""
        return self.align_head(signature)

    # ------------------------------------------------------------------------------------------------------------------ trunk
    def time_embedding(self, sigma):
        return self.time_out(F.silu(self.time_in(sinusoid(sigma * 1000.0, 256).to(self.time_in.weight.dtype))))

    def rotation(self, sigma, ro, r):
        """The time of a pass as a rotation of the channels in pairs, the element of SO(2)^(d/2) that RoPE uses for a position: the angle of pair i is
        omega_i sigma + phi_out[ro]_i + phi_in[r]_i (the three rotations commute, so the angles add). -> cos, sin [B, d / 2] in float32."""
        angles = sigma.float()[:, None] * self.rot_freq[None] + self.rot_out[min(ro, self.rot_out.shape[0]) - 1] + self.rot_in[min(r, self.rot_in.shape[0]) - 1]
        return angles.cos(), angles.sin()

    def head(self, y, temb):
        shift, scale = self.head_mod(F.silu(temb)).chunk(2, -1)
        return self.proj_out(modulate(self.readout(y), shift[:, None], scale[:, None], self.cfg.norm_eps))

    def visual_prep(self, source, grid, vgrams):
        """The visual bank for a sample: the slots of its tokens from the latent of the source and the hashes of the n-grams of the command (``vgrams`` [B, G]),
        and their rows. None when no block reads the bank. Pass it to ``forward`` as ``vprep`` to keep it over the steps of a sampler."""
        if self.vbank is None or not any(block.vmemory for block in self.cfg.blocks):
            return None
        if vgrams is None:
            raise ValueError('the config has a visual bank: pass vgrams (the hashes of the n-grams of the command)')
        lazy = self._fast is not None and not self.training and not torch.is_grad_enabled()       # the kernels of inference read the rows by slot: no matrix of them
        return self.vbank.prepare(self.vbank.slots(source, grid, vgrams.to(source.device)), gather=not lazy)

    def forward(self, noisy, source, radio, sigma, prefix, grid, slots=None, outer=None, inner=None, all_heads=None, collect=None, vgrams=None, vprep=None):
        """noisy X_t, source z_x [B, N, 128], radio f_x [B, N, D] or None, sigma [B], prefix (encode_prompt), grid (h, w) with h w = N,
        slots [B, C] candidate slots of the bank (-1 padded). outer / inner override the numbers of iterations; all_heads: a head after
        every outer iteration (default: in training with deep_supervision). vgrams [B, G]: the hashes of the n-grams of the command for the visual bank
        (or its ``vprep``, made by ``visual_prep``). -> Output."""
        b, n, _ = noisy.shape
        if grid[0] * grid[1] != n:
            raise ValueError(f'grid {grid} does not hold {n} tokens')
        if vprep is None:
            vprep = self.visual_prep(source, grid, vgrams)
        y = self.noisy_in(noisy) + self.source_in(source)
        if self.radio_in is not None:
            if radio is None:
                raise ValueError('the config has radio: pass the features f_x')
            y = y + self.radio_in(radio)
        ple = {block: payload for block, payload in zip(self.ple_slot, self.trunk_ple(y).unbind(-2))} if self.trunk_ple is not None else {}
        y = expand(self.cfg, y)
        temb = self.time_embedding(sigma)
        rounds = outer or (self.cfg.loops.train if self.training else self.cfg.loops.infer)
        if all_heads is None:
            all_heads = self.training and self.cfg.deep_supervision
        collect = self.training if collect is None else collect
        use_checkpoint = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        fast = self._fast if (self._fast is not None and not self.training and not torch.is_grad_enabled()) else None
        kernels = self._kernels if fast is None else None
        if fast is not None:
            y = y.to(fast.dtype)
        velocities, signatures, memory = [], [], {}
        for ro in range(1, rounds + 1):
            temb_ro = temb + self.e_out[min(ro, self.e_out.shape[0]) - 1]
            ctx = _Pass(self, temb_ro, grid, prefix, slots, inner, collect, noisy.device, memory, kernels, ple, vprep, sigma=sigma, ro=ro)
            ctx.prefill()
            parts = []
            for block in self.blocks:
                if fast is not None:
                    y, sig, export = fast.run(block, y, ctx), None, None
                elif use_checkpoint:
                    y, sig, export = checkpoint(block, y, ctx, use_reentrant=False)
                else:
                    y, sig, export = block(y, ctx)
                if export is not None:
                    ctx.kv_shared[block.index] = export
                parts.append(sig)
            if collect and all(s is not None for s in parts):
                signatures.append(torch.cat([s.flatten(1) for s in parts], -1))
            if all_heads or ro == rounds:
                velocities.append((ro, self.head(y, temb_ro)))
        signature = torch.stack(signatures).mean(0) if signatures else None
        return Output(velocities, signature)

    # ------------------------------------------------------------------------------------------------------------------ kernels
    def enable_kernels(self, inference=True):
        """Run with the CUDA kernels of dynamik/cuda_img.py. Passes with gradients (and without, when ``inference`` is False) go through models/img/fused.py:
        the kernels of primitives/cuda/train/ with their backward, the GEMMs and QAT layers as they are. With ``inference`` the passes without gradients in eval
        use models/img/fast.py instead: the weights are copied into dense caches now (NVFP4 QAT layers dequantized), so call it again after loading weights or
        changing them; a training run leaves it off, because its weights change at every step."""
        from . import fused
        from .fast import FastPath
        from .kernels import Kernels
        self._kernels = Kernels(self.noisy_in.weight.device, self.cfg)
        for block in self.blocks:
            fused.check(block, self._kernels)
        self._fast = FastPath(self, self._kernels) if inference else None
        return self

    def disable_kernels(self):
        self._fast = self._kernels = None
        return self

    # ------------------------------------------------------------------------------------------------------------------ training
    def set_checkpointing(self, on):
        """The blocks are recomputed in the backward; so is what a SwiMGLU expert makes of its weight inside a call (experts.recomputed)."""
        self.checkpoint_blocks = bool(on)
        for module in self.modules():
            if hasattr(module, 'recompute'):
                module.recompute = bool(on)

    @torch.no_grad()
    def update_router_bias(self):
        """After optimizer.step(): the aux-loss-free balance of the experts of every (block, iteration) and of the slots of the bank."""
        for block in self.blocks:
            block.update_router_bias()
        if self.bank is not None:
            self.bank.update_bias()
        if self.vbank is not None:
            self.vbank.update_bias()

    def route_stats(self):
        return {f'block{b.index + 1}': b.moe.stats() for b in self.blocks}

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
