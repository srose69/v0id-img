"""The frozen donors of v0id-img: the FLUX.2 VAE (Enc, Dec) with its patchify and BatchNorm normalisation of the
latents, C-RADIO (the dense features of the source), and a toy VAE for the tests.

Tokens are [B, h w, C p^2] (C latent channels, patch p): patchify and the packing are those of diffusers' Flux2 pipeline
(``_patchify_latents``, ``_pack_latents``), the normalisation is (z - bn_mean) / sqrt(bn_var + eps) of ``vae.bn``.
"""
import contextlib
import math
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_VAE = 'black-forest-labs/FLUX.2-klein-4B'      # the folder ``vae`` of this repository (diffusers format); the VAE is the same in the FLUX.2 family
DEFAULT_RADIO = 'nvidia/C-RADIOv4-SO400M'              # a hub id or a folder with the repository (its code is run: read it first)


# ------------------------------------------------------------------------------------------------------------------ latents <-> tokens
def patchify(latent, patch=2):
    """[B, C, H, W] -> [B, C p^2, H/p, W/p] (channel-major, then the p x p offsets: as in diffusers)."""
    b, c, h, w = latent.shape
    x = latent.reshape(b, c, h // patch, patch, w // patch, patch).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * patch * patch, h // patch, w // patch)


def unpatchify(x, patch=2):
    b, c, h, w = x.shape
    x = x.reshape(b, c // (patch * patch), patch, patch, h, w).permute(0, 1, 4, 2, 5, 3)
    return x.reshape(b, c // (patch * patch), h * patch, w * patch)


def pack(x):
    """[B, C, h, w] -> [B, h w, C]."""
    b, c, h, w = x.shape
    return x.reshape(b, c, h * w).permute(0, 2, 1)


def unpack(tokens, grid):
    b, n, c = tokens.shape
    return tokens.permute(0, 2, 1).reshape(b, c, *grid)


class LatentNorm(nn.Module):
    """z = (patchified latent - mean) / sqrt(var + eps) per token channel, and its inverse."""
    def __init__(self, channels, mean=None, var=None, eps=1e-4):
        super().__init__()
        self.eps = eps
        self.register_buffer('mean', torch.zeros(channels) if mean is None else torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('var', torch.ones(channels) if var is None else torch.as_tensor(var, dtype=torch.float32).clone())

    def normalize(self, tokens):
        return (tokens - self.mean.to(tokens)) / torch.sqrt(self.var.to(tokens) + self.eps)

    def denormalize(self, tokens):
        return tokens * torch.sqrt(self.var.to(tokens) + self.eps) + self.mean.to(tokens)


class Codec(nn.Module):
    """Interface: ``encode(image [B, 3, H, W] in [-1, 1]) -> (tokens [B, N, C p^2] normalised, grid)`` and ``decode(tokens, grid) -> image
    in [-1, 1]``. The weights are frozen; Dec stays in the graph of the colour losses (gradients pass through it to the tokens)."""
    patch = 2
    stride = 8
    checkpoints_itself = False                    # ``decode`` keeps only the input of each of its blocks for the backward pass (see ``enable_checkpointing``)

    def enable_checkpointing(self):
        """Make ``decode`` checkpoint by itself where the codec can do it in pieces (the codec of the FLUX.2 VAE does); the default is to leave it to the caller."""

    @property
    def pixels_per_token(self):
        return self.stride * self.patch

    def grid_of(self, height, width):
        step = self.pixels_per_token
        if height % step or width % step:
            raise ValueError(f'the image size must be a multiple of {step}, got {width}x{height}')
        return height // step, width // step


class Flux2Codec(Codec):
    """AutoencoderKLFlux2 of diffusers: 32 latent channels, stride 8, patch 2, BatchNorm statistics of the latents,
    ``force_upcast``: the VAE runs in float32. Loaded with ``from_pretrained`` (a hub id or a folder with ``config.json`` and the weights)."""
    def __init__(self, source=DEFAULT_VAE, subfolder='vae', device='cpu', dtype=torch.float32, tiling=False, park=False):
        """tiling: the VAE of diffusers works in overlapping tiles (large pictures on a small GPU); it changes the latents a little at the seams.
        park: the encoder (and its quantisation convolution) stays in pinned RAM and goes to the card for the time of an ``encode``; the decoder, which the colour loss runs at every step, stays."""
        super().__init__()
        from diffusers import AutoencoderKLFlux2
        self.vae = AutoencoderKLFlux2.from_pretrained(source, subfolder=subfolder, torch_dtype=dtype).to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.parked = None
        if park and self.device.type == 'cuda':
            from .imgswap import Parked
            self.parked = Parked(nn.ModuleList([m for m in (self.vae.encoder, getattr(self.vae, 'quant_conv', None)) if m is not None]))
        if tiling:
            self.vae.enable_tiling()
        self.patch, self.stride = self.vae.config.patch_size[0], 2 ** (len(self.vae.config.block_out_channels) - 1)
        channels = self.vae.config.latent_channels * self.patch ** 2
        self.norm = LatentNorm(channels, self.vae.bn.running_mean.float(), self.vae.bn.running_var.float(), self.vae.config.batch_norm_eps).to(device)

    @torch.no_grad()
    def encode(self, image):
        with (self.parked.on(self.device) if self.parked is not None else contextlib.nullcontext()):
            latent = self.vae.encode(image.to(self.vae.dtype)).latent_dist.mode()
        x = patchify(latent.float(), self.patch)
        grid = tuple(x.shape[-2:])
        return self.norm.normalize(pack(x)), grid

    def enable_checkpointing(self):
        """The decoder keeps the input of its mid block and of each of its up blocks and runs one of them again at a time in the backward pass: a decoded window costs the
        activations of one block, not of the whole decoder (what a checkpoint of the whole ``decode`` would hold again while it runs backward)."""
        self.vae.enable_gradient_checkpointing()
        self.checkpoints_itself = True

    def decode(self, tokens, grid):
        x = unpack(self.norm.denormalize(tokens.float()), grid)
        return self.vae.decode(unpatchify(x, self.patch).to(self.vae.dtype)).sample.float()


class ToyCodec(Codec):
    """A fixed random strided convolution and its transpose, for the tests: the same interface and the same token layout as Flux2Codec."""
    def __init__(self, latent_channels=4, patch=2, stride=8, seed=0):
        super().__init__()
        self.patch, self.stride, self.latent_channels = patch, stride, latent_channels
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer('enc', torch.randn(latent_channels, 3, stride, stride, generator=gen) / math.sqrt(3 * stride * stride))
        self.register_buffer('dec', torch.randn(latent_channels, 3, stride, stride, generator=gen) / math.sqrt(latent_channels))
        self.norm = LatentNorm(latent_channels * patch * patch)

    @torch.no_grad()
    def encode(self, image):
        latent = F.conv2d(image.float(), self.enc, stride=self.stride)
        x = patchify(latent, self.patch)
        return self.norm.normalize(pack(x)), tuple(x.shape[-2:])

    def decode(self, tokens, grid):
        latent = unpatchify(unpack(self.norm.denormalize(tokens.float()), grid), self.patch)
        return torch.tanh(F.conv_transpose2d(latent, self.dec, stride=self.stride))


def is_hub_id(source):
    """A hub id is ``owner/name``; anything else is a path."""
    return re.fullmatch(r'[\w.-]+/[\w.-]+', str(source)) is not None


def check_source(source, item):
    """A path has to exist: say how to get it instead of leaving it to the library to fail."""
    if source is not None and not is_hub_id(source) and not Path(source).exists():
        raise FileNotFoundError(f'{source} does not exist: python fetch.py {item} downloads it into data/models/')
    return source


def make_codec(cfg, source=None, device='cpu', tiling=False, park=False):
    """The codec named by ``cfg.vae.name``: ``flux2`` (source: hub id or folder) or ``toy``. ``park``: the encoder waits in the RAM and is on the card only while it encodes."""
    if cfg.vae.name == 'toy':
        return ToyCodec(cfg.vae.latent_channels, cfg.vae.patch, cfg.vae.stride).to(device)
    if cfg.vae.name == 'flux2':
        source = check_source(source, 'vae') or DEFAULT_VAE
        folder = Path(source)
        return Flux2Codec(source, subfolder=None if (folder / 'config.json').exists() else 'vae', device=device, tiling=tiling, park=park)
    raise ValueError(f'unknown vae {cfg.vae.name!r}: flux2 or toy')


# ------------------------------------------------------------------------------------------------------------------ C-RADIO
def fast_half(device):
    """Whether the card computes in half faster than in float: the cards with tensor cores (compute capability 7 and up) and the two Pascal ones that run half at twice the rate of float
    (6.0, 6.2). The others (a GTX 1080 is 6.1) run half far slower, and a model that is only stored in half is better computed in float."""
    device = torch.device(device)
    if device.type != 'cuda':
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major >= 7 or (major, minor) in ((6, 0), (6, 2))


class ToyRadio(nn.Module):
    """For the tests: the mean colour of every 16 x 16 patch through a fixed random linear map: [B, N, D] on the grid of the tokens."""
    def __init__(self, dim, seed=1):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer('proj', torch.randn(3 * 16, dim, generator=gen) / 4)

    @torch.no_grad()
    def forward(self, image01):
        b, c, h, w = image01.shape
        patches = F.avg_pool2d(image01, 4).reshape(b, c, h // 16, 4, w // 16, 4).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 16) * (w // 16), c * 16)
        return patches @ self.proj


def make_radio(cfg, trust_remote_code=False, device='cpu', source=None, park=False):
    """The feature extractor named by ``cfg.radio`` (None when the config has no radio path); ``source``: a hub id or a folder of C-RADIO (ignored by the toy one).
    ``park``: the weights wait in the RAM and are on the card only while it runs."""
    if cfg.radio is None:
        return None
    if cfg.radio.name == 'toy':
        return ToyRadio(cfg.radio.dim).to(device)
    return RadioFeatures(source=check_source(source, 'radio') or DEFAULT_RADIO, device=device, trust_remote_code=trust_remote_code, park=park)


class RadioFeatures(nn.Module):
    """C-RADIOv4-SO400M: the input is RGB in [0, 1] with the sides a multiple of 16 (no normalisation, no resize); the output
    ``spatial_features`` [B, T, D] on the same grid as the tokens of the VAE (patch 16). ``summary`` is not used.
    The model code comes from the hub repository (trust_remote_code): the caller decides that, see ``trust_remote_code``."""
    def __init__(self, source=DEFAULT_RADIO, device='cpu', dtype=None, trust_remote_code=False, park=False):
        """dtype: what it computes in; None: half on a card that has fast half arithmetic (``fast_half``), else float (on a card without it, such as a Pascal one, half is two and a half times slower).
        A parked model waits in the RAM as half and is given to the card as ``dtype``."""
        super().__init__()
        if not trust_remote_code:
            raise ValueError('C-RADIO runs the code of its repository: pass trust_remote_code=True after reading it')
        from transformers import AutoModel
        self.device = torch.device(device)
        dtype = dtype or (torch.float16 if fast_half(self.device) else torch.float32)
        parked = park and self.device.type == 'cuda'
        self.model = AutoModel.from_pretrained(source, trust_remote_code=True).to(device='cpu' if parked else device, dtype=dtype).eval().requires_grad_(False)
        conditioner = getattr(getattr(self.model, 'radio_model', None), 'input_conditioner', None)
        if conditioner is not None and getattr(conditioner, 'dtype', None) is not None:
            conditioner.dtype = dtype                       # the conditioner casts its output to the dtype of the checkpoint (float32), not to that of the weights
        self.dtype = dtype
        self.parked = None
        if parked:
            from .imgswap import Parked
            self.parked = Parked(self.model, store=torch.float16 if dtype == torch.float32 else None, run=dtype)

    @torch.no_grad()
    def forward(self, image01):
        with (self.parked.on(self.device) if self.parked is not None else contextlib.nullcontext()):
            summary, spatial = self.model(image01.to(self.dtype))
        return spatial
