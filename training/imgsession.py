"""An editing session of v0id-img: a model with its codec and C-RADIO loaded once, and pictures edited by it one after another. edit_img.py (one picture),
chat.py (a conversation of edits) and serve.py (a server, with a page in the browser) are the three ways to talk to it."""
import io
import os
import threading

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')       # a pass over a picture makes and frees state-sized buffers of every size: segments that grow and shrink
                                                                                   # keep the cache of PyTorch from fragmenting (a 2K picture of a large model fits a card that it filled to 100 MB)
import numpy as np
import torch
from PIL import Image, ImageOps

from . import imgprompt as P
from .imgcodec import make_codec, make_radio
from .imgdata import flatten
from .imgrun import edit, load_checkpoint, model_sources

FIELDS = ('scene', 'edit', 'not', 'note')


def read_image(source):
    """A path, bytes or a file object -> a PIL RGB picture, turned the way its EXIF says (a transparent one is put on white)."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    return flatten(ImageOps.exif_transpose(Image.open(source)))


class EditSession:
    def __init__(self, model, cfg, codec, radio, tokenizer, device, meta=None):
        self.model, self.cfg, self.codec, self.radio, self.tokenizer, self.device, self.meta = model, cfg, codec, radio, tokenizer, device, meta or {}
        self.hasher = P.BankHasher(tokenizer, cfg.bank) if cfg.bank is not None else None
        self.vhasher = P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None
        self.lock = threading.Lock()                         # one picture at a time: the GPU and the caches of the model are one

    @classmethod
    def open(cls, path, device=None, vae=None, trust_remote_code=False, kernels=True, tiling=False, fp4='auto', fp4_act='exact', radio=None):
        """path: a checkpoint of the trainer or a .srs bundle (pack.py). vae, radio: a hub id or a folder; not given, they are the files of a full bundle, else where the
        run that made the model kept them (imgrun.model_sources). fp4: 'auto' keeps the NVFP4 weights of the experts of a bundle as NVFP4 on the card (4 bits per
        weight) and runs them on the NVFP4 GEMMs, 'off' decodes them to dense; fp4_act: 'exact' (W4A16, as the QAT of training computes) or 'int8' (W4A8, faster, with the
        noise of int8 activations)."""
        from model import fast
        fast.FP4, fast.FP4_ACT = fp4, fp4_act
        device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        model, cfg, tokenizer, meta = load_checkpoint(path, device, kernels=kernels)
        vae, radio = model_sources(path, meta, cfg, vae, radio)
        codec, radio = make_codec(cfg, vae, device, tiling=tiling), make_radio(cfg, trust_remote_code, device, radio)
        return cls(model, cfg, codec, radio, tokenizer, device, meta)

    @property
    def step(self):
        """The pixels of a side of a token: the sides of a picture are cut to a multiple of it."""
        return self.codec.pixels_per_token

    def effort_loops(self, effort=None):
        """The name of an effort (default: the one of the config) -> (outer, inner): the iterations of the loops it runs, None where it keeps the configured ones."""
        levels = self.cfg.effort_levels
        effort = effort or self.cfg.effort.default
        if effort not in levels:
            raise ValueError(f'unknown effort {effort!r}; this model has {list(levels)}')
        return levels[effort].outer, levels[effort].inner

    def describe(self):
        budgets = {name: self.cfg.prompt.fields.get(name, 0) for name in FIELDS}
        configured_outer, configured_inner = self.cfg.loops.infer, max(block.loops.infer for block in self.cfg.blocks)
        efforts = {name: {'outer': level.outer or configured_outer, 'inner': level.inner or configured_inner} for name, level in self.cfg.effort_levels.items()}
        return {'name': self.cfg.name, 'steps': self.cfg.flow.steps, 'fields': budgets, 'efforts': efforts, 'effort': self.cfg.effort.default,
                'token_pixels': self.step, 'device': str(self.device), 'stage': self.meta.get('stage'), 'trained_steps': self.meta.get('step'),
                'crop': self.meta.get('crop')}

    def fit(self, image, max_pixels=None):
        """A PIL picture -> float [H, W, 3] in [0, 1] with the sides cut to whole tokens; with ``max_pixels`` a larger picture is first made smaller (the same
        aspect). -> the array and whether it was resized."""
        resized = False
        if max_pixels and image.width * image.height > max_pixels:
            scale = (max_pixels / (image.width * image.height)) ** 0.5
            image = image.resize((max(self.step, round(image.width * scale)), max(self.step, round(image.height * scale))), Image.LANCZOS)
            resized = True
        width, height = image.width // self.step * self.step, image.height // self.step * self.step
        if not width or not height:
            raise ValueError(f'the picture is smaller than a token ({self.step} px)')
        return np.asarray(image.crop((0, 0, width, height))).astype(np.float64) / 255.0, resized

    def edit(self, array, fields, steps=None, seed=0, outer=None, inner=None, progress=None, preview_every=0, effort=None):
        """array from ``fit``; fields: {'scene', 'edit', 'not', 'note'} (missing ones are empty). -> the edited picture, float [H, W, 3]. The calls are one at a
        time (a second waits for the first). ``effort`` names the iterations of the loops (``effort_loops``), ``outer`` and ``inner`` set them directly and win.
        See training/imgrun.py edit for ``progress`` and ``preview_every``."""
        fields = {name: str(fields.get(name) or '') for name in FIELDS}
        if not fields['edit'].strip():
            raise ValueError('the command (edit) is empty')
        effort_outer, effort_inner = self.effort_loops(effort)
        outer, inner = outer or effort_outer, inner or effort_inner
        with self.lock:
            return edit(self.model, self.cfg, self.codec, self.radio, self.tokenizer, self.hasher, array, fields, steps=steps, seed=seed, outer=outer, inner=inner,
                        device=self.device, progress=progress, preview_every=preview_every, vhasher=self.vhasher)


def to_image(array):
    """float [H, W, 3] in [0, 1] -> a PIL picture."""
    return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
