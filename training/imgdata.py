"""What a dataset (``imgdataset.py``) and its stream (``imgsft.py``) take from the pictures: the photos of a folder, the hash of a file and the split it falls in, the crop that covers
the picture of the training grid, the programs of one source, and the collation of the samples of a batch. ``train.empty_rate.not`` and ``.note`` are the shares of programs *without*
a negation or a strength: they belong to the data (a dropped negation would leave the target unexplained), so ``programs_for`` applies them.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import imgprompt as P
from . import imgteacher as T

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.avif', '.bmp', '.tif', '.tiff')


def list_images(folder):
    return sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def split_of_hash(sha, validation_fraction):
    """The split of a source photo is a function of its hash: a photo is in training or in validation, never both."""
    return 'val' if int(sha[:8], 16) % 10000 < validation_fraction * 10000 else 'train'


def flatten(image):
    """PIL image -> RGB. A picture with transparency (an alpha channel, or a palette with transparent entries) is put on white, as a viewer shows it: ``convert('RGB')`` alone
    drops the alpha and shows what the transparent pixels happen to hold, mostly black."""
    from PIL import Image
    if image.mode in ('RGBA', 'LA', 'PA') or (image.mode == 'P' and 'transparency' in image.info):
        rgba = image.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA', rgba.size, (255, 255, 255, 255)), rgba).convert('RGB')
    return image.convert('RGB')


def cover_box(image_size, width, height, offset=(0.5, 0.5)):
    """(w, h) of a picture -> the size it is scaled to, to cover a crop of ``width`` x ``height``, and the corner (left, top) of the crop in it. ``offset`` in [0, 1]^2 says where in
    what overflows the crop sits: (0.5, 0.5) the centre, (0, 0) the top left corner."""
    w, h = image_size
    scale = max(width / w, height / h)
    size = (max(width, round(w * scale)), max(height, round(h * scale)))
    return size, (int(offset[0] * (size[0] - width)), int(offset[1] * (size[1] - height)))


def cover_crop(image, width, height, offset=(0.5, 0.5)):
    """PIL image -> float [height, width, 3]: scaled so that it covers the crop, then cut at ``offset`` (the centre by default; see ``cover_box``). A transparent picture is put on
    white first."""
    from PIL import Image
    size, (left, top) = cover_box(image.size, width, height, offset)
    image = flatten(image).resize(size, Image.LANCZOS)
    return np.asarray(image.crop((left, top, left + width, top + height))).astype(np.float64) / 255.0


def programs_for(rng, stage, count, empty_rate):
    """The programs of one source: ``base``: the identity; ``sft``: the identity, then ``count - 1`` random ones (and a twin of one of them
    with a protected component, so that one source meets the same command with different negations)."""
    if stage == 'base':
        return [T.Program()]
    programs = [T.Program()]
    exclude_rate, strength_rate = 1 - empty_rate['not'], 1 - empty_rate['note']
    while len(programs) < count:
        program = T.random_program(rng, exclude_rate=exclude_rate, strength_rate=strength_rate)
        if not program.identity:
            programs.append(program)
    twin = next((p for p in programs if not p.exclude and {op.component for name in p.presets for op in T._steps(p, name)} | {op.component for op in p.ops} >= {'brightness', 'color'}), None)
    if twin is not None and len(programs) < count + 1:
        programs.append(T.Program(twin.presets, twin.ops, twin.blend, twin.strength, [str(rng.choice(['brightness', 'color']))], twin.seed))
    return programs


def collate(items):
    batch = {key: torch.stack([item[key] for item in items]) for key in items[0] if key != 'slots'}
    size = max(len(item['slots']) for item in items)
    batch['slots'] = torch.from_numpy(P.pad_slots([item['slots'].numpy() for item in items], size)) if size else torch.zeros(len(items), 0, dtype=torch.long)
    batch['y_img'] = batch['y_img'].float() / 255.0
    return batch
