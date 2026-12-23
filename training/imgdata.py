"""The data of v0id-img: ``prepare`` turns a folder of photos into a cache (the latents of the source and of the target, the dense features of
the source, the statistics, the target picture, the texts of the fields), ``CacheDataset`` reads it and builds ids, the candidate slots of
the bank and the hashes of the n-grams of the command (for the visual bank) when a sample is taken.

The cache of a sample holds what does not depend on the weights; the prompt is rebuilt per sample from the stored texts, because the
dropout of the caption (``train.empty_rate.scene``) changes it. ``train.empty_rate.not`` and ``.note`` are the shares of programs *without*
a negation or a strength: they belong to the data (a dropped negation would leave the target unexplained), so ``prepare`` applies them.
"""
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch

from . import imgprompt as P
from . import imgteacher as T
from .imgloss import soft_stats

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.avif', '.bmp', '.tif', '.tiff')


def list_images(folder):
    return sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES)


def split_of(path, validation_fraction):
    """The split is decided by the source photo before any program or crop: the same photo is never in both."""
    return 'val' if zlib.crc32(Path(path).stem.encode()) % 10000 < validation_fraction * 10000 else 'train'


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


@torch.no_grad()
def prepare(out, sources, cfg, codec, radio=None, stage='sft', crop=(512, 288), per_source=4, seed=0, validation_fraction=0.02, empty_rate=None,
            langs=('en', 'ru'), captions=None, device='cpu', limit=None):
    """Writes ``out/{train,val}/NNNNNN.npz`` and ``out/meta.json``. sources: image paths. -> the number of samples written.
    The held-out combinations (``imgteacher.is_held_out``) are written to the validation split only, with ``held_out`` set."""
    from PIL import Image
    out = Path(out)
    empty_rate = {'scene': 0.5, 'not': 0.5, 'note': 0.5, **(empty_rate or {})}
    rng = np.random.default_rng(seed)
    counts, radio_dim, grid = {'train': 0, 'val': 0}, None, None
    for path in sources[:limit]:
        split = split_of(path, validation_fraction)
        x = cover_crop(Image.open(path), *crop)
        x_t = torch.from_numpy(x).permute(2, 0, 1)[None].float().to(device)
        z_x, grid = codec.encode(x_t * 2 - 1)
        f_x = None
        if radio is not None:
            f_x = radio(x_t)
            radio_dim = f_x.shape[-1]
        stats = P.image_stats(x)
        for program in programs_for(rng, stage, per_source, empty_rate):
            held = T.is_held_out(program)
            if held and split == 'train':
                continue                                       # a combination of the composition test is not trained on
            y = np.rint(T.execute(program, x) * 255).astype(np.uint8)
            y_t = torch.from_numpy(y).permute(2, 0, 1)[None].float().to(device) / 255.0
            z_y, _ = codec.encode(y_t * 2 - 1)
            lang = str(rng.choice(langs))
            fields = T.render(program, lang, int(rng.integers(0, 2)))
            fields['scene'] = (captions or {}).get(Path(path).name, '')
            arrays = {'z_x': z_x[0].half().cpu().numpy(), 'z_y': z_y[0].half().cpu().numpy(), 'stat_ids': P.stat_block_ids(stats),
                      'stat_vec': P.stat_vector(stats).astype(np.float16), 'y_stats': soft_stats(y_t)[0].half().cpu().numpy(), 'y_img': y,
                      'x_img': np.rint(x * 255).astype(np.uint8), 'held_out': np.array(held), 'kind': T.kind_of(program)}
            if f_x is not None:
                arrays['f_x'] = f_x[0].half().cpu().numpy()
            directory = out / split
            directory.mkdir(parents=True, exist_ok=True)
            np.savez(directory / f'{counts[split]:06d}.npz', fields=json.dumps(fields, ensure_ascii=False), program=json.dumps(program.to_dict()),
                     source=str(path), **arrays)
            counts[split] += 1
    meta = {'config': cfg.name, 'crop': list(crop), 'grid': list(grid) if grid else None, 'radio_dim': radio_dim, 'stage': stage, 'counts': counts,
            'teacher': T.VERSION, 'tokens': int(np.prod(grid)) if grid else None}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return sum(counts.values())


class CacheDataset(torch.utils.data.Dataset):
    """A split of a cache. ``train=True`` drops the caption with the probability ``empty_rate['scene']``."""
    KEYS = ('fields', 'stat_ids', 'z_x', 'z_y', 'stat_vec', 'y_stats', 'y_img', 'f_x')

    def __init__(self, directory, split, cfg, tokenizer, hasher=None, empty_rate=None, train=False, seed=0, vhasher=None, in_ram=False):
        self.dir, self.cfg, self.tokenizer, self.hasher, self.train, self.seed = Path(directory) / split, cfg, tokenizer, hasher, train, seed
        self.vhasher = vhasher
        self.files = sorted(self.dir.glob('*.npz'))
        self.empty = (empty_rate or {}).get('scene', 0.0)
        self.meta = json.loads((Path(directory) / 'meta.json').read_text())
        self.memory = [self.read(i) for i in range(len(self.files))] if in_ram else None        # the whole split as it is stored (fp16), read once

    def __len__(self):
        return len(self.files)

    def read(self, index):
        with np.load(self.files[index]) as data:
            return {key: data[key] for key in self.KEYS if key in data}

    def __getitem__(self, index):
        data = self.memory[index] if self.memory is not None else self.read(index)
        fields = json.loads(str(data['fields']))
        stat_ids = data['stat_ids']
        item = {'z_x': torch.from_numpy(data['z_x'].astype(np.float32)), 'z_y': torch.from_numpy(data['z_y'].astype(np.float32)),
                'stat_vec': torch.from_numpy(data['stat_vec'].astype(np.float32)), 'y_stats': torch.from_numpy(data['y_stats'].astype(np.float32)),
                'y_img': torch.from_numpy(data['y_img']).permute(2, 0, 1)}
        if 'f_x' in data:
            item['f_x'] = torch.from_numpy(data['f_x'].astype(np.float32))
        if self.train and random.random() < self.empty:                     # the workers of a DataLoader seed ``random`` differently
            fields['scene'] = ''
        ids = P.build_ids(self.tokenizer, self.cfg.prompt, fields, stat_ids if self.cfg.prompt.stats.tokens else None)
        item['ids'] = torch.from_numpy(ids)
        item['slots'] = torch.from_numpy(P.bank_slots(ids, self.hasher, self.cfg.prompt)) if self.hasher is not None else torch.zeros(0, dtype=torch.long)
        item['vgrams'] = torch.from_numpy(P.command_grams(ids, self.vhasher, self.cfg.prompt)) if self.vhasher is not None else torch.zeros(0, dtype=torch.long)
        return item


def collate(items):
    batch = {key: torch.stack([item[key] for item in items]) for key in items[0] if key != 'slots'}
    size = max(len(item['slots']) for item in items)
    batch['slots'] = torch.from_numpy(P.pad_slots([item['slots'].numpy() for item in items], size)) if size else torch.zeros(len(items), 0, dtype=torch.long)
    batch['y_img'] = batch['y_img'].float() / 255.0
    return batch
