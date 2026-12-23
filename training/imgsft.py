"""The data of the sft stage without a pair on disk.

The dataset is a manifest (JSON lines): for every record the sha256 of the source photo, the program of the teacher (the preset with its operations, the strength, the
protected components, the seed of the grain) and its prompts, several phrasings of the same command. Nothing else is stored. The pictures are made when they are needed:
a pool of ``pool`` records is held in memory (the source cut to the crop, the teacher's result, the latents of both, the features of C-RADIO, the statistics) and slides over
the records, ``rotate`` of them a step, so a whole dataset passes through a small amount of memory while it is trained on.

Everything is a function of the manifest and of ``seed``: the order of the records (the sources shuffled by epoch, the records of a source together), the window of the pool
at a step, which records a batch takes from it, which phrasing of the command each takes and whether its caption is dropped. The same manifest, photos and seed give the same
batches at every step (the picture of a record is made by the exact teacher, ``engine: lab``, or by ImageMagick, ``engine: imagemagick``, for the programs it has).

The crop is not the centre of the photo: the photo is scaled to cover the crop and the crop sits at a point of what overflows it that is drawn from ``(seed, position)``, so a
record that comes again in the next epoch shows another part of a photo that is not 16:9 (``train.random_crop``). The validation set is always cut at the centre.

Two more variations come from the same draws. ``train.source_jitter``: with that probability the source gets a mild random change of tone and colour (exposure, contrast,
saturation, warmth, tint) before the program of the record is applied, so the teacher's target is exact for the changed source and the model meets every command on photos of
many tonalities. ``train.prompt_noise``: with that probability the command is typed differently (case, a full stop or an exclamation mark, a polite or filler opening). Neither
touches the validation records.
"""
import contextlib
import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

from . import imgdata as ID
from . import imgprompt as P
from . import imgteacher as T
from .imgloss import soft_stats

FORMAT = 'v0id-img-sft-v1'
ENGINES = ('lab', 'imagemagick')


# ------------------------------------------------------------------------------------------------------------------ the manifest
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


VAL_FOLDER = 'val'


def split_of_hash(sha, validation_fraction):
    """The split of a source photo is a function of its hash: a photo is in training or in validation, never both."""
    return 'val' if int(sha[:8], 16) % 10000 < validation_fraction * 10000 else 'train'


def split_photos(photos, validation_fraction):
    """Moves the pictures that the hash selects for validation (``split_of_hash``) into ``photos/val/``; the pictures already there stay. -> (moved, now in val/).
    The folder then says what is validation: a manifest takes the split of a photo from where its file is."""
    photos = Path(photos)
    val, moved = photos / VAL_FOLDER, 0
    for path in ID.list_images(photos):
        if path.relative_to(photos).parts[0] == VAL_FOLDER:
            continue
        if split_of_hash(sha256_file(path), validation_fraction) == 'val':
            target = val / path.name
            if target.exists():
                raise FileExistsError(f'{target} exists: two photos of one name')
            val.mkdir(exist_ok=True)
            shutil.move(str(path), str(target))
            moved += 1
    return moved, len(ID.list_images(val)) if val.is_dir() else 0


def index_path(manifest):
    return Path(manifest).with_suffix('.sources.json')


def make_manifest(photos, out, stage='sft', per_source=4, seed=0, empty_rate=None, captions=None, engine='lab', min_side=0, validation_fraction=0.02, log=print):
    """Writes ``out`` (the manifest) and ``out`` with the suffix ``.sources.json`` (the folder of the photos and the path of every hash in it). -> the number of records.
    The programs of a source depend on its hash and on ``seed`` only, not on the order of the folder. ``min_side``: a photo whose shorter side is smaller is left out (the crop
    covers it by scaling up, so a small photo comes out soft). The split of a record is written into it: the photos in the folder ``val/`` are validation; a folder without one is
    split by the hash of the photo, ``validation_fraction`` of them (``split_photos`` moves the same photos into ``val/``)."""
    from PIL import Image
    if engine not in ENGINES:
        raise ValueError(f'engine {engine!r}: {ENGINES}')
    out, photos = Path(out), Path(photos)
    empty_rate = {'scene': 0.5, 'not': 0.5, 'note': 0.5, **(empty_rate or {})}
    files, small = {}, 0
    for path in ID.list_images(photos):
        if min_side:
            with Image.open(path) as image:
                if min(image.size) < min_side:
                    small += 1
                    continue
        files.setdefault(sha256_file(path), str(path.relative_to(photos)))              # the same picture twice is one source
    if not files:
        raise SystemExit(f'no pictures in {photos}')
    by_folder = (photos / VAL_FOLDER).is_dir()
    split = {sha: ('val' if Path(name).parts[0] == VAL_FOLDER else 'train') if by_folder else split_of_hash(sha, validation_fraction) for sha, name in files.items()}
    records, dropped = [], 0
    for sha in sorted(files):
        rng = np.random.default_rng([seed, int(sha[:12], 16)])
        for program in ID.programs_for(rng, stage, per_source, empty_rate):
            if engine == 'imagemagick' and not T.uses_command(program):
                try:
                    T.imagemagick_command(program, 'x', 'y')
                except ValueError:
                    dropped += 1                                                          # ImageMagick has no command for this program: the exact teacher has
                    continue
            prompts = T.variants(program)
            scene = (captions or {}).get(Path(files[sha]).name, '')
            for prompt in prompts:
                prompt['scene'] = scene
            records.append({'source': sha, 'split': split[sha], 'program': program.to_dict(), 'prompts': prompts})
    out.parent.mkdir(parents=True, exist_ok=True)
    header = {'format': FORMAT, 'stage': stage, 'teacher': T.VERSION, 'engine': engine, 'seed': seed, 'sources': len(files), 'records': len(records),
              'validation': 'the folder val/' if by_folder else f'the hash, {validation_fraction}'}
    if T.command_spec():
        header['commands'] = T.command_spec()                                       # the presets that are commands: the manifest runs without the file they came from
    with out.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(header) + '\n')
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    index_path(out).write_text(json.dumps({'root': str(photos.resolve()), 'files': files}, indent=0, ensure_ascii=False))
    log(f'{out}: {len(records)} records of {len(files)} photos, {sum(1 for s in split.values() if s == "val")} of them for validation ({header["validation"]})' +
        (f' ({small} photos left out: the shorter side is under {min_side} px)' if small else '') +
        (f' ({dropped} programs left out: ImageMagick has no command for them)' if dropped else ''))
    return len(records)


def read_manifest(path):
    """-> the header and the list of records."""
    with open(path, encoding='utf-8') as stream:
        header = json.loads(stream.readline())
        if header.get('format') != FORMAT:
            raise ValueError(f"{path}: not an sft manifest (format {header.get('format')!r}); make it with train.py --make-manifest")
        return header, [json.loads(line) for line in stream if line.strip()]


def run_imagemagick(program, x):
    """The result of the program on the picture ``x`` (float [H, W, 3] in [0, 1]) by ``convert``, as float."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as scratch:
        source, target = Path(scratch) / 'x.png', Path(scratch) / 'y.png'
        Image.fromarray(np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)).save(source)
        if program.identity:
            return x
        subprocess.run(T.imagemagick_command(program, source, target), check=True, capture_output=True)
        return np.asarray(Image.open(target).convert('RGB')).astype(np.float64) / 255.0


# ------------------------------------------------------------------------------------------------------------------ one sample
class Builder:
    """Makes the pictures and the tensors of a record: what ``imgdata.prepare`` writes to a cache and ``CacheDataset`` builds from it, in memory and on demand."""
    def __init__(self, cfg, tokenizer, hasher, vhasher, codec, radio, crop, device, engine='lab', empty_scene=0.0, prompt_noise=0.0, turn=None):
        """turn: what the card is shared with (training.imgswap.Turn): the parts of a record that run on the card (the encoders) take it, one holder at a time; None: they do not wait."""
        self.turn = turn if turn is not None else contextlib.nullcontext
        self.cfg, self.tokenizer, self.hasher, self.vhasher = cfg, tokenizer, hasher, vhasher
        self.codec, self.radio, self.crop, self.device, self.engine, self.empty_scene = codec, radio, tuple(crop), torch.device(device), engine, empty_scene
        self.prompt_noise = prompt_noise
        self._recent, self._lock = {}, threading.Lock()                                  # the last crops encoded: the records of a photo that is cut the same way share one

    @torch.no_grad()
    def source(self, path, sha, offset=(0.5, 0.5), jitter=None):
        """The source cut to the crop at ``offset`` (the centre by default; ``imgdata.cover_box``): its latents, features, statistics. ``jitter``: a program of the teacher (``random_jitter``)
        applied to the cut picture, so that everything below, the teacher's result included, is made from the changed source. The file is read and its hash checked once per crop; the
        last few crops are kept, so the records of a photo that has nothing to cut off (or that sit at the same corner, unchanged) share one encoding."""
        from PIL import Image
        with Image.open(path) as image:
            corner = ID.cover_box(image.size, *self.crop, offset)[1]
        key = (sha, corner, None if jitter is None else tuple((op.name, op.value) for op in jitter.ops))
        with self._lock:
            hit = self._recent.get(key)
        if hit is not None:
            return hit
        if sha256_file(path) != sha:
            raise ValueError(f'{path} is not the photo of the manifest (its hash changed)')
        x = ID.cover_crop(Image.open(path), *self.crop, offset)
        if jitter is not None:
            x = np.rint(np.clip(T.execute(jitter, x), 0, 1) * 255) / 255.0                          # back on the 8-bit grid, as any picture the model is given
        with self.turn():
            x_t = torch.from_numpy(x).permute(2, 0, 1)[None].float().to(self.device)
            z_x, grid = self.codec.encode(x_t * 2 - 1)
            out = {'x': x, 'grid': grid, 'corner': corner, 'z_x': z_x[0].half().cpu().numpy(), 'stats': P.image_stats(x)}
            if self.radio is not None:
                out['f_x'] = self.radio(x_t)[0].half().cpu().numpy()
        out['stat_ids'], out['stat_vec'] = P.stat_block_ids(out['stats']), P.stat_vector(out['stats']).astype(np.float16)
        with self._lock:
            self._recent[key] = out
            while len(self._recent) > 3:
                self._recent.pop(next(iter(self._recent)))
        return out

    @torch.no_grad()
    def entry(self, record, source):
        """The pool entry of a record: the arrays of the sample (half precision, on the CPU) and the record."""
        program = T.Program.from_dict(record['program'])
        result = run_imagemagick(program, source['x']) if self.engine == 'imagemagick' and not T.uses_command(program) else T.execute(program, source['x'])
        y = np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)
        with self.turn():
            y_t = torch.from_numpy(y).permute(2, 0, 1)[None].float().to(self.device) / 255.0
            z_y, _ = self.codec.encode(y_t * 2 - 1)
            arrays = {'z_x': source['z_x'], 'z_y': z_y[0].half().cpu().numpy(), 'stat_ids': source['stat_ids'], 'stat_vec': source['stat_vec'],
                      'y_stats': soft_stats(y_t)[0].half().cpu().numpy(), 'y_img': y}
        if 'f_x' in source:
            arrays['f_x'] = source['f_x']
        return {'arrays': arrays, 'record': record}

    def item(self, entry, rng=None, variant=0):
        """The sample as ``CacheDataset`` gives it: the phrasing ``variant`` of the command (an int, taken modulo the number of phrasings) and, with ``rng``, the caption dropped
        with the probability ``empty_scene``."""
        data, record = entry['arrays'], entry['record']
        fields = dict(record['prompts'][variant % len(record['prompts'])])
        if rng is not None and rng.random() < self.empty_scene:
            fields['scene'] = ''
        if rng is not None and self.prompt_noise and fields['edit'] and rng.random() < self.prompt_noise:
            fields['edit'] = T.say_differently(fields['edit'], rng)
        item = {'z_x': torch.from_numpy(data['z_x'].astype(np.float32)), 'z_y': torch.from_numpy(data['z_y'].astype(np.float32)),
                'stat_vec': torch.from_numpy(data['stat_vec'].astype(np.float32)), 'y_stats': torch.from_numpy(data['y_stats'].astype(np.float32)),
                'y_img': torch.from_numpy(data['y_img']).permute(2, 0, 1)}
        if 'f_x' in data:
            item['f_x'] = torch.from_numpy(data['f_x'].astype(np.float32))
        ids = P.build_ids(self.tokenizer, self.cfg.prompt, fields, data['stat_ids'] if self.cfg.prompt.stats.tokens else None)
        item['ids'] = torch.from_numpy(ids)
        item['slots'] = torch.from_numpy(P.bank_slots(ids, self.hasher, self.cfg.prompt)) if self.hasher is not None else torch.zeros(0, dtype=torch.long)
        item['vgrams'] = torch.from_numpy(P.command_grams(ids, self.vhasher, self.cfg.prompt)) if self.vhasher is not None else torch.zeros(0, dtype=torch.long)
        return item


class ItemList(torch.utils.data.Dataset):
    """Samples held in memory: the validation set (fixed pictures, the first phrasing, no dropout)."""
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


# ------------------------------------------------------------------------------------------------------------------ the stream
class SftStream:
    """The training batches of a manifest, made from a sliding pool in memory (see the module). ``train`` records are those of the training sources (the combinations held out
    for the composition test are left out); ``validation(n)`` the fixed set of the validation sources."""
    def __init__(self, manifest, builder, validation_fraction=0.02, pool=100, rotate=4, batch_size=2, seed=0, photos=None, lookahead=16, log=print, random_crop=True, source_jitter=0.0):
        self.random_crop, self.source_jitter = random_crop, source_jitter
        self.header, records = read_manifest(manifest)
        if self.header.get('commands'):
            T.register_commands(self.header['commands'])                                   # what the manifest recorded is what is run, whatever file the presets were in
        info = json.loads(index_path(manifest).read_text())
        self.root = Path(photos) if photos else Path(info['root'])
        self.files = info['files']
        self.builder, self.pool, self.rotate, self.batch_size, self.seed, self.lookahead, self.log = builder, pool, rotate, batch_size, seed, lookahead, log
        if self.header['engine'] != builder.engine:
            raise ValueError(f"the manifest was made for engine {self.header['engine']!r}, the run uses {builder.engine!r}")
        split = lambda r: r.get('split') or split_of_hash(r['source'], validation_fraction)            # a manifest of an older make has no split: the hash decides
        self.train = [r for r in records if split(r) == 'train' and not T.is_held_out(T.Program.from_dict(r['program']))]
        self.val = [r for r in records if split(r) == 'val']
        if not self.train:
            raise SystemExit(f'{manifest}: no training records (validation_fraction {validation_fraction})')
        if pool < batch_size:
            raise ValueError(f'the pool ({pool}) is smaller than a batch ({batch_size})')
        by_source = {}
        for index, record in enumerate(self.train):
            by_source.setdefault(record['source'], []).append(index)
        self.sources = sorted(by_source)
        self.by_source = by_source
        self.stage = self.header['stage']
        self._lock = threading.Condition()
        self._entries, self._want, self._floor, self._error, self._stop = {}, 0, 0, None, False
        self._epoch_orders = {}
        self._thread = None

    def __len__(self):
        return len(self.train)

    # ---- the order of the records: a function of the seed
    def epoch_order(self, epoch):
        if epoch not in self._epoch_orders:
            rng = np.random.default_rng([self.seed, 1, epoch])
            order = [index for sha in (self.sources[i] for i in rng.permutation(len(self.sources))) for index in self.by_source[sha]]
            self._epoch_orders = {epoch: order}                                     # one epoch at a time
        return self._epoch_orders[epoch]

    def record_at(self, position):
        """The record at a position of the infinite order: the epochs follow each other, each the sources in a new order, the records of a source together."""
        epoch, offset = divmod(position, len(self.train))
        return self.train[self.epoch_order(epoch)[offset]]

    def window(self, step):
        """The positions of the pool at a step (0-based): ``pool`` records, ``rotate`` of them replaced every step."""
        start = step * self.rotate
        return range(start, start + self.pool)

    def draw(self, step):
        """-> the positions the batch of a step takes from the pool and the phrasing of each: a function of (seed, step)."""
        rng = np.random.default_rng([self.seed, 2, step])
        window = self.window(step)
        picked = rng.choice(len(window), size=self.batch_size, replace=False)
        return [(window[i], int(rng.integers(0, 1 << 30))) for i in picked]

    # ---- making the entries (a thread ahead of the step)
    def path_of(self, sha):
        return self.root / self.files[sha]

    def offset_at(self, position):
        """Where the crop of the record at a position sits in what the photo overflows it by: the centre, or with ``random_crop`` a point drawn by ``rng(seed, 3, position)``. The
        position is in the infinite order, so a record that comes again in the next epoch is cut elsewhere, and the same position is always cut the same way."""
        if not self.random_crop:
            return (0.5, 0.5)
        u, v = np.random.default_rng([self.seed, 3, position]).random(2)
        return (float(u), float(v))

    def jitter_at(self, position):
        """The change of tone and colour of the source of the record at a position (``teacher.random_jitter``), with the probability ``source_jitter``, else None: a function of
        ``(seed, position)``. The validation records are never changed."""
        rng = np.random.default_rng([self.seed, 4, position])
        return T.random_jitter(rng) if rng.random() < self.source_jitter else None

    def build(self, position):
        record = self.record_at(position)
        source = self.builder.source(self.path_of(record['source']), record['source'], self.offset_at(position), self.jitter_at(position))
        return self.builder.entry(record, source)

    def _work(self):
        position = 0
        try:
            while True:
                with self._lock:
                    while not self._stop and position >= self._want:
                        self._lock.wait(0.2)
                    if self._stop:
                        return
                    if position < self._floor:
                        position = self._floor                                  # a step ahead of the pool is never behind it
                entry = self.build(position)
                with self._lock:
                    self._entries[position] = entry
                    self._lock.notify_all()
                position += 1
        except BaseException as error:                                              # handed to the step that waits for an entry
            with self._lock:
                self._error = error
                self._lock.notify_all()

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def close(self):
        with self._lock:
            self._stop = True
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=30)

    def entries(self, step, positions):
        """The pool entries of ``positions`` at a step, waiting for the thread that makes them; the entries that left the window are dropped."""
        with self._lock:
            self._want = max(self._want, step * self.rotate + self.pool + self.lookahead)
            self._floor = max(self._floor, step * self.rotate)
            self._lock.notify_all()
            first = step == 0
            while any(p not in self._entries for p in positions):
                if self._error is not None:
                    raise RuntimeError(f'making the pictures of the pool failed: {self._error}') from self._error
                if first and self.log:
                    self.log(f'filling the pool: {len(self._entries)} of {self.pool}')
                self._lock.wait(5.0 if first else 1.0)
            out = [self._entries[p] for p in positions]
            for p in [p for p in self._entries if p < self._floor]:
                del self._entries[p]
            return out

    def batch(self, step):
        """The batch of a step (0-based), collated as the batches of a cache are."""
        self.start()
        draws = self.draw(step)
        entries = self.entries(step, [position for position, _ in draws])
        items = []
        for entry, (_, seed) in zip(entries, draws):
            rng = np.random.default_rng(seed)
            items.append(self.builder.item(entry, rng, variant=int(rng.integers(0, len(entry['record']['prompts'])))))
        return ID.collate(items)

    def __iter__(self):
        step = 0
        while True:
            yield self.batch(step)
            step += 1

    # ---- the fixed sets
    @torch.no_grad()
    def validation(self, count=0):
        """The fixed validation set (``count`` records spread over the validation records, 0 = all), made once: the first phrasing of every command, no dropout."""
        records = sorted(self.val, key=lambda r: (r['source'], json.dumps(r['program'], sort_keys=True)))
        if count and count < len(records):
            records = records[::max(1, len(records) // count)][:count]
        if not records:
            raise SystemExit('no validation records: raise validation_fraction and make the manifest again')
        sources, items = {}, []
        for record in records:
            if record['source'] not in sources:
                sources = {record['source']: self.builder.source(self.path_of(record['source']), record['source'])}
            items.append(self.builder.item(self.builder.entry(record, sources[record['source']]), None, 0))
        return ItemList(items)

    @torch.no_grad()
    def latents(self, count):
        """The latents of the source of the first ``count`` distinct training sources (the principal components of the visual bank are fitted on them)."""
        return [torch.from_numpy(self.builder.source(self.path_of(sha), sha)['z_x'].astype(np.float32)) for sha in self.sources[:count]]
