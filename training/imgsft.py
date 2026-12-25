"""The training stream of a dataset (``training/imgdataset.py``): the data of a stage without a pair on disk.

A dataset has, for every record, the sha256 of the source photo, the program of the teacher (the presets by their hashes, the operations, the strength, the protected components,
the seed of the grain) and its prompts, several phrasings of the same command. The pictures are made when they are needed: a pool of ``pool`` records is held in memory (the source
cut to the crop, the teacher's result, the latents of both, the features of C-RADIO, the statistics) and slides over the records, ``rotate`` of them a step, so a whole dataset
passes through a small amount of memory while it is trained on.

Everything is a function of the dataset and of ``seed``: the order of the records (the sources shuffled by epoch, the records of a source together), the window of the pool
at a step, which records a batch takes from it, which phrasing of the command each takes and whether its caption is dropped. The same dataset and seed give the same
batches at every step (the picture of a record is made by the presets of the dataset: the exact teacher on Lab, or the program of a backend).

The crop is not the centre of the photo: the photo is scaled to cover the crop and the crop sits at a point of what overflows it that is drawn from ``(seed, position)``, so a
record that comes again in the next epoch shows another part of a photo that is not 16:9 (``train.random_crop``). The validation set is always cut at the centre.

Two more variations come from the same draws. ``train.source_jitter``: with that probability the source gets a mild random change of tone and colour (exposure, contrast,
saturation, warmth, tint) before the program of the record is applied, so the teacher's target is exact for the changed source and the model meets every command on photos of
many tonalities. ``train.prompt_noise``: with that probability the command is typed differently (case, a full stop or an exclamation mark, a polite or filler opening). Neither
touches the validation records.
"""
import hashlib
import json
import os
import threading
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import imgdata as ID
from . import imgdataset as DS
from . import imgprompt as P
from . import imgteacher as T
from .imgdataset import sha256_file, split_of_hash
from .imgloss import soft_stats

ENTRY_VERSION = 1                                              # what an entry of the pool is made of: a change of how it is made changes the key of the cache of the pool
ENTRY_ARRAYS = {'z_x', 'z_y', 'stat_ids', 'stat_vec', 'y_stats', 'y_img'}


# ------------------------------------------------------------------------------------------------------------------ one sample
class Builder:
    """Makes the pictures and the tensors of a record, in memory and on demand: the latents of the source and of the target, the features of C-RADIO, the statistics, the ids of the prompt,
    the candidate slots of the banks and the hashes of the n-grams of the command."""
    def __init__(self, cfg, tokenizer, hasher, vhasher, codec, radio, crop, device, empty_scene=0.0, prompt_noise=0.0, turn=None, fingerprint=None):
        """turn: what the card is shared with (training.imgswap.Turn): the parts of a record that run on the card (the encoders) take it, one holder at a time; None: they take a lock of their own, so that
        the threads that make the records overlap their work on the CPU (the teacher, the programs of the presets) and not on the card."""
        self.fingerprint = fingerprint or {}                                              # what the pictures of the pool depend on besides the data (the VAE, C-RADIO and the type it computes in): the key of the cache of the pool
        self._card = threading.Lock()
        self.turn = turn if turn is not None else (lambda: self._card)
        self.cfg, self.tokenizer, self.hasher, self.vhasher = cfg, tokenizer, hasher, vhasher
        self.codec, self.radio, self.crop, self.device, self.empty_scene = codec, radio, tuple(crop), torch.device(device), empty_scene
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
            raise ValueError(f'{path} is not the photo of the dataset (its hash changed)')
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
        y = np.rint(np.clip(T.execute(program, source['x']), 0, 1) * 255).astype(np.uint8)
        with self.turn():
            y_t = torch.from_numpy(y).permute(2, 0, 1)[None].float().to(self.device) / 255.0
            if program.identity:                                                       # the target is the source, picture for picture: its latents are those of the source, not another pass of the VAE
                z_y = source['z_x']
            else:
                z_y = self.codec.encode(y_t * 2 - 1)[0][0].half().cpu().numpy()
            arrays = {'z_x': source['z_x'], 'z_y': z_y, 'stat_ids': source['stat_ids'], 'stat_vec': source['stat_vec'],
                      'y_stats': soft_stats(y_t)[0].half().cpu().numpy(), 'y_img': y}
        if 'f_x' in source:
            arrays['f_x'] = source['f_x']
        return {'arrays': arrays, 'record': record}

    def item(self, entry, rng=None, variant=0):
        """The sample of an entry: the phrasing ``variant`` of the command (an int, taken modulo the number of phrasings) and, with ``rng``, the caption dropped
        with the probability ``empty_scene``."""
        data, record = entry['arrays'], entry['record']
        fields = dict(record['prompts'][variant % len(record['prompts'])])
        if rng is not None and rng.random() < self.empty_scene:
            fields['scene'] = ''
        if rng is not None and self.prompt_noise and fields['edit'] and rng.random() < self.prompt_noise:
            fields['edit'] = T.say_differently(fields['edit'], rng, fields.get('lang', 'en'))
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
    """The training batches of a dataset, made from a sliding pool in memory (see the module). ``train`` records are those of the training sources (the combinations held out
    for the composition test are left out); ``validation(n)`` the fixed set of the validation sources. Reading the dataset makes its presets those of the teacher."""
    def __init__(self, dataset, builder, pool=100, rotate=4, batch_size=2, seed=0, lookahead=16, log=print, random_crop=True, source_jitter=0.0, workers=1, cache=None):
        """workers: the threads that make the records of the pool. A record is a function of its position alone, so the batches are the same for any number of them; what overlaps is the
        work off the card (the teacher, the programs of the presets), the encoders take the card one at a time.
        cache: a folder for the cache of the first pool (None: none). The records at the first ``pool + lookahead`` positions are written there as they are made, in a subfolder named by
        what they are a function of (the file of the dataset, the seed, the crop, the draws of the crop and of the jitter, the VAE and C-RADIO), and a run with the same key reads them
        instead of making them; the pool is the same, only it is there at once."""
        self.random_crop, self.source_jitter, self.workers = random_crop, source_jitter, workers
        self.header, records, self.root = DS.read(dataset)
        self.cache = self.key = None
        self.from_cache = 0
        if cache is not None:
            self.key = hashlib.sha256(json.dumps({'version': ENTRY_VERSION, 'teacher': T.VERSION, 'dataset': sha256_file(DS.locate(dataset)), 'seed': seed, 'crop': list(builder.crop),
                                                  'random_crop': random_crop, 'source_jitter': source_jitter, **builder.fingerprint}, sort_keys=True).encode()).hexdigest()[:20]
            self.cache = Path(cache) / self.key
        self.files = DS.photos_of(self.root)
        self.builder, self.pool, self.rotate, self.batch_size, self.seed, self.lookahead, self.log = builder, pool, rotate, batch_size, seed, lookahead, log
        self.train = [r for r in records if r['split'] == 'train' and not T.is_held_out(T.Program.from_dict(r['program']))]
        self.val = [r for r in records if r['split'] == 'val']
        if not self.train:
            raise SystemExit(f'{dataset}: no training records (every photo is in validation: make the dataset with a smaller --validation-fraction, or with more photos)')
        if pool < batch_size:
            raise ValueError(f'the pool ({pool}) is smaller than a batch ({batch_size})')
        by_source = {}
        for index, record in enumerate(self.train):
            by_source.setdefault(record['source'], []).append(index)
        self.sources = sorted(by_source)
        self.by_source = by_source
        self.stage = self.header['stage']
        self._lock = threading.Condition()
        self._entries, self._want, self._floor, self._next, self._error, self._stop = {}, 0, 0, 0, None, False
        self._epoch_orders = {}
        self._threads = []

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
        return self.files[sha]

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

    def cached(self, position):
        return self.cache is not None and position < self.pool + self.lookahead

    def load(self, position):
        """The entry of a position from the cache, or None when it is not there or is not whole (it is made again then)."""
        path = self.cache / f'{position}.npz'
        try:
            with np.load(path, allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in stored.files}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None
        if not ENTRY_ARRAYS <= arrays.keys() <= ENTRY_ARRAYS | {'f_x'} or ('f_x' in arrays) != (self.builder.radio is not None):
            return None
        return {'arrays': arrays, 'record': self.record_at(position)}

    def save(self, position, entry):
        self.cache.mkdir(parents=True, exist_ok=True)
        path = self.cache / f'{position}.npz'
        temporary = path.with_name(f'{position}.{os.getpid()}.{threading.get_ident()}.tmp.npz')
        np.savez(temporary, **entry['arrays'])
        os.replace(temporary, path)                                                       # whole or not there: another run never reads half of it

    def build(self, position):
        if self.cached(position):
            entry = self.load(position)
            if entry is not None:
                self.from_cache += 1
                return entry
        record = self.record_at(position)
        source = self.builder.source(self.path_of(record['source']), record['source'], self.offset_at(position), self.jitter_at(position))
        entry = self.builder.entry(record, source)
        if self.cached(position):
            self.save(position, entry)
        return entry

    def _work(self):
        try:
            while True:
                with self._lock:
                    while not self._stop and self._next >= self._want:
                        self._lock.wait(0.2)
                    if self._stop:
                        return
                    position = max(self._next, self._floor)                     # a step ahead of the pool is never behind it
                    self._next = position + 1                                   # the positions are handed out in order, to whichever thread is free
                entry = self.build(position)
                with self._lock:
                    self._entries[position] = entry
                    self._lock.notify_all()
        except BaseException as error:                                              # handed to the step that waits for an entry
            with self._lock:
                self._error = error
                self._lock.notify_all()

    def start(self):
        if not self._threads:
            self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(self.workers)]
            for thread in self._threads:
                thread.start()

    def close(self):
        with self._lock:
            self._stop = True
            self._lock.notify_all()
        for thread in self._threads:
            thread.join(timeout=30)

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
                    self.log(f'filling the pool: {len(self._entries)} of {self.pool}' + (f' ({self.from_cache} from the cache)' if self.from_cache else ''))
                self._lock.wait(5.0 if first else 1.0)
            out = [self._entries[p] for p in positions]
            for p in [p for p in self._entries if p < self._floor]:
                del self._entries[p]
            return out

    def batch(self, step):
        """The batch of a step (0-based): ``batch_size`` items of the pool, collated (``imgdata.collate``)."""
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
            raise SystemExit('no validation records: raise validation_fraction and make the dataset again')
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
