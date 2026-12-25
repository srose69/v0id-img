"""The dataset of v0id-img: one file and a folder of pictures next to it.

    DATASET/dataset.jsonl     the first line is the header (the format, the stage, the seed, and every preset by its hash with what makes its picture and what a person says for it),
                              then a record per line: the hash of a source photo, its split, the program of the teacher (the presets named by their hashes, the operations, the strength,
                              the protected components, the seed of the grain) and its prompts, several phrasings of the same command
    DATASET/data/<sha256>.<ext>   the photos, each under the hash of its bytes

Nothing else is stored: the pairs are made when they are needed (``training/imgsft.py``). The presets come from folders of ``<preset>_<backend>_phrases.txt`` (what a person says for the
look, one phrase a line) and, for a preset that is not made of the operations of ``training/imgteacher.py``, ``<preset>_<backend>_command.txt``; the dataset keeps their definitions, so a
run needs neither the folders nor the tools of a backend it does not use. The split of a photo (train or validation) is a function of its hash.

``python train.py --config C.yaml --make-dataset PHOTOS --out DATASET [--presets FOLDER ...]`` builds it, ``--dataset DATASET`` trains from it.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

from . import imgdata as ID
from . import imgteacher as T
from .imgdata import sha256_file, split_of_hash

FORMAT = 'v0id-img-dataset-v1'
FILE, DATA = 'dataset.jsonl', 'data'


def locate(path):
    """The file of a dataset given its folder or the file."""
    path = Path(path)
    return path / FILE if path.is_dir() else path


def build(photos, out, stage='sft', presets=None, per_source=4, seed=0, empty_rate=None, captions=None, min_side=0, validation_fraction=0.02, log=print):
    """Writes ``out/dataset.jsonl`` and the photos into ``out/data/`` (a hard link where the folder is on the same disk, else a copy). -> the number of records.
    ``presets``: folders of presets (default: ``presets/`` of the repository). The programs of a source depend on its hash and on ``seed`` only, not on the names or the order of the folder.
    ``min_side``: a photo whose shorter side is smaller is left out (the crop covers it by scaling up, so a small photo comes out soft). ``captions``: {file name: the scene}."""
    from PIL import Image
    out, photos = Path(out), Path(photos)
    empty_rate = {'scene': 0.5, 'not': 0.5, 'note': 0.5, **(empty_rate or {})}
    presets = T.read_presets(*(presets or [T.DEFAULT_PRESETS]))
    if stage == 'sft':
        T.check_tools(presets)                                                      # an sft dataset runs the presets that it is made of
    T.use(presets)
    files, small = {}, 0
    for path in ID.list_images(photos):
        if out.resolve() in path.resolve().parents:
            continue                                                                # the dataset may sit inside the folder of the photos
        if min_side:
            with Image.open(path) as image:
                if min(image.size) < min_side:
                    small += 1
                    continue
        files.setdefault(sha256_file(path), path)                                   # the same picture twice is one source
    if not files:
        raise SystemExit(f'no pictures in {photos}')
    data = out / DATA
    data.mkdir(parents=True, exist_ok=True)
    for sha, path in files.items():
        target = data / f'{sha}{path.suffix.lower()}'
        if not target.exists():
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
    split = {sha: split_of_hash(sha, validation_fraction) for sha in files}
    records = []
    for sha in sorted(files):
        rng = np.random.default_rng([seed, int(sha[:12], 16)])
        scene = (captions or {}).get(files[sha].name, '')
        for program in ID.programs_for(rng, stage, per_source, empty_rate):
            prompts = T.variants(program)
            for prompt in prompts:
                prompt['scene'] = scene
            records.append({'source': sha, 'split': split[sha], 'program': program.to_dict(), 'prompts': prompts})
    header = {'format': FORMAT, 'stage': stage, 'teacher': T.VERSION, 'seed': seed, 'sources': len(files), 'records': len(records), 'validation': f'the hash, {validation_fraction}',
              'presets': {preset.id: preset.to_dict() for preset in presets}}
    with (out / FILE).open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(header, ensure_ascii=False) + '\n')
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    log(f'{out / FILE}: {len(records)} records of {len(files)} photos in {data}/, {sum(1 for s in split.values() if s == "val")} of them for validation ({header["validation"]}); {len(presets)} presets' +
        (f' ({small} photos left out: the shorter side is under {min_side} px)' if small else ''))
    return len(records)


def read(path):
    """-> (header, records, the folder of the dataset). The presets of the header become the presets of the teacher: the dataset says what its programs name."""
    file = locate(path)
    with open(file, encoding='utf-8') as stream:
        header = json.loads(stream.readline())
        if header.get('format') != FORMAT:
            raise ValueError(f"{file}: not a dataset (format {header.get('format')!r}); make it with train.py --make-dataset")
        records = [json.loads(line) for line in stream if line.strip()]
    presets = []
    for key, item in header['presets'].items():
        preset = T.Preset.from_dict(item)
        if preset.id != key:
            raise ValueError(f'{file}: the preset {preset.name!r} is kept under a hash that is not its own (the file was changed)')
        presets.append(preset)
    T.use(presets)
    return header, records, file.parent


def photos_of(root):
    """{sha256: the path of the photo} of the folder ``data/`` of a dataset."""
    folder = Path(root) / DATA
    if not folder.is_dir():
        raise FileNotFoundError(f'{folder}: the photos of the dataset are not there')
    return {path.stem: path for path in sorted(folder.iterdir()) if path.suffix.lower() in ID.IMAGE_SUFFIXES}
