"""The dataset builder: one file (the header with the presets by their hashes, then a record per line) and the photos in a folder next to it, each under the hash of its bytes."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from training import imgdata as ID
from training import imgdataset as DS
from training import imgteacher as T
from training import imgtrain
from .conftest import ROOT
from .test_img_sft import make_photos

TOY = ROOT / 'configs/v0id-img-test.yaml'


def quiet(line):
    return None


def test_a_dataset_is_one_file_and_a_folder_of_photos_named_by_their_hashes(tmp_path):
    photos = make_photos(tmp_path / 'photos')
    count = DS.build(photos, tmp_path / 'ds', 'sft', per_source=4, seed=3, log=quiet)
    assert sorted(p.name for p in (tmp_path / 'ds').iterdir()) == [DS.DATA, DS.FILE]
    header, records, root = DS.read(tmp_path / 'ds')
    assert root == tmp_path / 'ds' and DS.locate(tmp_path / 'ds') == DS.locate(tmp_path / 'ds' / DS.FILE) == tmp_path / 'ds' / DS.FILE
    assert header['format'] == DS.FORMAT and header['stage'] == 'sft' and header['records'] == len(records) == count and header['sources'] == 14
    assert not {'engine', 'commands', 'root'} & set(header)
    files = DS.photos_of(root)
    assert set(files) == {r['source'] for r in records} and len(files) == 14
    for sha, path in files.items():
        assert path.parent == root / DS.DATA and path.name == sha + '.png' and DS.sha256_file(path) == sha                  # the name is the hash of the bytes
    assert sorted(p.read_bytes() for p in files.values()) == sorted(p.read_bytes() for p in photos.iterdir())               # the photos themselves, not a copy of their pixels
    for record in records:
        assert set(record) == {'source', 'split', 'program', 'prompts'} and record['split'] in ('train', 'val') and len(record['source']) == 64 and 2 <= len(record['prompts']) <= 40
        assert set(record['program']) == {'presets', 'ops', 'blend', 'strength', 'exclude', 'seed'} and T.Program.from_dict(record['program']) is not None
        assert all(set(p) == {'edit', 'not', 'note', 'scene', 'lang'} and p['lang'] in ('en', 'ru', 'es', 'de', 'fr') for p in record['prompts'])        # the language of a command is kept with it
        assert all(ref in header['presets'] for ref in record['program']['presets'])                                          # a program names its presets by their hashes
    assert (tmp_path / 'ds' / DS.FILE).stat().st_size < 12000 + 2000 * len(records)                                         # lines, not pictures


def test_the_presets_are_in_the_header_by_the_hash_of_what_makes_their_picture(tmp_path):
    DS.build(make_photos(tmp_path / 'photos', 4), tmp_path / 'ds', 'sft', log=quiet)
    header = DS.read(tmp_path / 'ds')[0]
    assert len(header['presets']) == len(list(T.DEFAULT_PRESETS.glob('*_lab_phrases.txt'))) >= 28
    for key, item in header['presets'].items():
        preset = T.Preset.from_dict(item)
        assert preset.id == key and item['backend'] == 'lab' and item['ops'] and item['command'] is None and len(item['phrases']['en']) >= 3
        assert all(len(item['phrases'][lang]) >= 3 for lang in ('ru', 'es', 'de', 'fr'))                                         # every look is said in five languages
        assert T.REGISTRY[key].to_dict() == item                                                                              # what was read is what the teacher knows now
    lines = (tmp_path / 'ds' / DS.FILE).read_text(encoding='utf-8').splitlines()
    key = next(iter(header['presets']))
    forged = dict(header, presets={**header['presets'], key: {**header['presets'][key], 'ops': [['exposure', 3.0]]}})        # a definition that is not the one of its hash
    (tmp_path / 'forged.jsonl').write_text('\n'.join([json.dumps(forged, ensure_ascii=False)] + lines[1:]), encoding='utf-8')
    with pytest.raises(ValueError, match='not its own'):
        DS.read(tmp_path / 'forged.jsonl')


def test_reading_a_dataset_makes_its_presets_the_ones_of_the_teacher(tmp_path):
    DS.build(make_photos(tmp_path / 'photos', 4), tmp_path / 'ds', 'sft', log=quiet)
    T.use([])
    assert not T.REGISTRY
    header, records, _ = DS.read(tmp_path / 'ds')
    assert set(T.REGISTRY) == set(header['presets'])
    graded = next(T.Program.from_dict(r['program']) for r in records if r['program']['presets'])
    assert T.execute(graded, np.random.default_rng(0).random((16, 16, 3))).shape == (16, 16, 3)                              # a program of the dataset runs by the presets of the dataset


def test_the_same_photos_and_seed_give_the_same_dataset_whatever_the_names_and_the_order(tmp_path):
    names = [f'q{i:02d}.png' for i in range(14)][::-1]
    a = make_photos(tmp_path / 'a')
    b = make_photos(tmp_path / 'b', names=names)                                                                     # the same pictures under other names, in the reverse order
    for folder, name in ((a, 'ds_a'), (b, 'ds_b')):
        DS.build(folder, tmp_path / name, 'sft', per_source=4, seed=3, log=quiet)
    text = lambda name: (tmp_path / name / DS.FILE).read_text(encoding='utf-8')
    assert text('ds_a') == text('ds_b') and sorted(p.name for p in (tmp_path / 'ds_a' / DS.DATA).iterdir()) == sorted(p.name for p in (tmp_path / 'ds_b' / DS.DATA).iterdir())
    DS.build(a, tmp_path / 'ds_c', 'sft', per_source=4, seed=4, log=quiet)
    assert text('ds_c') != text('ds_a')
    shutil.copy(a / 'p00.png', a / 'copy.png')                                                                       # the same picture twice is one source
    DS.build(a, tmp_path / 'ds_d', 'sft', per_source=4, seed=3, log=quiet)
    assert text('ds_d') == text('ds_a') and len(list((tmp_path / 'ds_d' / DS.DATA).iterdir())) == 14
    DS.build(a, tmp_path / 'ds_a', 'sft', per_source=4, seed=3, log=quiet)                                           # built again into the same folder: the same, nothing doubled
    assert text('ds_a') == text('ds_d') and len(list((tmp_path / 'ds_a' / DS.DATA).iterdir())) == 14


def test_a_dataset_may_sit_inside_the_folder_of_the_photos(tmp_path):
    photos = make_photos(tmp_path / 'photos', 5)
    DS.build(photos, photos / 'ds', 'sft', log=quiet)
    DS.build(photos, photos / 'ds', 'sft', log=quiet)                                                                # its own data/ is not taken for photos
    assert DS.read(photos / 'ds')[0]['sources'] == 5


def test_the_base_dataset_is_the_identity_and_a_split_is_a_function_of_the_hash(tmp_path):
    DS.build(make_photos(tmp_path / 'photos', 6), tmp_path / 'b', 'base', log=quiet)
    header, records, _ = DS.read(tmp_path / 'b')
    assert header['stage'] == 'base' and len(records) == 6 and all(T.Program.from_dict(r['program']).identity and len(r['prompts']) == 4 for r in records)
    assert all(r['split'] == DS.split_of_hash(r['source'], 0.02) for r in records)
    assert DS.split_of_hash('0' * 64, 0.02) == 'val' and DS.split_of_hash('f' * 64, 0.02) == 'train' and DS.split_of_hash('0' * 64, 0.0) == 'train'
    DS.build(make_photos(tmp_path / 'many', 40), tmp_path / 'm', 'sft', validation_fraction=0.3, log=quiet)
    split = {r['source']: r['split'] for r in DS.read(tmp_path / 'm')[1]}
    assert set(split.values()) == {'train', 'val'} and all(split[s] == DS.split_of_hash(s, 0.3) for s in split)
    folder = make_photos(tmp_path / 'folders' / 'val', 6)                                                              # a folder named val/ means nothing: the hash decides
    DS.build(folder.parent, tmp_path / 'f', 'sft', validation_fraction=0.0, log=quiet)
    assert {r['split'] for r in DS.read(tmp_path / 'f')[1]} == {'train'}


def test_avif_pictures_are_photos_and_a_photo_under_the_minimum_side_is_left_out(tmp_path):
    from PIL import features
    if not features.check('avif'):
        pytest.skip('this Pillow does not write AVIF')
    folder = make_photos(tmp_path / 'p', 3)                                                                         # 96 x 80
    Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8)).save(folder / 'big.avif')
    Image.fromarray(np.zeros((40, 50, 3), np.uint8)).save(folder / 'tiny.png')
    assert 'big.avif' in {p.name for p in ID.list_images(folder)} and ID.cover_crop(Image.open(folder / 'big.avif'), 64, 64).shape == (64, 64, 3)
    lines = []
    DS.build(folder, tmp_path / 'm', 'sft', min_side=64, log=lines.append)
    assert DS.read(tmp_path / 'm')[0]['sources'] == 4 and 'left out' in lines[0] and '1 photos' in lines[0]            # three 80 px photos and the avif, not the 40 px one
    assert any(p.suffix == '.avif' for p in (tmp_path / 'm' / DS.DATA).iterdir())
    DS.build(folder, tmp_path / 'all', 'sft', log=quiet)
    assert DS.read(tmp_path / 'all')[0]['sources'] == 5


def test_a_caption_goes_into_the_scene_of_every_prompt_of_its_photo(tmp_path):
    photos = make_photos(tmp_path / 'photos', 3)
    DS.build(photos, tmp_path / 'ds', 'sft', captions={'p01.png': 'a red barn'}, log=quiet)
    _, records, _ = DS.read(tmp_path / 'ds')
    caption = {DS.sha256_file(photos / name): text for name, text in (('p00.png', ''), ('p01.png', 'a red barn'), ('p02.png', ''))}
    assert all(p['scene'] == caption[r['source']] for r in records for p in r['prompts']) and any(p['scene'] for r in records for p in r['prompts'])


def test_a_dataset_that_is_not_one_and_a_folder_without_photos_are_refused(tmp_path):
    (tmp_path / 'empty').mkdir()
    with pytest.raises(SystemExit, match='no pictures'):
        DS.build(tmp_path / 'empty', tmp_path / 'ds', 'sft', log=quiet)
    (tmp_path / 'other.jsonl').write_text('{"format": "something"}\n')
    with pytest.raises(ValueError, match='not a dataset'):
        DS.read(tmp_path / 'other.jsonl')
    DS.build(make_photos(tmp_path / 'photos', 3), tmp_path / 'ds', 'sft', log=quiet)
    shutil.rmtree(tmp_path / 'ds' / DS.DATA)
    with pytest.raises(FileNotFoundError, match='photos of the dataset'):
        DS.photos_of(tmp_path / 'ds')


def test_make_dataset_is_a_mode_of_the_trainer(tmp_path, capsys):
    photos = make_photos(tmp_path / 'photos', 6)
    imgtrain.main(['--config', str(TOY), '--make-dataset', str(photos), '--out', str(tmp_path / 'ds'), '--per-source', '3', '--validation-fraction', '0.3', '--min-side', '64'])
    assert 'dataset.jsonl' in capsys.readouterr().out
    header, records, root = DS.read(tmp_path / 'ds')
    assert header['sources'] == 6 and header['stage'] == 'base' and len(records) == 6                                  # the stage is the one of the train: section, base by default
    assert len(DS.photos_of(root)) == 6 and not list(tmp_path.rglob('*.npz'))
