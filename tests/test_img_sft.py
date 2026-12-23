"""The sft data without pairs on disk: the prompts of the presets, the manifest (a hash, a program, prompts), the pool in memory that slides over the records, and that all of it is
a function of the manifest and the seed."""
import json
import shutil
import warnings

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from tokenizers import Tokenizer

from model import build_model, load_config, train_section
from training import data as D
from training import imgdata as ID
from training import imgsft as S
from training import imgprompt as P
from training import imgteacher as T
from training import imgtrain
from training.imgcodec import make_codec, make_radio
from .conftest import ROOT

TOY = ROOT / 'configs/v0id-img-test.yaml'


# ------------------------------------------------------------------------------------------------------------------ the texts of the presets
def test_every_preset_has_three_english_and_two_russian_texts_that_say_what_it_is_not_the_numbers():
    assert set(T.PRESET_TEXTS) == set(T.PRESETS)
    for name, texts in T.PRESET_TEXTS.items():
        assert len(texts['en']) == 3 and len(texts['ru']) == 2 and set(texts['short']) == {'en', 'ru'}
        phrasings = texts['en'] + texts['ru']
        assert len(set(phrasings)) == len(phrasings)                                                                # the phrasings differ
        assert all(t and not any(c.isdigit() for c in t) for t in phrasings + list(texts['short'].values()))        # a look is not described by its parameters


def test_a_program_is_said_in_several_ways_in_the_language_of_each_way():
    five = T.variants(T.Program(presets=['vivid']))
    assert len(five) == 5 and [v['edit'] for v in five[:3]] == T.PRESET_TEXTS['vivid']['en'] and [v['edit'] for v in five[3:]] == T.PRESET_TEXTS['vivid']['ru']
    assert len(T.variants(T.Program())) == 4
    with_ops = T.variants(T.Program(presets=['vivid'], ops=[T.Op('exposure', 0.5)], exclude=['color'], strength=0.6))
    assert len(with_ops) == 3 and with_ops[0]['edit'] == 'vivid colours, then exposure +0.5' and with_ops[2]['edit'].endswith('затем экспозиция +0.5')
    assert [v['not'] for v in with_ops] == ['do not change the colors', 'do not change the colors', 'не менять цвета'] and with_ops[2]['note'] == 'сила 60%'
    blend = T.variants(T.Program(presets=['warm_sunset', 'cool_matte'], blend=0.2))
    assert len(blend) == 3 and blend[0]['edit'] == 'mix warm_sunset and cool_matte with weight 0.20' and blend[1]['edit'] == 'warm sunset glow with a hint of cool matte tones'
    assert T.variants(T.Program(presets=['warm_sunset', 'cool_matte'], blend=0.8))[1]['edit'] == 'cool matte tones with a hint of warm sunset glow'
    assert 'half' in T.variants(T.Program(presets=['warm_sunset', 'cool_matte'], blend=0.5))[1]['edit']
    assert len(T.variants(T.Program(ops=[T.Op('contrast', 0.2)]))) == 2
    rng = np.random.default_rng(0)
    for _ in range(200):                                                                                               # every program of the sampler is said, in at least two ways
        program = T.random_program(rng, exclude_rate=0.5, strength_rate=0.5)
        said = T.variants(program)
        assert 2 <= len(said) <= 5 and all(v['edit'] for v in said)


# ------------------------------------------------------------------------------------------------------------------ the manifest
def make_photos(folder, count=14, seed=0, names=None):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        y, x = np.mgrid[0:80, 0:96] / 96.0
        channels = [0.5 + 0.4 * np.sin(2 * np.pi * (rng.uniform(0.5, 2) * x + rng.uniform(0.5, 2) * y) + rng.uniform(0, 6)) for _ in range(3)]
        Image.fromarray((np.clip(np.stack(channels, -1), 0, 1) * 255).astype(np.uint8)).save(folder / (names[i] if names else f'p{i:02d}.png'))
    return folder


def test_the_manifest_holds_a_hash_a_program_and_prompts_and_nothing_else(tmp_path):
    photos = make_photos(tmp_path / 'photos')
    count = S.make_manifest(photos, tmp_path / 'm.jsonl', 'sft', per_source=4, seed=3, log=lambda line: None)
    header, records = S.read_manifest(tmp_path / 'm.jsonl')
    assert header['format'] == S.FORMAT and header['stage'] == 'sft' and header['engine'] == 'lab' and header['records'] == len(records) == count and header['sources'] == 14
    index = json.loads(S.index_path(tmp_path / 'm.jsonl').read_text())
    assert set(index['files']) == {r['source'] for r in records} and len(index['files']) == 14
    for record in records:
        assert set(record) == {'source', 'split', 'program', 'prompts'} and record['split'] in ('train', 'val') and len(record['source']) == 64 and 2 <= len(record['prompts']) <= 5
        assert set(record['program']) == {'presets', 'ops', 'blend', 'strength', 'exclude', 'seed'} and T.Program.from_dict(record['program']) is not None
        assert all(set(p) == {'edit', 'not', 'note', 'scene'} for p in record['prompts'])
    assert (tmp_path / 'm.jsonl').stat().st_size < 2000 * len(records)                                                 # a line, not a picture


def test_avif_pictures_are_photos_and_a_photo_under_the_minimum_side_is_left_out(tmp_path):
    from PIL import features
    if not features.check('avif'):
        pytest.skip('this Pillow does not write AVIF')
    folder = make_photos(tmp_path / 'p', 3)                                                                         # 96 x 80
    Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8)).save(folder / 'big.avif')
    Image.fromarray(np.zeros((40, 50, 3), np.uint8)).save(folder / 'tiny.png')
    assert 'big.avif' in {p.name for p in ID.list_images(folder)} and ID.cover_crop(Image.open(folder / 'big.avif'), 64, 64).shape == (64, 64, 3)
    lines = []
    S.make_manifest(folder, tmp_path / 'm.jsonl', 'sft', min_side=64, log=lines.append)
    assert S.read_manifest(tmp_path / 'm.jsonl')[0]['sources'] == 4 and 'left out' in lines[0] and '1 photos' in lines[0]            # three 80 px photos and the avif, not the 40 px one
    S.make_manifest(folder, tmp_path / 'all.jsonl', 'sft', log=lambda line: None)
    assert S.read_manifest(tmp_path / 'all.jsonl')[0]['sources'] == 5


def test_a_transparent_picture_is_put_on_white_not_shown_as_what_its_transparent_pixels_hold(tmp_path):
    import warnings
    pixels = np.zeros((40, 60, 4), np.uint8)                                                                           # black, with the left half transparent and the right opaque red
    pixels[:, 30:] = (200, 20, 20, 255)
    rgba = Image.fromarray(pixels, 'RGBA')
    flat = np.asarray(ID.flatten(rgba))
    assert tuple(flat[5, 5]) == (255, 255, 255) and tuple(flat[5, 50]) == (200, 20, 20)                               # white where it was transparent
    assert tuple(np.asarray(rgba.convert('RGB'))[5, 5]) == (0, 0, 0)                                                   # what convert('RGB') showed: black
    translucent = Image.fromarray(np.dstack([np.zeros((8, 8, 3), np.uint8), np.full((8, 8), 128, np.uint8)]), 'RGBA')
    assert 120 <= int(np.asarray(ID.flatten(translucent))[0, 0, 0]) <= 135                                            # half transparent black on white: mid grey
    palette = Image.new('P', (8, 8), 0)
    palette.putpalette([0, 0, 0, 255, 0, 0] + [0] * 250 * 3)
    palette.info['transparency'] = 0                                                                                   # the palette entry 0 is transparent
    with warnings.catch_warnings():
        warnings.simplefilter('error')                                                                                 # no "Palette images with Transparency" warning
        assert tuple(np.asarray(ID.flatten(palette))[0, 0]) == (255, 255, 255)
    for mode, image in (('RGB', Image.new('RGB', (8, 8), (10, 20, 30))), ('L', Image.new('L', (8, 8), 77))):
        assert ID.flatten(image).mode == 'RGB'
    crop = ID.cover_crop(rgba, 32, 32)
    assert crop.shape == (32, 32, 3) and crop.max() <= 1.0 and crop[:, :8].min() > 0.9                                 # the transparent side of the crop is white
    from training.imgsession import read_image
    path = tmp_path / 'logo.png'
    rgba.save(path)
    assert tuple(np.asarray(read_image(path))[5, 5]) == (255, 255, 255)                                               # the same for the picture that a user gives to edit_img.py


def test_the_same_photos_and_seed_give_the_same_manifest_whatever_the_names_and_the_order(tmp_path):
    names = [f'q{i:02d}.png' for i in range(14)][::-1]
    a = make_photos(tmp_path / 'a')
    b = make_photos(tmp_path / 'b', names=names)                                                                     # the same pictures under other names, in the reverse order
    for folder, name in ((a, 'a.jsonl'), (b, 'b.jsonl')):
        S.make_manifest(folder, tmp_path / name, 'sft', per_source=4, seed=3, log=lambda line: None)
    assert (tmp_path / 'a.jsonl').read_text() == (tmp_path / 'b.jsonl').read_text()
    S.make_manifest(a, tmp_path / 'c.jsonl', 'sft', per_source=4, seed=4, log=lambda line: None)
    assert (tmp_path / 'c.jsonl').read_text() != (tmp_path / 'a.jsonl').read_text()
    shutil.copy(a / 'p00.png', a / 'copy.png')                                                                       # the same picture twice is one source
    S.make_manifest(a, tmp_path / 'd.jsonl', 'sft', per_source=4, seed=3, log=lambda line: None)
    assert (tmp_path / 'd.jsonl').read_text() == (tmp_path / 'a.jsonl').read_text()


def test_the_base_manifest_is_the_identity_and_a_split_is_a_function_of_the_hash(tmp_path):
    S.make_manifest(make_photos(tmp_path / 'photos', 6), tmp_path / 'b.jsonl', 'base', log=lambda line: None)
    header, records = S.read_manifest(tmp_path / 'b.jsonl')
    assert header['stage'] == 'base' and len(records) == 6 and all(T.Program.from_dict(r['program']).identity and len(r['prompts']) == 4 for r in records)
    splits = [S.split_of_hash(r['source'], 0.5) for r in records]
    assert splits == [S.split_of_hash(r['source'], 0.5) for r in records] and {'train', 'val'} <= set(splits + ['train', 'val'])
    assert S.split_of_hash('0' * 64, 0.02) == 'val' and S.split_of_hash('f' * 64, 0.02) == 'train'


def test_the_validation_photos_go_into_a_folder_and_the_manifest_takes_the_split_from_where_a_file_is(tmp_path):
    a, b = make_photos(tmp_path / 'a', 20), make_photos(tmp_path / 'b', 20)
    moved, total = S.split_photos(a, 0.3)
    assert 0 < moved == total < 20 and len(list((a / 'val').iterdir())) == moved and len(ID.list_images(a)) == 20          # a share by the hash; nothing is lost
    assert S.split_photos(a, 0.3) == (0, moved)                                                                        # a second run changes nothing
    assert S.split_photos(b, 0.3) == (moved, moved) and sorted(p.name for p in (b / 'val').iterdir()) == sorted(p.name for p in (a / 'val').iterdir())     # the same photos
    selected = {S.sha256_file(p) for p in (a / 'val').iterdir()}
    assert all(S.split_of_hash(S.sha256_file(p), 0.3) == 'train' for p in ID.list_images(a) if p.parent == a)
    lines = []
    S.make_manifest(a, tmp_path / 'm.jsonl', 'sft', validation_fraction=0.9, log=lines.append)                           # the fraction is not used: the folder decides
    header, records = S.read_manifest(tmp_path / 'm.jsonl')
    assert header['validation'] == 'the folder val/' and {r['source'] for r in records if r['split'] == 'val'} == selected and 'for validation (the folder val/)' in lines[0]
    assert {r['split'] for r in records if r['source'] not in selected} == {'train'}
    S.make_manifest(make_photos(tmp_path / 'c', 20), tmp_path / 'h.jsonl', 'sft', validation_fraction=0.3, log=lambda line: None)       # no val/: the hash decides, as split_photos does
    assert {r['source'] for r in S.read_manifest(tmp_path / 'h.jsonl')[1] if r['split'] == 'val'} == selected
    (a / 'val' / 'same.png').write_bytes(next(p for p in ID.list_images(a) if p.parent == a).read_bytes())               # a photo in both places is one source, in one split
    S.make_manifest(a, tmp_path / 'd.jsonl', 'sft', log=lambda line: None)
    both = S.read_manifest(tmp_path / 'd.jsonl')[1]
    assert len({r['source'] for r in both}) == 20 and all(len({r['split'] for r in both if r['source'] == s}) == 1 for s in {r['source'] for r in both})
    clash = make_photos(tmp_path / 'clash', 2)
    (clash / 'val').mkdir()
    shutil.copy(clash / 'p01.png', clash / 'val' / 'p00.png')                                                          # val/ already has a different picture of the name p00.png
    with pytest.raises(FileExistsError, match='two photos of one name'):
        S.split_photos(clash, 1.0)
    assert (clash / 'p00.png').exists()                                                                                # nothing was overwritten


def test_a_stream_takes_the_split_of_a_record_and_falls_back_to_the_hash_for_an_older_manifest(tiny, tmp_path):
    stream = stream_of(tiny)
    header, records = S.read_manifest(tiny['manifest'])
    assert {r['source'] for r in stream.val} == {r['source'] for r in records if r['split'] == 'val'}
    older = tmp_path / 'old.jsonl'
    shutil.copy(S.index_path(tiny['manifest']), S.index_path(older))
    with older.open('w', encoding='utf-8') as out:
        out.write(json.dumps(header) + '\n')
        for r in records:
            out.write(json.dumps({k: v for k, v in r.items() if k != 'split'}, ensure_ascii=False) + '\n')
    fallback = S.SftStream(older, tiny['builder'], validation_fraction=0.2, pool=6, rotate=2, batch_size=3, seed=1, log=None)
    assert {r['source'] for r in fallback.val} == {r['source'] for r in stream.val}                                      # the same fraction, the same photos


def test_a_stream_pretrains_too_the_base_manifest_is_the_identity_with_four_phrasings(tiny, tmp_path):
    manifest = tmp_path / 'base.jsonl'
    S.make_manifest(tiny['photos'], manifest, 'base', validation_fraction=0.2, log=lambda line: None)
    out = tmp_path / 'run'
    imgtrain.main(['--config', str(TOY), '--manifest', str(manifest), '--tokenizer', str(tiny['base'] / 'tok.json'), '--out', str(out), '--device', 'cpu', '--steps', '4',
                   '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '3', '--pool', '8', '--rotate', '1', '--eval-examples', '0', '--stage', 'base'])
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['stage'] == 'base' and payload['meta']['stage'] == 'base' and payload['step'] == 4
    stream = S.SftStream(manifest, tiny['builder'], pool=8, rotate=1, batch_size=3, seed=1, log=None)
    batch = stream.batch(0)
    assert float((batch['z_x'] - batch['z_y']).abs().max()) < 0.05                                                      # the target is the source (quantized to 8 bits before it is encoded)
    assert all(T.Program.from_dict(r['program']).identity for r in stream.train + stream.val) and not list(tmp_path.rglob('*.npz'))
    stream.close()


def test_split_val_is_a_mode_of_the_trainer(tmp_path, capsys):
    photos = make_photos(tmp_path / 'photos', 12)
    imgtrain.main(['--config', str(TOY), '--split-val', str(photos), '--validation-fraction', '0.4'])
    assert 'moved into val/' in capsys.readouterr().out and (photos / 'val').is_dir() and len(ID.list_images(photos)) == 12


def test_the_photos_of_a_manifest_are_checked_against_their_hash(tmp_path, tiny):
    photo = next(iter(tiny['index']['files'].values()))
    path = tiny['photos'] / photo
    sha = next(k for k, v in tiny['index']['files'].items() if v == photo)
    assert S.sha256_file(path) == sha
    bytes_ = path.read_bytes()
    try:
        path.write_bytes(bytes_ + b'0')
        with pytest.raises(ValueError, match='hash changed'):
            tiny['builder'].source(path, sha)
    finally:
        path.write_bytes(bytes_)


# ------------------------------------------------------------------------------------------------------------------ the pool
@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """Fourteen small photos, the manifest of them, a vocabulary trained on its prompts, and the builder of the toy model on the CPU."""
    base = tmp_path_factory.mktemp('sft')
    photos = make_photos(base / 'photos')
    manifest = base / 'm.jsonl'
    S.make_manifest(photos, manifest, 'sft', per_source=4, seed=1, validation_fraction=0.2, log=lambda line: None)
    imgtrain.main(['--config', str(TOY), '--build-tokenizer', '--manifest', str(manifest), '--tokenizer', str(base / 'tok.json'), '--synthetic', '200', '--vocab-size', '700'])
    tokenizer = Tokenizer.from_file(str(base / 'tok.json'))
    cfg = load_config(TOY, vocab_size=tokenizer.get_vocab_size())
    hasher, vhasher = P.BankHasher(tokenizer, cfg.bank), P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None
    builder = S.Builder(cfg, tokenizer, hasher, vhasher, make_codec(cfg), make_radio(cfg), (64, 64), 'cpu', 'lab', empty_scene=0.5)
    return {'base': base, 'photos': photos, 'manifest': manifest, 'tokenizer': tokenizer, 'cfg': cfg, 'builder': builder, 'index': json.loads(S.index_path(manifest).read_text())}


def stream_of(tiny, **kw):
    options = dict(validation_fraction=0.2, pool=6, rotate=2, batch_size=3, seed=1, lookahead=4, log=None)
    options.update(kw)
    return S.SftStream(tiny['manifest'], tiny['builder'], **options)


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_order_the_window_and_the_draw_are_functions_of_the_seed(tiny):
    a, b, other = stream_of(tiny), stream_of(tiny), stream_of(tiny, seed=2)
    assert len(a) == len(a.train) > 14 and all(T.is_held_out(T.Program.from_dict(r['program'])) is False for r in a.train)       # the held-out combinations are not trained on
    assert {r['source'] for r in a.train}.isdisjoint({r['source'] for r in a.val}) and a.val
    positions = range(3 * len(a))
    order = [a.record_at(p)['source'] + json.dumps(a.record_at(p)['program']) for p in positions]
    assert order == [b.record_at(p)['source'] + json.dumps(b.record_at(p)['program']) for p in positions]
    assert order != [other.record_at(p)['source'] + json.dumps(other.record_at(p)['program']) for p in positions]
    for epoch in range(3):                                                                                           # an epoch is every record once, the records of a source together
        chunk = [a.record_at(epoch * len(a) + i) for i in range(len(a))]
        assert sorted(json.dumps(r, sort_keys=True) for r in chunk) == sorted(json.dumps(r, sort_keys=True) for r in a.train)
        seen = [r['source'] for r in chunk]
        assert all(seen[i] == seen[i - 1] or seen[i] not in seen[:i] for i in range(1, len(seen)))
    assert list(a.window(0)) == list(range(6)) and list(a.window(5)) == list(range(10, 16))                         # rotate 2 of a pool of 6
    for step in range(6):
        drawn = a.draw(step)
        assert drawn == b.draw(step) and len({p for p, _ in drawn}) == 3 and all(p in a.window(step) for p, _ in drawn)
    assert a.draw(3) != other.draw(3)


def test_a_batch_is_the_same_whenever_and_however_it_is_made_also_from_the_middle_of_a_run(tiny):
    first = stream_of(tiny)
    batches = [first.batch(s) for s in range(6)]
    first.close()
    again = stream_of(tiny)
    resumed = again.batch(4)                                                                                         # a stream that starts at step 4 (the pool of the window of step 4)
    again.close()
    assert same(resumed, batches[4]) and not same(batches[3], batches[4])
    third = stream_of(tiny)
    iterator = iter(third)
    assert all(same(next(iterator), batches[s]) for s in range(3))
    third.close()
    assert set(batches[0]) >= {'z_x', 'z_y', 'ids', 'slots', 'stat_vec', 'y_stats', 'y_img', 'f_x'} and batches[0]['z_x'].shape[0] == 3
    assert batches[0]['y_img'].dtype == torch.float32 and 0 <= float(batches[0]['y_img'].min()) and float(batches[0]['y_img'].max()) <= 1


def test_the_pool_is_a_window_of_memory_not_the_whole_dataset(tiny):
    stream = stream_of(tiny, pool=6, rotate=2, lookahead=4)
    for step in range(12):
        stream.batch(step)
        assert len(stream._entries) <= 6 + 4 + 2
    assert 12 * 2 + 6 > len(stream._entries) and len(stream.train) > 6 + 4 + 2                                     # more records went through than are ever held
    stream.close()


def test_the_crop_covers_the_picture_and_sits_at_a_chosen_point_of_what_overflows():
    assert ID.cover_box((96, 80), 64, 64) == ((77, 64), (6, 0))                                                      # scaled by 0.8; 13 columns overflow: the centre is column 6 (as // 2 gave)
    assert ID.cover_box((96, 80), 64, 64, (0, 0))[1] == (0, 0) and ID.cover_box((96, 80), 64, 64, (1, 1))[1] == (13, 0) and ID.cover_box((96, 80), 64, 64, (0.5, 1))[1] == (6, 0)
    assert ID.cover_box((80, 96), 64, 64, (1, 1))[1] == (0, 13) and ID.cover_box((128, 72), 128, 72, (0.9, 0.2)) == ((128, 72), (0, 0))              # a 16:9 picture has nothing to choose
    image = make_photos_image(96, 80)
    whole = np.asarray(image.resize((77, 64), Image.LANCZOS)).astype(np.float64) / 255.0
    assert np.array_equal(ID.cover_crop(image, 64, 64, (0, 0)), whole[:, :64]) and np.array_equal(ID.cover_crop(image, 64, 64, (1, 1)), whole[:, 13:])
    assert np.array_equal(ID.cover_crop(image, 64, 64), whole[:, 6:70])                                              # the default is what it always was
    assert not np.array_equal(ID.cover_crop(image, 64, 64, (0, 0)), ID.cover_crop(image, 64, 64, (1, 1)))


def make_photos_image(width, height):
    y, x = np.mgrid[0:height, 0:width] / max(width, height)
    return Image.fromarray((np.clip(np.stack([0.5 + 0.4 * np.sin(9 * x + i + 5 * y * (i + 1)) for i in range(3)], -1), 0, 1) * 255).astype(np.uint8))


def test_a_record_is_cut_at_a_point_drawn_from_the_seed_and_its_position(tiny):
    a, b, other, fixed = stream_of(tiny), stream_of(tiny), stream_of(tiny, seed=2), stream_of(tiny, random_crop=False)
    offsets = [a.offset_at(p) for p in range(40)]
    assert offsets == [b.offset_at(p) for p in range(40)] and offsets != [other.offset_at(p) for p in range(40)]       # a function of (seed, position)
    assert len(set(offsets)) == 40 and all(0 <= u < 1 and 0 <= v < 1 for u, v in offsets) and {fixed.offset_at(p) for p in range(40)} == {(0.5, 0.5)}
    builder = a.builder
    sha = a.train[0]['source']
    corners = {builder.source(a.path_of(sha), sha, a.offset_at(p))['corner'] for p in range(40)}
    assert len(corners) > 4 and all(0 <= left <= 13 and top == 0 for left, top in corners)                           # the photos are 96 x 80 and the crop 64 x 64: 13 columns to choose from
    again = builder.source(a.path_of(sha), sha, a.offset_at(7))
    assert again is builder.source(a.path_of(sha), sha, a.offset_at(7)) and np.array_equal(again['x'], b.builder.source(b.path_of(sha), sha, b.offset_at(7))['x'])
    seen_before = [a.batch(s) for s in range(4)]
    fixed_batches = [fixed.batch(s) for s in range(4)]
    assert any(not same(x, y) for x, y in zip(seen_before, fixed_batches))                                            # another crop is another latent
    for stream in (a, b, other, fixed):
        stream.close()


def test_a_picture_with_nothing_to_cut_off_is_encoded_once_whatever_the_offset_and_the_validation_is_always_the_centre(tiny, tmp_path):
    square = tmp_path / 'sq'
    square.mkdir()
    make_photos_image(80, 80).save(square / 'a.png')
    builder = tiny['builder']
    sha = S.sha256_file(square / 'a.png')
    first = builder.source(square / 'a.png', sha, (0, 0))
    assert first is builder.source(square / 'a.png', sha, (1, 1)) and first['corner'] == (0, 0)                      # the same key: one VAE and C-RADIO pass for every record of it
    centre, random = stream_of(tiny, random_crop=False).validation(4), stream_of(tiny, random_crop=True).validation(4)
    assert all(same(centre[i], random[i]) for i in range(4))


def test_a_jitter_is_a_mild_program_of_one_to_three_distinct_operations_within_their_ranges():
    rng = np.random.default_rng(0)
    counts = set()
    for _ in range(500):
        program = T.random_jitter(rng)
        names = [op.name for op in program.ops]
        counts.add(len(names))
        assert not program.presets and 1 <= len(names) <= 3 and len(set(names)) == len(names) and not program.exclude and program.strength == 1.0
        assert all(T.JITTER_OPS[op.name][0] <= op.value <= T.JITTER_OPS[op.name][1] and op.value == round(op.value, 2) for op in program.ops)
    assert counts == {1, 2, 3}
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    assert T.random_jitter(a).to_dict() == T.random_jitter(b).to_dict()
    picture = np.random.default_rng(1).random((24, 32, 3))
    changed = T.execute(T.random_jitter(np.random.default_rng(2)), picture)
    assert changed.shape == picture.shape and 0.0 < float(np.abs(changed - picture).mean()) < 0.2                      # a change, and a mild one


def test_a_command_typed_differently_says_the_same_in_the_same_language():
    texts = list(T.PRESET_TEXTS['warm_sunset']['en']) + list(T.PRESET_TEXTS['warm_sunset']['ru']) + ['leave it as it is', 'mix warm_sunset and cool_matte with weight 0.70, then exposure +0.5']
    prefixes = [p for language in T.NOISE_PREFIXES.values() for p in language]
    for text in texts:
        seen = set()
        for seed in range(300):
            out = T.say_differently(text, np.random.default_rng(seed))
            core = out.lower().rstrip('.!')
            for prefix in prefixes:
                core = core[len(prefix):] if core.startswith(prefix) else core
            assert core == text.lower().rstrip('.!') and out == T.say_differently(text, np.random.default_rng(seed))
            seen.add(out)
        assert len(seen) >= 10
    english = {T.say_differently('vivid colours', np.random.default_rng(s)) for s in range(200)}
    russian = {T.say_differently('яркие сочные цвета', np.random.default_rng(s)) for s in range(200)}
    assert any(o.startswith(('please', 'Please', 'can you', 'i want', 'just', 'make it:', 'hey,')) for o in english)
    assert any(o.lower().startswith(tuple(T.NOISE_PREFIXES['ru'])) for o in russian) and not any(o.lower().startswith(tuple(T.NOISE_PREFIXES['en'])) for o in russian)


def test_the_source_is_changed_by_a_drawn_jitter_and_the_target_is_made_from_the_changed_source(tiny):
    a, b, other, none, always = stream_of(tiny, source_jitter=0.5), stream_of(tiny, source_jitter=0.5), stream_of(tiny, source_jitter=0.5, seed=2), stream_of(tiny, source_jitter=0), \
        stream_of(tiny, source_jitter=1.0)
    drawn = [a.jitter_at(p) for p in range(600)]
    share = sum(j is not None for j in drawn) / 600
    assert 0.42 < share < 0.58 and [None if j is None else j.to_dict() for j in drawn[:50]] == [None if j is None else j.to_dict() for j in (b.jitter_at(p) for p in range(50))]
    assert [None if j is None else j.to_dict() for j in drawn[:50]] != [None if j is None else j.to_dict() for j in (other.jitter_at(p) for p in range(50))]
    assert all(none.jitter_at(p) is None for p in range(50)) and all(always.jitter_at(p) is not None for p in range(50))
    builder = a.builder
    identity = next(r for r in a.train if T.Program.from_dict(r['program']).identity)
    graded = next(r for r in a.train if T.Program.from_dict(r['program']).presets)
    for record in (identity, graded):
        path, sha, jitter = a.path_of(record['source']), record['source'], T.random_jitter(np.random.default_rng(3))
        plain, changed = builder.source(path, sha), builder.source(path, sha, (0.5, 0.5), jitter)
        assert not np.array_equal(plain['x'], changed['x']) and float(np.abs(plain['z_x'].astype(np.float32) - changed['z_x'].astype(np.float32)).max()) > 0.01
        assert not np.array_equal(plain['stat_vec'], changed['stat_vec']) and changed is builder.source(path, sha, (0.5, 0.5), jitter)       # other statistics; one encoding for the same jitter
        assert np.array_equal(changed['x'], np.rint(changed['x'] * 255) / 255)                                                           # on the 8-bit grid
        entry = builder.entry(record, changed)
        expected = T.execute(T.Program.from_dict(record['program']), changed['x'])
        assert np.abs(entry['arrays']['y_img'].astype(np.float64) / 255 - expected).max() <= 0.5 / 255 + 1e-9                         # the target is the teacher on the changed source
        if T.Program.from_dict(record['program']).identity:
            assert np.array_equal(entry['arrays']['y_img'], np.rint(changed['x'] * 255).astype(np.uint8))
    centre, jittered = stream_of(tiny, source_jitter=0).validation(4), stream_of(tiny, source_jitter=1.0).validation(4)
    assert all(same(centre[i], jittered[i]) for i in range(4))                                                            # the validation set is never changed
    for stream in (a, b, other, none, always):
        stream.close()


def test_the_command_is_typed_differently_with_a_probability_and_never_in_validation(tiny):
    builder = tiny['builder']
    noisy = S.Builder(tiny['cfg'], tiny['tokenizer'], builder.hasher, builder.vhasher, builder.codec, builder.radio, (64, 64), 'cpu', 'lab', 0.0, prompt_noise=1.0)
    quiet = S.Builder(tiny['cfg'], tiny['tokenizer'], builder.hasher, builder.vhasher, builder.codec, builder.radio, (64, 64), 'cpu', 'lab', 0.0, prompt_noise=0.0)
    stream = stream_of(tiny)
    entry = stream.build(0)
    plain = quiet.item(entry, np.random.default_rng(1), 0)
    assert torch.equal(noisy.item(entry, None, 0)['ids'], plain['ids']) and torch.equal(quiet.item(entry, np.random.default_rng(9), 0)['ids'], plain['ids'])
    assert sum(not torch.equal(noisy.item(entry, np.random.default_rng(s), 0)['ids'], plain['ids']) for s in range(30)) >= 15                       # most draws type it differently
    assert torch.equal(noisy.item(entry, np.random.default_rng(4), 0)['ids'], noisy.item(entry, np.random.default_rng(4), 0)['ids'])            # and the same draw the same way
    texts = imgtrain.manifest_texts(tiny['manifest'])
    assert any(t.startswith(tuple(p for language in T.NOISE_PREFIXES.values() for p in language)) for t in texts)                                   # the vocabulary hears it too
    stream.close()


def test_the_prompts_of_a_record_vary_across_the_draws_and_the_caption_drops(tiny):
    stream = stream_of(tiny, pool=12, rotate=1, batch_size=6)
    texts, scenes = set(), []
    builder = stream.builder
    entry = stream.build(0)
    for seed in range(40):
        rng = np.random.default_rng(seed)
        item = builder.item(entry, rng, variant=int(rng.integers(0, 1 << 20)))
        texts.add(tuple(item['ids'].tolist()))
    assert len(texts) >= 2                                                                                           # several phrasings of one command reach the model
    first = builder.item(entry, None, 0)
    assert torch.equal(first['ids'], builder.item(entry, None, 0)['ids']) and torch.equal(first['ids'], builder.item(entry, None, len(entry['record']['prompts']))['ids'])   # a variant is taken modulo
    stream.close()


def test_the_validation_set_is_fixed_and_made_from_the_validation_photos_only(tiny):
    stream = stream_of(tiny)
    validation = stream.validation(5)
    again = stream_of(tiny).validation(5)
    assert len(validation) == len(again) == 5 and all(same(validation[i], again[i]) for i in range(5))
    assert len(stream.validation(0)) == len(stream.val)
    sources = [r['source'] for r in sorted(stream.val, key=lambda r: (r['source'], json.dumps(r['program'], sort_keys=True)))]
    assert set(sources) == {r['source'] for r in stream.val}


def test_an_engine_that_is_not_the_manifests_is_refused_and_a_missing_photo_is_said(tiny, tmp_path):
    other = S.Builder(tiny['cfg'], tiny['tokenizer'], tiny['builder'].hasher, tiny['builder'].vhasher, tiny['builder'].codec, tiny['builder'].radio, (64, 64), 'cpu', 'imagemagick')
    with pytest.raises(ValueError, match="engine 'lab'"):
        S.SftStream(tiny['manifest'], other)
    stream = stream_of(tiny, photos=tmp_path / 'nowhere')
    with pytest.raises(FileNotFoundError):
        stream.build(0)


@pytest.mark.skipif(shutil.which('convert') is None, reason='ImageMagick is not installed')
def test_the_imagemagick_manifest_keeps_the_programs_it_has_a_command_for_and_makes_their_pictures(tiny, tmp_path):
    manifest = tmp_path / 'im.jsonl'
    S.make_manifest(tiny['photos'], manifest, 'sft', per_source=6, seed=2, engine='imagemagick', log=lambda line: None)
    header, records = S.read_manifest(manifest)
    assert header['engine'] == 'imagemagick' and records
    for record in records:
        T.imagemagick_command(T.Program.from_dict(record['program']), 'x', 'y')                                      # none raises: the others are left out
    builder = S.Builder(tiny['cfg'], tiny['tokenizer'], tiny['builder'].hasher, tiny['builder'].vhasher, tiny['builder'].codec, tiny['builder'].radio, (64, 64), 'cpu', 'imagemagick')
    stream = S.SftStream(manifest, builder, 0.2, 6, 2, 3, 1, tiny['photos'], log=None)
    graded = [r for r in stream.train if not T.Program.from_dict(r['program']).identity]
    assert graded
    entry = stream.builder.entry(graded[0], stream.builder.source(stream.path_of(graded[0]['source']), graded[0]['source']))
    exact = tiny['builder'].entry(graded[0], tiny['builder'].source(stream.path_of(graded[0]['source']), graded[0]['source']))
    assert entry['arrays']['y_img'].shape == exact['arrays']['y_img'].shape == (64, 64, 3)
    assert not np.array_equal(entry['arrays']['y_img'], exact['arrays']['y_img'])                                  # another engine, another picture
    stream.close()


# ------------------------------------------------------------------------------------------------------------------ the vocabulary and the run
def test_a_vocabulary_trained_on_the_prompts_says_a_preset_in_few_tokens(tiny, tmp_path):
    plain = D.train_tokenizer(imgtrain.synthesize_texts(200, 0), 700)
    text = T.PRESET_TEXTS['warm_sunset']['en'][1]
    assert len(tiny['tokenizer'].encode(text).ids) < len(plain.encode(text).ids)                                     # (700 tokens and 14 photos here; the 100-photo vocabulary halves the mean length)
    assert set(imgtrain.manifest_texts(tiny['manifest'])) >= set(T.PRESET_TEXTS['vivid']['en'])


def test_the_token_tables_of_a_checkpoint_follow_the_strings_of_the_tokens_when_the_vocabulary_changes(tiny):
    old = D.train_tokenizer(imgtrain.synthesize_texts(200, 0), 500)
    new = tiny['tokenizer']
    cfg = tiny['cfg']
    model = build_model(cfg)
    fresh = model.state_dict()
    width = fresh['embedding.weight'].shape[1]
    init = {'tokenizer_json': old.to_str(), 'state': {k: torch.randn(old.get_vocab_size(), fresh[k].shape[1]) for k in imgtrain.VOCAB_TABLES if k in fresh}}
    before = {k: v.clone() for k, v in init['state'].items()}
    imgtrain.remap_vocab(init, new, model)
    ov, nv = old.get_vocab(), new.get_vocab()
    shared = [t for t in nv if t in ov]
    assert len(shared) > 100 and len(nv) > len(ov) // 2
    for key, table in init['state'].items():
        assert table.shape == fresh[key].shape == (len(nv), width)
        assert all(torch.equal(table[nv[t]], before[key][ov[t]]) for t in shared)
        assert all(torch.equal(table[i], fresh[key][i]) for t, i in nv.items() if t not in ov)
    again = {'tokenizer_json': new.to_str(), 'state': {'embedding.weight': fresh['embedding.weight'].clone() + 1}}
    imgtrain.remap_vocab(again, new, model)
    assert torch.equal(again['state']['embedding.weight'], fresh['embedding.weight'] + 1)                         # the same vocabulary: untouched


def test_the_train_section_names_the_manifest_and_the_size_of_the_pool(tmp_path):
    data = yaml.safe_load(TOY.read_text())
    data['train'].update({'manifest': 'runs/sft/manifest.jsonl', 'photos': 'photos', 'pool': 50, 'rotate': 5})
    config = tmp_path / 'c.yaml'
    config.write_text(yaml.safe_dump(data))
    section = train_section(config)
    assert (section['manifest'], section['pool'], section['rotate']) == ('runs/sft/manifest.jsonl', 50, 5)
    args = imgtrain.parse_args(['--config', str(config), '--tokenizer', 'tok.json'])
    assert str(args.manifest) == 'runs/sft/manifest.jsonl' and args.pool == 50 and args.cache is None and args.mode == 'train'          # a manifest replaces the cache
    assert imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--pool', '8']).pool == 8
    assert section['random_crop'] is True and imgtrain.parse_args(['--config', str(config), '--tokenizer', 't']).random_crop is True                  # a random crop is the default
    assert imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--no-random-crop']).random_crop is False
    assert (section['source_jitter'], section['prompt_noise']) == (0.5, 0.3) and imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--source-jitter', '0']).source_jitter == 0
    for key, value in (('pool', 0), ('rotate', -1), ('manifest', 3), ('random_crop', 'yes'), ('source_jitter', 1.5), ('prompt_noise', -0.1), ('prompt_noise', True)):
        broken = yaml.safe_load(TOY.read_text())
        broken['train'][key] = value
        config.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError, match=key):
            train_section(config)
    with pytest.raises(SystemExit):
        imgtrain.parse_args(['--config', str(TOY), '--make-manifest', 'photos'])                                     # it needs --out


def test_training_from_a_manifest_runs_validates_and_keeps_no_pairs(tiny, tmp_path):
    out = tmp_path / 'run'
    imgtrain.main(['--config', str(TOY), '--manifest', str(tiny['manifest']), '--tokenizer', str(tiny['base'] / 'tok.json'), '--out', str(out), '--device', 'cpu', '--steps', '6',
                   '--warmup', '1', '--eval-every', '3', '--log-every', '1', '--batch-size', '4', '--pool', '12', '--rotate', '3', '--validation-fraction', '0.2',
                   '--eval-examples', '4', '--stage', 'sft'])
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['meta']['stage'] == 'sft' and payload['meta']['grid'] == [4, 4] and payload['step'] == 6 and payload['best_loss'] is not None
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ['args.json', 'best.pt', 'config.json', 'history.jsonl', 'last.pt', 'metrics.json', 'tokenizer.json', 'train.log']
    lines = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines()]
    assert [e['step'] for e in lines if e['event'] == 'validation'] == [0, 3, 6] and all(np.isfinite(e['loss']) for e in lines if e['event'] == 'train')
    assert not list(tmp_path.rglob('*.npz'))                                                                          # no pair of the dataset is stored anywhere
