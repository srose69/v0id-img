"""The sft data without pairs on disk: the prompts of the presets, the pool in memory that slides over the records of a dataset, and that all of it is a function of the dataset and
the seed."""
import json
import re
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
from training import imgdataset as DS
from training import imgsft as S
from training import imgprompt as P
from training import imgteacher as T
from training import imgtrain
from training.imgcodec import make_codec, make_radio
from .conftest import ROOT

TOY = ROOT / 'configs/v0id-img-test.yaml'


# ------------------------------------------------------------------------------------------------------------------ the texts of the presets
def test_every_preset_has_phrases_that_say_what_it_is_not_the_numbers():
    files = {p.name[:-len('_lab_phrases.txt')] for p in T.DEFAULT_PRESETS.glob('*_lab_phrases.txt')}
    assert {p.name for p in T.REGISTRY.values()} == files and len(files) >= 28 and all(p.backend == 'lab' for p in T.REGISTRY.values())
    cyrillic = lambda t: any('а' <= c <= 'я' or c == 'ё' for c in t.lower())
    for preset in T.REGISTRY.values():
        assert list(preset.phrases) == ['en', 'ru', 'es', 'de', 'fr']
        for lang, phrasings in preset.phrases.items():
            assert len(phrasings) >= 3                                                                              # the short name and at least two more
            assert len(set(phrasings)) == len(phrasings)                                                            # the phrasings differ
            assert all(t and not re.search(r'\d[.,]\d|%|[+-]\d', t) for t in phrasings)                              # a look is not described by its parameters (a decade is a name, not a number)
            assert all(cyrillic(t) == (lang == 'ru') for t in phrasings)


def test_a_program_is_said_in_several_ways_in_the_language_of_each_way():
    vivid = T.preset_of('vivid').phrases
    alone = T.variants(T.Program(presets=['vivid']))
    assert [v['edit'] for v in alone] == [t for texts in vivid.values() for t in texts]                              # every phrase of the preset, language after language
    assert [v['lang'] for v in alone] == [lang for lang, texts in vivid.items() for _ in texts] and {v['not'] for v in alone} == {v['note'] for v in alone} == {''}
    protected = T.variants(T.Program(presets=['vivid'], exclude=['color']))
    assert {v['lang'] for v in protected} == {'en', 'ru'} and len(protected) == len(vivid['en']) + len(vivid['ru'])       # a negation is said only in the languages that have the words for it
    assert len(T.variants(T.Program())) == 4 and {v['lang'] for v in T.variants(T.Program())} == {'en', 'ru'}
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
        assert 2 <= len(said) <= 40 and all(v['edit'] for v in said)


# ------------------------------------------------------------------------------------------------------------------ the dataset
def make_photos(folder, count=14, seed=0, names=None):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        y, x = np.mgrid[0:80, 0:96] / 96.0
        channels = [0.5 + 0.4 * np.sin(2 * np.pi * (rng.uniform(0.5, 2) * x + rng.uniform(0.5, 2) * y) + rng.uniform(0, 6)) for _ in range(3)]
        Image.fromarray((np.clip(np.stack(channels, -1), 0, 1) * 255).astype(np.uint8)).save(folder / (names[i] if names else f'p{i:02d}.png'))
    return folder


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


def test_a_stream_takes_the_split_of_a_record(tiny):
    stream = stream_of(tiny)
    header, records, _ = DS.read(tiny['dataset'])
    assert {r['source'] for r in stream.val} == {r['source'] for r in records if r['split'] == 'val'} and stream.val
    assert {r['source'] for r in stream.train}.isdisjoint({r['source'] for r in stream.val})


def test_a_stream_pretrains_too_the_base_dataset_is_the_identity_with_four_phrasings(tiny, tmp_path):
    dataset = tmp_path / 'base'
    DS.build(tiny['photos'], dataset, stage='base', validation_fraction=0.2, log=lambda line: None)
    out = tmp_path / 'run'
    imgtrain.main(['--config', str(TOY), '--dataset', str(dataset), '--tokenizer', str(tiny['base'] / 'tok.json'), '--out', str(out), '--device', 'cpu', '--steps', '4',
                   '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '3', '--pool', '8', '--rotate', '1', '--eval-examples', '0', '--stage', 'base'])
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['stage'] == 'base' and payload['meta']['stage'] == 'base' and payload['step'] == 4
    stream = S.SftStream(dataset, tiny['builder'], pool=8, rotate=1, batch_size=3, seed=1, log=None)
    batch = stream.batch(0)
    assert float((batch['z_x'] - batch['z_y']).abs().max()) < 0.05                                                      # the target is the source (quantized to 8 bits before it is encoded)
    assert all(T.Program.from_dict(r['program']).identity and len(r['prompts']) == 4 for r in stream.train + stream.val) and not list(tmp_path.rglob('*.npz'))
    stream.close()


def test_the_photos_of_a_dataset_are_checked_against_their_hash(tiny):
    sha, path = next(iter(DS.photos_of(tiny['dataset'].parent).items()))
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
    """Fourteen small photos, the dataset of them, a vocabulary trained on its prompts, and the builder of the toy model on the CPU."""
    base = tmp_path_factory.mktemp('sft')
    photos = make_photos(base / 'photos')
    dataset = base / 'ds'
    DS.build(photos, dataset, stage='sft', per_source=4, seed=1, validation_fraction=0.2, log=lambda line: None)
    imgtrain.main(['--config', str(TOY), '--build-tokenizer', '--dataset', str(dataset), '--tokenizer', str(base / 'tok.json'), '--synthetic', '200', '--vocab-size', '700'])
    tokenizer = Tokenizer.from_file(str(base / 'tok.json'))
    cfg = load_config(TOY, vocab_size=tokenizer.get_vocab_size())
    hasher, vhasher = P.BankHasher(tokenizer, cfg.bank), P.VGramHasher(tokenizer, cfg.vbank) if cfg.vbank is not None else None
    builder = S.Builder(cfg, tokenizer, hasher, vhasher, make_codec(cfg), make_radio(cfg), (64, 64), 'cpu', empty_scene=0.5)
    return {'base': base, 'photos': photos, 'dataset': DS.locate(dataset), 'tokenizer': tokenizer, 'cfg': cfg, 'builder': builder}


def stream_of(tiny, **kw):
    options = dict(pool=6, rotate=2, batch_size=3, seed=1, lookahead=4, log=None)
    options.update(kw)
    return S.SftStream(tiny['dataset'], tiny['builder'], **options)


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_first_pool_is_cached_and_a_run_with_the_same_key_reads_it(tiny, tmp_path, monkeypatch):
    first = stream_of(tiny, cache=tmp_path, source_jitter=0.5)
    first.start()
    first.entries(0, list(range(first.pool + first.lookahead)))                       # the whole first pool, before a step lets the first of it go
    made = [first.batch(step) for step in range(3)]
    first.close()
    files = sorted(first.cache.glob('*.npz'))
    assert len(files) == first.pool + first.lookahead and first.from_cache == 0 and not list(first.cache.glob('*.tmp*'))
    monkeypatch.setattr(tiny['builder'], 'source', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the pool was made again')))
    again = stream_of(tiny, cache=tmp_path, source_jitter=0.5)
    try:
        assert all(same(a, again.batch(step)) for step, a in enumerate(made)) and again.cache == first.cache and again.from_cache > 0         # the same batches, none of it made
    finally:
        again.close()
    for other in (dict(seed=2), dict(source_jitter=0.25), dict(random_crop=False)):
        assert stream_of(tiny, cache=tmp_path, **{'source_jitter': 0.5, **other}).cache != first.cache                                   # what the pool is a function of is in the key
    monkeypatch.undo()
    files[2].write_bytes(b'not an archive')                                                                                              # a file that is not whole is made again
    repaired = stream_of(tiny, cache=tmp_path, source_jitter=0.5)
    try:
        repaired.start()
        repaired.entries(0, list(range(repaired.pool + repaired.lookahead)))
        assert repaired.load(2) is not None and repaired.from_cache == repaired.pool + repaired.lookahead - 1
        assert all(same(a, repaired.batch(step)) for step, a in enumerate(made))
    finally:
        repaired.close()


def test_the_target_of_an_identity_record_is_the_latents_of_its_source_not_another_pass_of_the_encoder(tiny):
    builder = tiny['builder']
    stream = stream_of(tiny)
    record = next(r for r in stream.train if r['program']['presets'] == [] and r['program']['ops'] == [])
    source = builder.source(stream.path_of(record['source']), record['source'])
    calls = []
    original = builder.codec.encode
    builder.codec.encode = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    try:
        entry = builder.entry(record, source)
    finally:
        builder.codec.encode = original
    assert not calls and np.array_equal(entry['arrays']['z_y'], entry['arrays']['z_x'])                                          # the encoder was not asked again
    y = torch.from_numpy(entry['arrays']['y_img']).permute(2, 0, 1)[None].float() / 255.0
    np.testing.assert_allclose(entry['arrays']['z_y'], original(y * 2 - 1)[0][0].half().numpy(), atol=2e-3)                          # and it is what the encoder gives for it
    other = next(r for r in stream.train if r['program']['presets'])
    assert not np.array_equal(builder.entry(other, builder.source(stream.path_of(other['source']), other['source']))['arrays']['z_y'], source['z_x'])


def test_the_batches_are_the_same_for_any_number_of_threads_that_make_the_records(tiny):
    one, many = stream_of(tiny, workers=1, source_jitter=0.5), stream_of(tiny, workers=4, source_jitter=0.5)
    try:
        for step in (0, 1, 2, 3):
            assert same(one.batch(step), many.batch(step))                                                                       # a record is a function of its position alone
        assert len(many._threads) == 4 and len({t.ident for t in many._threads}) == 4
    finally:
        one.close(), many.close()
    assert not any(t.is_alive() for t in many._threads)                                                                          # closing stops all of them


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
    warm = T.preset_of('warm_sunset').phrases
    texts = [(lang, t) for lang, said in warm.items() for t in said] + [('en', 'leave it as it is'), ('en', 'mix warm_sunset and cool_matte with weight 0.70, then exposure +0.5')]
    for lang, text in texts:
        seen = set()
        for seed in range(300):
            out = T.say_differently(text, np.random.default_rng(seed), lang)
            core = out.lower().rstrip('.!')
            for prefix in T.NOISE_PREFIXES.get(lang, []):
                core = core[len(prefix):] if core.startswith(prefix) else core
            assert core == text.lower().rstrip('.!') and out == T.say_differently(text, np.random.default_rng(seed), lang)
            seen.add(out)
        assert len(seen) >= (10 if lang in T.NOISE_PREFIXES else 4)                                              # the openings, the case and the ending; without openings the case and the ending
    english = {T.say_differently('vivid colours', np.random.default_rng(s), 'en') for s in range(200)}
    russian = {T.say_differently('яркие сочные цвета', np.random.default_rng(s), 'ru') for s in range(200)}
    german = {T.say_differently('lebendige Farben', np.random.default_rng(s), 'de') for s in range(200)}
    assert any(o.startswith(('please', 'Please', 'can you', 'i want', 'just', 'make it:', 'hey,')) for o in english)
    assert any(o.lower().startswith(tuple(T.NOISE_PREFIXES['ru'])) for o in russian) and not any(o.lower().startswith(tuple(T.NOISE_PREFIXES['en'])) for o in russian)
    assert all(o.lower().rstrip('.!') == 'lebendige farben' for o in german)                                    # a language without openings changes only the case and the ending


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
    noisy = S.Builder(tiny['cfg'], tiny['tokenizer'], builder.hasher, builder.vhasher, builder.codec, builder.radio, (64, 64), 'cpu', 0.0, prompt_noise=1.0)
    quiet = S.Builder(tiny['cfg'], tiny['tokenizer'], builder.hasher, builder.vhasher, builder.codec, builder.radio, (64, 64), 'cpu', 0.0, prompt_noise=0.0)
    stream = stream_of(tiny)
    entry = stream.build(0)
    plain = quiet.item(entry, np.random.default_rng(1), 0)
    assert torch.equal(noisy.item(entry, None, 0)['ids'], plain['ids']) and torch.equal(quiet.item(entry, np.random.default_rng(9), 0)['ids'], plain['ids'])
    assert sum(not torch.equal(noisy.item(entry, np.random.default_rng(s), 0)['ids'], plain['ids']) for s in range(30)) >= 15                       # most draws type it differently
    assert torch.equal(noisy.item(entry, np.random.default_rng(4), 0)['ids'], noisy.item(entry, np.random.default_rng(4), 0)['ids'])            # and the same draw the same way
    texts = imgtrain.dataset_texts(tiny['dataset'])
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


def test_a_dataset_without_its_photos_is_refused_and_a_dataset_runs_from_wherever_it_is_put(tiny, tmp_path):
    moved = tmp_path / 'moved'
    shutil.copytree(tiny['dataset'].parent, moved)
    stream = S.SftStream(moved, tiny['builder'], pool=6, rotate=2, batch_size=3, seed=1, lookahead=4, log=None)         # nothing in the file names the place it was made at
    assert stream.path_of(stream.train[0]['source']).parent == moved / DS.DATA
    shutil.rmtree(moved / DS.DATA)
    with pytest.raises(FileNotFoundError, match='photos of the dataset'):
        S.SftStream(moved, tiny['builder'], pool=6, rotate=2, batch_size=3, seed=1, log=None)


# ------------------------------------------------------------------------------------------------------------------ the vocabulary and the run
def test_a_vocabulary_trained_on_the_prompts_says_a_preset_in_few_tokens(tiny, tmp_path):
    plain = D.train_tokenizer(imgtrain.synthesize_texts(200, 0), 700)
    text = T.preset_of('warm_sunset').phrases['en'][1]
    assert len(tiny['tokenizer'].encode(text).ids) < len(plain.encode(text).ids)                                     # (700 tokens and 14 photos here; the 100-photo vocabulary halves the mean length)
    said = {text for record in DS.read(tiny['dataset'])[1] for prompt in record['prompts'] for key, text in prompt.items() if text and key != 'lang'}
    assert said and set(imgtrain.dataset_texts(tiny['dataset'])) >= said                                                                              # every text of the prompts is in the corpus of the vocabulary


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


def test_the_train_section_names_the_dataset_the_presets_and_the_size_of_the_pool(tmp_path):
    data = yaml.safe_load(TOY.read_text())
    data['train'].update({'dataset': 'runs/sft/dataset', 'presets': ['presets', 'presets/imagemagick'], 'pool': 50, 'rotate': 5})
    config = tmp_path / 'c.yaml'
    config.write_text(yaml.safe_dump(data))
    section = train_section(config)
    assert (section['dataset'], section['pool'], section['rotate']) == ('runs/sft/dataset', 50, 5)
    args = imgtrain.parse_args(['--config', str(config), '--tokenizer', 'tok.json'])
    assert str(args.dataset) == 'runs/sft/dataset' and args.pool == 50 and args.mode == 'train'
    assert [str(f) for f in args.presets] == ['presets', 'presets/imagemagick']
    assert [str(f) for f in imgtrain.parse_args(['--config', str(config), '--tokenizer', 'tok.json', '--presets', 'mine']).presets] == ['mine']
    assert imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--pool', '8']).pool == 8
    assert section['random_crop'] is True and imgtrain.parse_args(['--config', str(config), '--tokenizer', 't']).random_crop is True                  # a random crop is the default
    assert imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--no-random-crop']).random_crop is False
    assert (section['source_jitter'], section['prompt_noise']) == (0.5, 0.3) and imgtrain.parse_args(['--config', str(config), '--tokenizer', 't', '--source-jitter', '0']).source_jitter == 0
    for key, value in (('pool', 0), ('rotate', -1), ('dataset', 3), ('presets', 3), ('presets', []), ('random_crop', 'yes'), ('source_jitter', 1.5), ('prompt_noise', -0.1), ('prompt_noise', True)):
        broken = yaml.safe_load(TOY.read_text())
        broken['train'][key] = value
        config.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError, match=key):
            train_section(config)
    with pytest.raises(SystemExit):
        imgtrain.parse_args(['--config', str(TOY), '--make-dataset', 'photos'])                                      # it needs --out
    for gone in ('--make-manifest', '--split-val', '--manifest', '--photos', '--engine'):
        with pytest.raises(SystemExit):
            imgtrain.parse_args(['--config', str(TOY), gone, 'x'])


def test_training_from_a_dataset_runs_validates_and_keeps_no_pairs(tiny, tmp_path):
    out = tmp_path / 'run'
    imgtrain.main(['--config', str(TOY), '--dataset', str(tiny['dataset'].parent), '--tokenizer', str(tiny['base'] / 'tok.json'), '--out', str(out), '--device', 'cpu', '--steps', '6',
                   '--warmup', '1', '--eval-every', '3', '--log-every', '1', '--batch-size', '4', '--pool', '12', '--rotate', '3', '--validation-fraction', '0.2',
                   '--eval-examples', '4', '--stage', 'sft'])
    payload = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    assert payload['meta']['stage'] == 'sft' and payload['meta']['grid'] == [4, 4] and payload['step'] == 6 and payload['best_loss'] is not None
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ['args.json', 'best.pt', 'config.json', 'history.jsonl', 'last.pt', 'metrics.json', 'tokenizer.json', 'train.log']
    lines = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines()]
    assert [e['step'] for e in lines if e['event'] == 'validation'] == [0, 3, 6] and all(np.isfinite(e['loss']) for e in lines if e['event'] == 'train')
    assert not list(tmp_path.rglob('*.npz'))                                                                          # no pair of the dataset is stored anywhere
