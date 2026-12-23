"""The teacher of v0id-img: exact programs, protected components, texts, the pairs on disk."""
import json
import shutil

import numpy as np
import pytest

from training import imgprompt as P
from training import imgteacher as T


@pytest.fixture(scope='module')
def image():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:40, 0:56]
    base = np.stack([0.2 + 0.6 * x / 56, 0.3 + 0.5 * y / 40, 0.5 + 0.3 * np.sin(x / 7.0)], -1)
    return np.clip(base + rng.normal(0, 0.01, base.shape), 0, 1)


def lab(image):
    return P.srgb_to_lab(image)


def test_lab_round_trip():
    rng = np.random.default_rng(0)
    rgb = rng.random((20, 20, 3))
    np.testing.assert_allclose(T.lab_to_srgb(P.srgb_to_lab(rgb)), rgb, atol=1e-6)


def test_identity_returns_the_source(image):
    np.testing.assert_array_equal(T.execute(T.Program(), image), image)


def test_protected_brightness_keeps_lightness(image):
    program = T.Program(presets=['dramatic'], exclude=['brightness'])
    out = T.execute(program, image)
    # lightness is that of the source up to the quantization of the round trip through the gamut
    np.testing.assert_allclose(lab(out)[..., 0], lab(image)[..., 0], atol=0.5)
    assert np.abs(lab(out)[..., 1:] - lab(image)[..., 1:]).mean() > 0.3            # the colour part of the preset still acts


def test_protected_color_keeps_chroma(image):
    out = T.execute(T.Program(presets=['warm_sunset'], exclude=['color']), image)
    # equal up to the clipping into the gamut (a new lightness with the old chroma may leave sRGB at the most saturated pixels)
    assert np.percentile(np.abs(lab(out)[..., 1:] - lab(image)[..., 1:]), 99) < 0.5
    assert np.abs(lab(out)[..., 0] - lab(image)[..., 0]).mean() > 0.3


def test_protected_vignette_is_not_applied_at_all(image):
    program = T.Program(presets=['warm_sunset'])
    without = T.execute(T.Program(presets=['warm_sunset'], exclude=['vignette']), image)
    with_ = T.execute(program, image)
    assert not np.allclose(without, with_)
    corner, centre = (slice(0, 4), slice(0, 4)), (slice(18, 22), slice(26, 30))
    assert lab(with_)[corner][..., 0].mean() < lab(without)[corner][..., 0].mean() - 1.0          # darker corners only with the vignette
    np.testing.assert_allclose(lab(with_)[centre][..., 0], lab(without)[centre][..., 0], atol=0.6)


def test_negation_changes_the_target_for_the_same_command(image):
    base = T.Program(presets=['teal_orange'], ops=[T.Op('exposure', 0.5)])
    a = T.execute(base, image)
    b = T.execute(T.Program(presets=['teal_orange'], ops=[T.Op('exposure', 0.5)], exclude=['brightness']), image)
    assert T.render(base)['edit'] == T.render(T.Program(presets=['teal_orange'], ops=[T.Op('exposure', 0.5)], exclude=['brightness']))['edit']
    assert not np.allclose(a, b, atol=1e-3)


def test_strength_mixes_in_lab(image):
    ops = [T.Op('contrast', 0.2), T.Op('warmth', 0.2)]                              # mild: the result stays inside the gamut
    full = T.Program(ops=ops)
    half = T.Program(ops=ops, strength=0.5)
    zero = T.Program(ops=ops, strength=0.0)
    np.testing.assert_allclose(T.execute(zero, image), image, atol=1e-6)
    lab_full, lab_half, lab_x = lab(T.execute(full, image)), lab(T.execute(half, image)), lab(image)
    np.testing.assert_allclose(lab_half, lab_x + 0.5 * (lab_full - lab_x), atol=0.3)


def test_blend_weights(image):
    a, b = T.Program(presets=['vivid']), T.Program(presets=['cool_matte'])
    first = T.execute(T.Program(presets=['vivid', 'cool_matte'], blend=0.0), image)
    last = T.execute(T.Program(presets=['vivid', 'cool_matte'], blend=1.0), image)
    np.testing.assert_allclose(first, T.execute(a, image), atol=1e-6)
    np.testing.assert_allclose(last, T.execute(b, image), atol=1e-6)


def test_exact_and_deterministic_but_grain_follows_the_seed(image):
    p = T.Program(presets=['film_fade'], seed=5)
    np.testing.assert_array_equal(T.execute(p, image), T.execute(p, image))
    assert not np.allclose(T.execute(p, image), T.execute(T.Program(presets=['film_fade'], seed=6), image))


def test_hex_colour_moves_chroma_toward_it(image):
    out = T.execute(T.Program(ops=[T.Op('color_toward', 0.6, '#ff0000')]), image)
    assert lab(out)[..., 1].mean() > lab(image)[..., 1].mean() + 5                    # redder: a goes up
    with pytest.raises(ValueError):
        T.hex_to_rgb('#fff')


def test_every_op_runs_and_stays_in_gamut(image):
    for name, (fn, component, key, (lo, hi)) in T.OPS.items():
        out = T.execute(T.Program(ops=[T.Op(name, (lo + hi) / 2, '#336699' if name == 'color_toward' else None)]), image)
        assert out.shape == image.shape and out.min() >= 0 and out.max() <= 1 and np.isfinite(out).all(), name
        assert component in T.COMPONENTS


def test_texts_follow_the_program():
    p = T.Program(presets=['warm_sunset'], ops=[T.Op('exposure', 0.5)], exclude=['color'], strength=0.6)
    assert T.render(p, 'en') == {'edit': 'apply warm_sunset, then exposure +0.5', 'not': 'do not change the colors', 'note': 'strength 60%'}
    assert T.render(p, 'ru')['edit'] == 'примени warm_sunset, затем экспозиция +0.5' and T.render(p, 'ru')['not'] == 'не менять цвета'
    assert T.render(T.Program())['edit'] in T.LANGS['en']['identity'] and T.render(T.Program(), 'ru', 1)['edit'] == 'оставь как есть'
    assert T.render(T.Program(presets=['vivid', 'cool_matte'], blend=0.3))['edit'] == 'mix vivid and cool_matte with weight 0.30'
    assert T.render(T.Program(ops=[T.Op('color_toward', 0.4, '#ff8800')]))['edit'] == 'tint towards #ff8800 by 0.40'
    assert T.render(T.Program(presets=['vivid']))['not'] == '' and T.render(T.Program(presets=['vivid']))['note'] == ''


def test_random_programs_execute_and_round_trip(image):
    rng = np.random.default_rng(1)
    kinds = set()
    for _ in range(40):
        p = T.random_program(rng)
        kinds.add('identity' if p.identity else 'blend' if len(p.presets) == 2 else 'preset' if p.presets else 'ops')
        out = T.execute(p, image)
        assert out.shape == image.shape and np.isfinite(out).all()
        assert T.Program.from_dict(json.loads(json.dumps(p.to_dict()))) == p
        assert set(p.exclude) <= {'brightness', 'color'} and 0 < p.strength <= 1
    assert kinds == {'identity', 'blend', 'preset', 'ops'}


def test_pair_is_written_losslessly_with_a_manifest(tmp_path, image):
    from PIL import Image
    program = T.Program(presets=['vivid'], exclude=['brightness'])
    record = T.write_pair(tmp_path, 'a0', image, program, 'en')
    x, y = np.array(Image.open(tmp_path / 'a0_x.png')), np.array(Image.open(tmp_path / 'a0_y.png'))
    assert x.dtype == np.uint8 and x.shape == (40, 56, 3)
    np.testing.assert_array_equal(x, np.rint(image * 255).astype(np.uint8))
    np.testing.assert_array_equal(y, np.rint(T.execute(program, image) * 255).astype(np.uint8))
    line = json.loads((tmp_path / 'manifest.jsonl').read_text().splitlines()[0])
    assert line == json.loads(json.dumps(record)) and line['teacher'] == T.VERSION and line['fields']['not'] == 'do not change the brightness'


@pytest.mark.skipif(shutil.which('convert') is None, reason='needs ImageMagick')
def test_imagemagick_executes_its_subset(tmp_path, image):
    from PIL import Image
    Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(tmp_path / 'x.png')
    program = T.Program(ops=[T.Op('saturation', 0.5), T.Op('contrast', 0.3)])
    T.run_imagemagick(program, tmp_path / 'x.png', tmp_path / 'y.png')
    y = np.array(Image.open(tmp_path / 'y.png')).astype(float) / 255
    assert y.shape == image.shape and not np.allclose(y, image, atol=0.01)
    assert lab(y)[..., 1:].std() > lab(image)[..., 1:].std()                          # more saturated
    with pytest.raises(ValueError):
        T.imagemagick_command(T.Program(ops=[T.Op('grain', 0.5)]), 'a.png', 'b.png')
