"""Presets that are commands: a program of your own (ImageMagick, a LUT through ffmpeg, a script) that makes the target from the source, taught like the built-in presets."""
import json
import shutil
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

from training import imgsft as S
from training import imgteacher as T
from .test_img_sft import make_photos

SCRIPT = '''import sys
from PIL import Image, ImageOps
Image.open(sys.argv[1]).convert("RGB").point(lambda v: 255 - v).save(sys.argv[2])
'''                                                                                         # a preset that inverts the picture


@pytest.fixture
def invert(tmp_path):
    script = tmp_path / 'invert.py'
    script.write_text(SCRIPT)
    spec = {'negative': {'command': f'{sys.executable} {script} {{src}} {{dst}}', 'en': ['negative film', 'invert the colours'], 'ru': ['негатив'], 'short': {'en': 'a negative'}}}
    yield spec
    T.unregister_commands()


def picture(seed=0, size=(40, 56)):
    rng = np.random.default_rng(seed)
    return np.rint(rng.random((*size, 3)) * 255) / 255


def test_a_command_makes_the_target(invert):
    T.register_commands(invert)
    x = picture()
    y = T.execute(T.Program(presets=['negative']), x)
    assert y.shape == x.shape and np.abs(y - (1 - x)).max() < 0.02                           # through Lab and back: the inverse of the picture up to the rounding
    half = T.execute(T.Program(presets=['negative'], strength=0.5), x)
    lab = T.srgb_to_lab
    assert np.abs(lab(half) - (lab(x) + 0.5 * (lab(y) - lab(x)))).max() < 0.5               # strength mixes it into the source in Lab, as for any preset


def test_a_protected_component_is_restored_after_a_command(invert, tmp_path):
    script = tmp_path / 'flat.py'
    script.write_text('import sys\nfrom PIL import Image\nImage.open(sys.argv[1]).convert("RGB").point(lambda v: int(0.5 * v + 64)).save(sys.argv[2])\n')      # less contrast, less colour
    T.register_commands({'flat': {'command': f'{sys.executable} {script} {{src}} {{dst}}', 'en': ['flat', 'low contrast'], 'ru': ['плоский']}})
    x = picture(1)
    plain, kept = T.execute(T.Program(presets=['flat']), x), T.execute(T.Program(presets=['flat'], exclude=['brightness']), x)
    lab_x, lab_plain, lab_kept = T.srgb_to_lab(x), T.srgb_to_lab(plain), T.srgb_to_lab(kept)
    assert np.abs(lab_plain[..., 0] - lab_x[..., 0]).mean() > 5                             # the command changes the brightness
    assert np.abs(lab_kept[..., 0] - lab_x[..., 0]).max() < 0.5                             # and it is put back when the command says not to
    assert np.abs(lab_kept[..., 1:] - lab_plain[..., 1:]).max() < 0.5                       # the colour of the command stays


def test_a_command_blends_and_chains_with_the_built_in_presets(invert):
    T.register_commands(invert)
    x = picture(2)
    lab = T.srgb_to_lab
    blend = T.execute(T.Program(presets=['negative', 'bright_airy'], blend=0.5), x)
    both = [T.execute(T.Program(presets=[name]), x) for name in ('negative', 'bright_airy')]
    assert np.abs(lab(blend) - 0.5 * (lab(both[0]) + lab(both[1]))).mean() < 1.0            # the blend of two is done in Lab (up to the clipping of the pictures)
    with_ops = T.execute(T.Program(presets=['negative'], ops=[T.Op('exposure', 0.5)]), x)
    assert with_ops.mean() > both[0].mean()                                                  # the operations go after the command
    chain = T.execute(T.Program(presets=['negative', 'negative', 'negative']), x)            # three or more presets are applied one after another (two are a blend)
    assert np.abs(chain - (1 - x)).max() < 0.05                                              # three inversions are one


def test_the_texts_and_the_sampling_know_the_preset(invert):
    T.register_commands(invert)
    program = T.Program(presets=['negative'])
    assert [p['edit'] for p in T.variants(program)] == ['negative film', 'invert the colours', 'негатив']
    with_ops = T.variants(T.Program(presets=['negative'], ops=[T.Op('exposure', 0.5)]))
    assert with_ops[0]['edit'].startswith('negative film, then exposure')
    rng = np.random.default_rng(0)
    seen = {name for _ in range(400) for name in T.random_program(rng).presets}
    assert 'negative' in seen and T.kind_of(program) == 'preset'
    mix = T.variants(T.Program(presets=['negative', 'vivid'], blend=0.2))
    assert any('a negative with a hint of vivid colours' == p['edit'] for p in mix)         # the short name is used in the natural phrasing


def test_a_wrong_preset_is_refused(invert, tmp_path):
    command = invert['negative']['command']
    good = {'en': ['a', 'b'], 'ru': ['в']}
    for name, item, message in [('Bad Name', {'command': command, **good}, 'lower case'), ('vivid', {'command': command, **good}, 'lower case'),
                                ('x', {'command': 'echo {src}', **good}, 'command'), ('y', {'command': command, 'en': ['one'], 'ru': ['в']}, 'phrasings'),
                                ('z', {'command': command, 'en': ['a', 'b'], 'ru': []}, 'phrasings')]:
        with pytest.raises(ValueError, match=message):
            T.register_commands({name: item})
    assert not T.command_spec() and 'x' not in T.PRESETS                                       # nothing half-registered


def test_a_command_that_fails_or_resizes_says_so(invert, tmp_path):
    bad = tmp_path / 'resize.py'
    bad.write_text('import sys\nfrom PIL import Image\nImage.open(sys.argv[1]).resize((8, 8)).save(sys.argv[2])\n')
    T.register_commands({'tiny': {'command': f'{sys.executable} {bad} {{src}} {{dst}}', 'en': ['tiny', 'smaller'], 'ru': ['мелкий']},
                         'missing': {'command': 'no-such-program-here {src} {dst}', 'en': ['m', 'n'], 'ru': ['м']},
                         'broken': {'command': f'{sys.executable} -c "import sys; sys.exit(3)" {{src}} {{dst}}', 'en': ['b', 'c'], 'ru': ['б']}})
    x = picture()
    with pytest.raises(ValueError, match='keep the size'):
        T.execute(T.Program(presets=['tiny']), x)
    with pytest.raises(RuntimeError, match='not installed'):
        T.execute(T.Program(presets=['missing']), x)
    with pytest.raises(RuntimeError, match='failed'):
        T.execute(T.Program(presets=['broken']), x)


def test_presets_are_read_from_a_file_and_kept_by_the_manifest(invert, tmp_path):
    path = tmp_path / 'presets.yaml'
    path.write_text(yaml.safe_dump({'presets': invert}))
    assert list(T.load_presets(path)) == ['negative']
    photos = make_photos(tmp_path / 'photos', 6)
    S.make_manifest(photos, tmp_path / 'm.jsonl', 'sft', per_source=8, seed=3, log=lambda line: None)
    header, records = S.read_manifest(tmp_path / 'm.jsonl')
    assert header['commands'] == T.command_spec() and header['commands']['negative']['en'] == ['negative film', 'invert the colours']
    assert any(r['program']['presets'] == ['negative'] for r in records)
    assert 'negative film' in {p['edit'] for r in records for p in r['prompts']}            # its phrasings are in the data, so the vocabulary learns them
    T.unregister_commands()                                                                 # a run from the manifest alone: the file is not there any more
    assert 'negative' not in T.PRESETS
    T.register_commands(header['commands'])
    assert 'negative' in T.PRESETS and T.execute(T.Program(presets=['negative']), picture()).shape == (40, 56, 3)
    assert json.loads((tmp_path / 'm.jsonl').read_text().splitlines()[0])['commands']        # it is in the first line of the file


def test_train_py_takes_the_file_of_presets(invert, tmp_path):
    from training import imgtrain
    from .conftest import ROOT
    path = tmp_path / 'presets.yaml'
    path.write_text(yaml.safe_dump({'presets': invert}))
    photos = make_photos(tmp_path / 'photos', 5)
    imgtrain.main(['--config', str(ROOT / 'configs/v0id-img-test.yaml'), '--make-manifest', str(photos), '--out', str(tmp_path / 'm.jsonl'), '--stage', 'sft',
                   '--per-source', '8', '--presets', str(path)])
    header, records = S.read_manifest(tmp_path / 'm.jsonl')
    assert list(header['commands']) == ['negative'] and any('negative' in r['program']['presets'] for r in records)


def test_the_imagemagick_engine_keeps_the_programs_that_are_commands(invert, tmp_path):
    T.register_commands(invert)
    photos = make_photos(tmp_path / 'photos', 6)
    S.make_manifest(photos, tmp_path / 'm.jsonl', 'sft', per_source=10, seed=1, engine='imagemagick', log=lambda line: None)
    _, records = S.read_manifest(tmp_path / 'm.jsonl')
    names = {n for r in records for n in r['program']['presets']}
    assert 'negative' in names and not names - {'negative'} - {n for n in names if n in T.BUILTIN_PRESETS}
    for r in records:
        program = T.Program.from_dict(r['program'])
        if not T.uses_command(program):
            T.imagemagick_command(program, 'x', 'y')                                         # the others are only those ImageMagick has a command for
    with pytest.raises(ValueError, match='command'):
        T.imagemagick_command(T.Program(presets=['negative']), 'x', 'y')


def test_a_command_gets_a_folder_of_its_own_and_a_timeout(tmp_path):
    script = tmp_path / 'folder.py'
    script.write_text('import shutil, sys, time\nfrom pathlib import Path\nfolder = Path(sys.argv[3])\nassert folder.is_dir() and not any(folder.iterdir())\n(folder / "settings").write_text("x")\n'
                      'time.sleep(float(sys.argv[4]))\nshutil.copy(sys.argv[1], sys.argv[2])\n')
    T.register_commands({'folder': {'command': f'{sys.executable} {script} {{src}} {{dst}} {{tmp}} 0', 'en': ['f', 'g'], 'ru': ['ф']},
                         'slow': {'command': f'{sys.executable} {script} {{src}} {{dst}} {{tmp}} 5', 'timeout': 0.5, 'en': ['s', 't'], 'ru': ['м']}})
    try:
        x = picture()
        for _ in range(2):                                                                   # the folder is empty again at the next call
            assert np.abs(T.execute(T.Program(presets=['folder']), x) - x).max() < 1e-6          # the command copies the picture: it ran, and its folder was empty
        with pytest.raises(RuntimeError, match='took more than 0.5 s'):
            T.execute(T.Program(presets=['slow']), x)
        with pytest.raises(ValueError, match='timeout'):
            T.register_commands({'bad': {'command': 'x {src} {dst}', 'timeout': 0, 'en': ['a', 'b'], 'ru': ['в']}})
    finally:
        T.unregister_commands()


def test_the_check_of_a_command_runs_one_preset_on_one_picture(invert, tmp_path, capsys):
    path = tmp_path / 'presets.yaml'
    path.write_text(yaml.safe_dump({'presets': invert}))
    Image.fromarray((picture() * 255).astype(np.uint8)).save(tmp_path / 'in.png')
    T.main([str(path), 'negative', str(tmp_path / 'in.png'), str(tmp_path / 'out.png')])
    out = np.asarray(Image.open(tmp_path / 'out.png')).astype(float) / 255
    assert out.shape == (40, 56, 3) and 'mean change of L*' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='not in'):
        T.main([str(path), 'nope', str(tmp_path / 'in.png'), str(tmp_path / 'out.png')])


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='ffmpeg is not installed')
def test_a_cube_lut_through_ffmpeg_is_a_preset(tmp_path):
    lines = ['LUT_3D_SIZE 2'] + [f'{1 - r} {1 - g} {1 - b}' for b in (0, 1) for g in (0, 1) for r in (0, 1)]      # the inverting LUT, red varies fastest
    (tmp_path / 'invert.cube').write_text('\n'.join(lines) + '\n')
    T.register_commands({'lut': {'command': f'ffmpeg -y -v error -i {{src}} -vf lut3d=file={tmp_path}/invert.cube {{dst}}', 'en': ['inverted lut', 'negative'], 'ru': ['негатив']}})
    try:
        x = picture(5)
        assert np.abs(T.execute(T.Program(presets=['lut']), x) - (1 - x)).max() < 0.02
    finally:
        T.unregister_commands()


@pytest.mark.skipif(shutil.which('gmic') is None, reason='G\'MIC is not installed')
def test_a_gmic_line_is_a_preset():
    T.register_commands({'soft': {'command': 'gmic {src} -blur 2 -o {dst}', 'en': ['soft', 'blurred'], 'ru': ['мягко']}})
    try:
        x = picture(6, (48, 64))
        y = T.execute(T.Program(presets=['soft']), x)
        assert y.shape == x.shape and np.abs(np.diff(y, axis=1)).mean() < 0.5 * np.abs(np.diff(x, axis=1)).mean()          # the noise of the picture is smoothed
    finally:
        T.unregister_commands()


EXPOSURE_XMP = '''<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:darktable="http://darktable.sf.net/" xmp:Rating="1" darktable:xmp_version="5" darktable:raw_params="0"
 darktable:auto_presets_applied="1" darktable:history_end="1"><darktable:history><rdf:Seq>
<rdf:li darktable:num="0" darktable:operation="exposure" darktable:enabled="1" darktable:modversion="6" darktable:params="00000000000000000000c03f00004842000080c000000000"
 darktable:multi_name="" darktable:multi_priority="0" darktable:blendop_version="11"/>
</rdf:Seq></darktable:history></rdf:Description></rdf:RDF></x:xmpmeta>
'''                                                                                         # exposure +1.5 EV, in the format of darktable 4.6


@pytest.mark.skipif(shutil.which('darktable-cli') is None, reason='darktable-cli is not installed')
def test_a_darktable_style_is_a_preset(tmp_path):
    (tmp_path / 'exposure.xmp').write_text(EXPOSURE_XMP)
    line = 'darktable-cli {src} %s {dst} --core --configdir {tmp}/dt --library :memory:'
    T.register_commands({'dt_up': {'command': line % (tmp_path / 'exposure.xmp'), 'timeout': 180, 'en': ['brighter', 'lift'], 'ru': ['ярче']},
                         'dt_plain': {'command': line.replace('%s ', ''), 'timeout': 180, 'en': ['plain', 'as is'], 'ru': ['как есть']}})
    try:
        x = picture(7, (64, 80)) * 0.5
        up, plain = T.execute(T.Program(presets=['dt_up']), x), T.execute(T.Program(presets=['dt_plain']), x)
        assert up.shape == x.shape and up.mean() > x.mean() + 0.1                          # the style is applied
        assert np.abs(plain - x).max() < 0.02                                              # a picture that is not a raw file comes out as it is without one
    finally:
        T.unregister_commands()


@pytest.mark.skipif(shutil.which('magick') is None and shutil.which('convert') is None, reason='ImageMagick is not installed')
def test_an_imagemagick_line_is_a_preset(tmp_path):
    tool = 'magick' if shutil.which('magick') else 'convert'
    T.register_commands({'dim': {'command': f'{tool} {{src}} -evaluate Multiply 0.5 {{dst}}', 'en': ['dim it', 'darker'], 'ru': ['темнее']}})
    try:
        x = picture(4)
        y = T.execute(T.Program(presets=['dim']), x)
        assert 0.3 < y.mean() / x.mean() < 0.7
    finally:
        T.unregister_commands()
