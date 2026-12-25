"""Presets of your own and the backends: a folder of ``<preset>_<backend>_phrases.txt`` (and ``<preset>_<backend>_command.txt``) makes presets that are sampled, blended and said like the built-in
ones, each known by the hash of what makes its picture."""
import shutil
import sys

import numpy as np
import pytest
from PIL import Image

from training import imgdataset as DS
from training import imgteacher as T
from training import imgtrain
from .conftest import ROOT
from .test_img_sft import make_photos

SCRIPT = '''import sys
from PIL import Image
Image.open(sys.argv[1]).convert("RGB").point(lambda v: 255 - v).save(sys.argv[2])
'''                                                                                         # a preset that inverts the picture
PHRASES = ['a negative', 'negative film', 'invert the colours', '[ru]', 'негатив']                  # the lines of a file of phrases: English, then the section of Russian
SAID = [p for p in PHRASES if p != '[ru]']


def write_preset(folder, name, backend, phrases=PHRASES, command=None):
    """The files of a preset: its phrases, one a line, and its command (a line, and a line ``timeout: N`` if the command has one)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{name}_{backend}_phrases.txt').write_text('# what a person says\n' + '\n'.join(phrases) + '\n', encoding='utf-8')
    if command is not None:
        (folder / f'{name}_{backend}_command.txt').write_text(command + '\n', encoding='utf-8')
    return folder


def script_line(tmp_path, name, body, tail=''):
    script = tmp_path / f'{name}.py'
    script.write_text(body)
    return f'{sys.executable} {script} {{src}} {{dst}}{tail}'


@pytest.fixture
def invert(tmp_path):
    """The built-in presets and ``negative``, a preset of your own that runs a script, known to the teacher."""
    folder = write_preset(tmp_path / 'mine', 'negative', 'script', command=script_line(tmp_path, 'invert', SCRIPT))
    T.use(T.read_presets(T.DEFAULT_PRESETS, folder))
    return folder


def picture(seed=0, size=(40, 56)):
    rng = np.random.default_rng(seed)
    return np.rint(rng.random((*size, 3)) * 255) / 255


def test_a_command_makes_the_target(invert):
    x = picture()
    y = T.execute(T.Program(presets=['negative']), x)
    assert y.shape == x.shape and np.abs(y - (1 - x)).max() < 0.02                           # through Lab and back: the inverse of the picture up to the rounding
    assert np.array_equal(y, T.execute(T.Program(presets=[T.pid('negative', 'script')]), x))      # by its name or by its id
    half = T.execute(T.Program(presets=['negative'], strength=0.5), x)
    lab = T.srgb_to_lab
    assert np.abs(lab(half) - (lab(x) + 0.5 * (lab(y) - lab(x)))).max() < 0.5               # strength mixes it into the source in Lab, as for any preset


def test_a_protected_component_is_restored_after_a_command(tmp_path):
    line = script_line(tmp_path, 'flat', 'import sys\nfrom PIL import Image\nImage.open(sys.argv[1]).convert("RGB").point(lambda v: int(0.5 * v + 64)).save(sys.argv[2])\n')      # less contrast, less colour
    T.use(T.read_presets(write_preset(tmp_path / 'mine', 'flat', 'script', ['flat', 'low contrast', '[ru]', 'плоский'], line)))
    x = picture(1)
    plain, kept = T.execute(T.Program(presets=['flat']), x), T.execute(T.Program(presets=['flat'], exclude=['brightness']), x)
    lab_x, lab_plain, lab_kept = T.srgb_to_lab(x), T.srgb_to_lab(plain), T.srgb_to_lab(kept)
    assert np.abs(lab_plain[..., 0] - lab_x[..., 0]).mean() > 5                             # the command changes the brightness
    assert np.abs(lab_kept[..., 0] - lab_x[..., 0]).max() < 0.5                             # and it is put back when the command says not to
    assert np.abs(lab_kept[..., 1:] - lab_plain[..., 1:]).max() < 0.5                       # the colour of the command stays


def test_a_command_blends_and_chains_with_the_built_in_presets(invert):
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
    program = T.Program(presets=['negative'])
    assert [p['edit'] for p in T.variants(program)] == SAID and [p['lang'] for p in T.variants(program)] == ['en', 'en', 'en', 'ru']
    with_ops = T.variants(T.Program(presets=['negative'], ops=[T.Op('exposure', 0.5)]))
    assert with_ops[0]['edit'].startswith('a negative, then exposure') and with_ops[1]['edit'].startswith('negative film, then exposure') and with_ops[2]['edit'].startswith('негатив, затем')
    rng = np.random.default_rng(0)
    seen = {ref for _ in range(400) for ref in T.random_program(rng).presets}
    assert T.pid('negative', 'script') in seen and T.kind_of(program) == 'preset'
    mix = T.variants(T.Program(presets=['negative', 'vivid'], blend=0.2))
    assert any('a negative with a hint of vivid colours' == p['edit'] for p in mix)         # the first phrase is the short name used in the natural phrasing
    assert T.render(T.Program(presets=[T.pid('negative', 'script')]))['edit'] == 'apply negative'        # the template says the name, not the hash


def test_a_folder_with_one_preset_has_no_blends(tmp_path):
    T.use(T.read_presets(write_preset(tmp_path / 'one', 'negative', 'script', command='cp {src} {dst}')))
    rng = np.random.default_rng(0)
    programs = [T.random_program(rng) for _ in range(300)]
    assert {T.kind_of(p) for p in programs} == {'identity', 'preset', 'preset_ops', 'ops'}
    with pytest.raises(ValueError, match='two presets of different names'):
        T.random_program(rng, 'blend')


def test_the_two_makers_of_a_look_are_never_blended_with_each_other():
    T.use(T.read_presets(T.DEFAULT_PRESETS, T.DEFAULT_PRESETS / 'imagemagick'))
    rng = np.random.default_rng(1)
    makers = {T.preset_of(ref).backend for _ in range(300) for ref in T.random_program(rng, 'blend').presets}
    assert makers == {'lab', 'imagemagick'}
    for _ in range(300):
        names = [T.preset_of(ref).name for ref in T.random_program(rng, 'blend').presets]
        assert len(names) == 2 and names[0] != names[1]


def test_a_wrong_preset_is_refused(tmp_path):
    cases, before = [], dict(T.REGISTRY)

    def case(message, *files):
        folder = tmp_path / f'case{len(cases)}'
        folder.mkdir()
        for name, text in files:
            (folder / name).write_text(text, encoding='utf-8')
        cases.append(folder)
        with pytest.raises(ValueError, match=message):
            T.read_presets(folder)

    good, line = 'one phrase\nanother phrase\n[ru]\nодна фраза\n', 'echo {src} {dst}'
    case('named <preset>_<backend>_phrases', ('Bad_script_phrases.txt', good))
    case('named <preset>_<backend>_phrases', ('x_nobackend_phrases.txt', good))
    case('runs ffmpeg', ('x_ffmpeg_phrases.txt', good), ('x_ffmpeg_command.txt', 'convert {src} {dst}'))
    case('negative_lab_ops.txt', ('negative_lab_phrases.txt', good))
    case('phrases', ('x_script_phrases.txt', 'only one\n[ru]\nодна\n'), ('x_script_command.txt', line))                    # two English phrases at least
    case('phrases', ('x_script_phrases.txt', 'same\nsame\n[ru]\nодна\n'), ('x_script_command.txt', line))                   # that differ
    case('already given', ('x_script_phrases.txt', 'one\ntwo\n[ru]\nодна\n[ru]\nещё\n'), ('x_script_command.txt', line))     # a language has one section
    case('no operations', ('x_lab_phrases.txt', good), ('x_lab_ops.txt', '# nothing\n'))
    case('an operation and its value', ('x_lab_phrases.txt', good), ('x_lab_ops.txt', 'exposure\n'))
    case('an operation and its value', ('x_lab_phrases.txt', good), ('x_lab_ops.txt', 'sparkle 0.5\n'))
    case('operations without phrases', ('x_lab_ops.txt', 'exposure 0.5\n'))
    case('without phrases', ('x_script_command.txt', line))
    case('needs a command', ('x_script_phrases.txt', good))
    case('needs a command', ('x_imagemagick_phrases.txt', good))                                                           # (ImageMagick makes only the built-in presets from their operations)
    case('src.*dst', ('x_script_phrases.txt', good), ('x_script_command.txt', 'echo {src}'))
    case('seconds', ('x_script_phrases.txt', good), ('x_script_command.txt', line + '\ntimeout: soon'))
    case('no more', ('x_script_phrases.txt', good), ('x_script_command.txt', line + '\nsecond line'))
    case('no command', ('x_script_phrases.txt', good), ('x_script_command.txt', '# nothing\n'))
    case('no <preset>_<backend>_phrases', ('readme.txt', 'nothing here'))
    with pytest.raises(ValueError, match='no such folder'):
        T.read_presets(tmp_path / 'nowhere')
    one = write_preset(tmp_path / 'one', 'x', 'script', command=line)
    two = write_preset(tmp_path / 'two', 'x', 'script', command=line)
    with pytest.raises(ValueError, match='already defined'):
        T.read_presets(one, two)
    assert dict(T.REGISTRY) == before and len(before) >= 28                                  # reading registers nothing: only ``use`` does


def test_a_command_that_fails_resizes_or_is_missing_says_so(tmp_path):
    folder = tmp_path / 'mine'
    write_preset(folder, 'tiny', 'script', ['tiny', 'smaller', '[ru]', 'мелкий'], script_line(tmp_path, 'resize', 'import sys\nfrom PIL import Image\nImage.open(sys.argv[1]).resize((8, 8)).save(sys.argv[2])\n'))
    write_preset(folder, 'missing', 'script', ['m', 'n', '[ru]', 'м'], 'no-such-program-here {src} {dst}')
    write_preset(folder, 'broken', 'script', ['b', 'c', '[ru]', 'б'], f'{sys.executable} -c "import sys; sys.exit(3)" {{src}} {{dst}}')
    presets = T.read_presets(folder)
    T.use(presets)
    x = picture()
    with pytest.raises(ValueError, match='keep the size'):
        T.execute(T.Program(presets=['tiny']), x)
    with pytest.raises(RuntimeError, match='not installed'):
        T.execute(T.Program(presets=['missing']), x)
    with pytest.raises(RuntimeError, match='failed'):
        T.execute(T.Program(presets=['broken']), x)
    with pytest.raises(RuntimeError, match='no-such-program-here for missing'):
        T.check_tools(presets)
    T.check_tools([p for p in presets if p.name == 'tiny'])


def test_a_backend_whose_program_is_not_installed_names_the_program_and_the_package(tmp_path, monkeypatch):
    folder = tmp_path / 'tools'
    write_preset(folder, 'lut', 'ffmpeg', ['lut', 'a lut', '[ru]', 'лут'], 'ffmpeg -y -v error -i {src} -vf lut3d=file=x.cube {dst}')
    write_preset(folder, 'soft', 'gmic', ['soft', 'blurred', '[ru]', 'мягко'], 'gmic {src} -blur 2 -o {dst}')
    write_preset(folder, 'dt', 'darktable', ['dt', 'darktable look', '[ru]', 'дт'], 'darktable-cli {src} {dst}')
    presets = T.read_presets(folder, T.DEFAULT_PRESETS / 'imagemagick')
    monkeypatch.setattr(T.shutil, 'which', lambda program: None)
    with pytest.raises(RuntimeError) as error:
        T.check_tools(presets)
    message = str(error.value)
    assert 'ffmpeg for lut' in message and 'gmic for soft' in message and 'darktable-cli for dt' in message and 'convert for bw_contrast, cold_winter, crisp_sharp' in message
    assert 'apt install darktable ffmpeg gmic imagemagick' in message
    T.check_tools(T.read_presets(T.DEFAULT_PRESETS))                                          # the lab backend needs no program


def test_a_preset_is_known_by_the_hash_of_what_makes_its_picture(tmp_path):
    base = write_preset(tmp_path / 'a', 'negative', 'script', command='cp {src} {dst}')
    other_command = write_preset(tmp_path / 'b', 'negative', 'script', command='cp -f {src} {dst}')
    other_phrases = write_preset(tmp_path / 'c', 'negative', 'script', phrases=['a negative', 'the inverse', '[ru]', 'негатив', 'ещё'], command='cp {src} {dst}')
    other_backend = write_preset(tmp_path / 'd', 'negative', 'gmic', command='gmic {src} -o {dst}')
    [a], [b], [c], [d] = (T.read_presets(f) for f in (base, other_command, other_phrases, other_backend))
    assert len(a.id) == 64 and a.id == T.read_presets(base)[0].id
    assert len({a.id, b.id, d.id}) == 3 and a.id == c.id and a.phrases != c.phrases                  # the command and the backend make another preset, the phrases do not
    lab = {p.name: p for p in T.read_presets(T.DEFAULT_PRESETS)}
    made = {p.name: p for p in T.read_presets(T.DEFAULT_PRESETS / 'imagemagick')}
    assert lab['vivid'].ops == (('saturation', 0.4), ('contrast', 0.2)) and lab['vivid'].id != made['vivid'].id
    assert T.Preset.from_dict(a.to_dict()).id == a.id


def test_presets_are_kept_by_the_dataset_so_a_run_needs_no_folder(invert, tmp_path):
    photos = make_photos(tmp_path / 'photos', 12)
    DS.build(photos, tmp_path / 'ds', presets=[T.DEFAULT_PRESETS, invert], per_source=40, seed=3, log=lambda line: None)
    header, records, _ = DS.read(tmp_path / 'ds')
    negative = T.pid('negative', 'script')
    assert negative in header['presets'] and header['presets'][negative]['command'].endswith('{src} {dst}') and header['presets'][negative]['phrases']['en'] == PHRASES[:3]
    assert any(r['program']['presets'] == [negative] for r in records)
    assert 'negative film' in {p['edit'] for r in records for p in r['prompts']}            # its phrasings are in the data, so the vocabulary learns them
    T.use(T.read_presets(T.DEFAULT_PRESETS))                                                 # a run of its own: the folder of presets is not there
    assert negative not in T.REGISTRY
    DS.read(tmp_path / 'ds')
    assert negative in T.REGISTRY and T.execute(T.Program(presets=[negative]), picture()).shape == (40, 56, 3)


def test_train_py_takes_the_folders_of_presets(invert, tmp_path):
    photos = make_photos(tmp_path / 'photos', 10)
    imgtrain.main(['--config', str(ROOT / 'configs/v0id-img-test.yaml'), '--make-dataset', str(photos), '--out', str(tmp_path / 'ds'), '--stage', 'sft', '--per-source', '40',
                   '--presets', str(T.DEFAULT_PRESETS), str(invert)])
    header, records, _ = DS.read(tmp_path / 'ds')
    assert len(header['presets']) == len(T.read_presets(T.DEFAULT_PRESETS)) + 1 and any(T.pid('negative', 'script') in r['program']['presets'] for r in records)
    imgtrain.main(['--config', str(ROOT / 'configs/v0id-img-test.yaml'), '--make-dataset', str(photos), '--out', str(tmp_path / 'only'), '--stage', 'sft', '--per-source', '8',
                   '--presets', str(invert)])                                                # a folder of your own alone: its look, no blends
    header, records, _ = DS.read(tmp_path / 'only')
    assert [p['name'] for p in header['presets'].values()] == ['negative'] and all(len(r['program']['presets']) <= 1 for r in records)


def test_a_command_gets_a_folder_of_its_own_and_a_timeout(tmp_path):
    body = ('import shutil, sys, time\nfrom pathlib import Path\nfolder = Path(sys.argv[3])\nassert folder.is_dir() and not any(folder.iterdir())\n(folder / "settings").write_text("x")\n'
            'time.sleep(float(sys.argv[4]))\nshutil.copy(sys.argv[1], sys.argv[2])\n')
    folder = tmp_path / 'mine'
    write_preset(folder, 'folder', 'script', ['f', 'g', '[ru]', 'ф'], script_line(tmp_path, 'folder', body, ' {tmp} 0'))
    slow = script_line(tmp_path, 'folder', body, ' {tmp} 5')
    write_preset(folder, 'slow', 'script', ['s', 't', '[ru]', 'м'], slow)
    (folder / 'slow_script_command.txt').write_text(slow + '\n# the line after the command\ntimeout: 0.5\n')
    presets = T.read_presets(folder)
    assert {p.name: p.timeout for p in presets} == {'folder': 120, 'slow': 0.5}
    T.use(presets)
    x = picture()
    for _ in range(2):                                                                       # the folder is empty again at the next call
        assert np.abs(T.execute(T.Program(presets=['folder']), x) - x).max() < 1e-6          # the command copies the picture: it ran, and its folder was empty
    with pytest.raises(RuntimeError, match='took more than 0.5 s'):
        T.execute(T.Program(presets=['slow']), x)
    write_preset(tmp_path / 'bad', 'bad', 'script', command='x {src} {dst}\ntimeout: 0')
    with pytest.raises(ValueError, match='timeout'):
        T.read_presets(tmp_path / 'bad')


def test_the_check_of_a_preset_runs_it_on_one_picture(invert, tmp_path, capsys):
    Image.fromarray((picture() * 255).astype(np.uint8)).save(tmp_path / 'in.png')
    T.main([str(invert), 'negative_script', str(tmp_path / 'in.png'), str(tmp_path / 'out.png')])
    out = np.asarray(Image.open(tmp_path / 'out.png')).astype(float) / 255
    assert out.shape == (40, 56, 3) and 'mean change of L*' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='not in'):
        T.main([str(invert), 'nope_script', str(tmp_path / 'in.png'), str(tmp_path / 'out.png')])


def test_the_imagemagick_backend_makes_the_command_of_a_built_in_preset_from_its_operations():
    made = {p.name: p for p in T.read_presets(T.DEFAULT_PRESETS / 'imagemagick')}
    vivid, bw = made['vivid'], made['bw_contrast']
    assert (vivid.name, vivid.backend, bw.name) == ('vivid', 'imagemagick', 'bw_contrast')
    assert vivid.command == 'convert {src} -modulate 100,140,100 -sigmoidal-contrast 2.60,50% -depth 8 {dst}' and bw.command.startswith('convert {src} -modulate 100,0,100 ')
    assert vivid.ops == (('saturation', 0.4), ('contrast', 0.2))                                                                       # its operations stay: a protected component is taken from them
    assert T.imagemagick_line([('exposure', 1.0), ('contrast', -0.5)]) == 'convert {src} -colorspace RGB -evaluate Multiply 2.0000 -colorspace sRGB +sigmoidal-contrast 5.00,50% -depth 8 {dst}'
    with pytest.raises(ValueError, match="no command for 'vignette'"):
        T.imagemagick_line([('vignette', 0.2)])


def test_every_shipped_preset_of_every_backend_is_said_in_five_languages_and_makes_a_picture():
    folders = [T.DEFAULT_PRESETS] + sorted(p for p in T.DEFAULT_PRESETS.iterdir() if p.is_dir())
    presets = T.read_presets(*folders)
    assert {p.backend for p in presets} == {'lab', 'imagemagick', 'ffmpeg', 'gmic', 'darktable', 'script'} and len(presets) >= 120
    for preset in presets:
        assert list(preset.phrases) == ['en', 'ru', 'es', 'de', 'fr'] and all(len(texts) >= 3 for texts in preset.phrases.values()), preset.name
    T.use(presets)
    x = picture(9, (48, 64))
    ran, repeated = 0, set()
    for preset in presets:
        if preset.command and shutil.which(preset.command.split()[0]) is None and not (preset.backend == 'imagemagick' and shutil.which('magick')):
            continue                                                                              # the program of this backend is not installed here
        y = T.execute(T.Program(presets=[preset.id]), x)
        assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y - x).mean() > 0.005, (preset.name, preset.backend)
        if preset.backend not in repeated:                                                        # the same picture makes the same result (one look of each program)
            repeated.add(preset.backend)
            assert np.array_equal(y, T.execute(T.Program(presets=[preset.id]), x)), (preset.name, preset.backend)
        ran += 1
    assert ran >= 28


DTSTYLE = '''<?xml version="1.0" encoding="UTF-8"?>
<darktable_style version="1.0"><info><name>pack - Slides|Warm Slide 50</name><description>x</description></info><style>
<plugin><num>2</num><module>6</module><operation>exposure</operation><op_params>00000000000000000000c03f00004842000080c000000000</op_params><enabled>1</enabled><blendop_params></blendop_params>
<blendop_version>11</blendop_version><multi_priority>0</multi_priority><multi_name></multi_name></plugin></style></darktable_style>
'''


def test_a_dtstyle_becomes_a_darktable_preset(tmp_path):
    from tools import dtstyle_to_preset as D
    (tmp_path / 'styles').mkdir()
    (tmp_path / 'styles' / 'warm.dtstyle').write_text(DTSTYLE)
    assert D.main([str(tmp_path / 'styles'), '--out', str(tmp_path / 'out')]) == ['warm_slide_50']
    [preset] = T.read_presets(tmp_path / 'out')
    assert (preset.name, preset.backend) == ('warm_slide_50', 'darktable') and preset.command.startswith('darktable-cli {src} ') and preset.timeout == 180
    assert list(preset.phrases) == ['en', 'ru', 'es', 'de', 'fr'] and preset.phrases['en'][0] == 'Warm Slide 50' and all(len(t) == 3 for t in preset.phrases.values())
    xmp = (tmp_path / 'out' / 'warm_slide_50_darktable.xmp').read_text()
    assert 'darktable:operation="exposure"' in xmp and 'darktable:params="00000000000000000000c03f00004842000080c000000000"' in xmp
    with pytest.raises(FileExistsError, match='overwrite'):
        D.main([str(tmp_path / 'styles'), '--out', str(tmp_path / 'out')])
    assert D.main([str(tmp_path / 'styles'), '--out', str(tmp_path / 'out'), '--overwrite']) == ['warm_slide_50']


@pytest.mark.skipif(shutil.which('convert') is None, reason='ImageMagick is not installed')
def test_the_imagemagick_and_the_lab_makers_of_a_look_make_a_similar_but_not_the_same_picture(tmp_path):
    T.use(T.read_presets(T.DEFAULT_PRESETS, T.DEFAULT_PRESETS / 'imagemagick'))
    assert T.preset_of('vivid').backend == 'lab'                                              # a name alone is the lab one
    x = picture(8, (48, 64))
    exact, other = (T.execute(T.Program(presets=[T.pid('vivid', backend)]), x) for backend in ('lab', 'imagemagick'))
    assert exact.shape == other.shape == x.shape and not np.array_equal(exact, other) and np.abs(exact - other).mean() < 0.2
    assert np.abs(exact - x).mean() > 0.02 and np.abs(other - x).mean() > 0.02                 # both change the picture
    DS.build(make_photos(tmp_path / 'photos', 8), tmp_path / 'ds', presets=[T.DEFAULT_PRESETS, T.DEFAULT_PRESETS / 'imagemagick'], per_source=10, seed=2, log=lambda line: None)
    header, records, _ = DS.read(tmp_path / 'ds')
    backends = {header['presets'][ref]['backend'] for r in records for ref in r['program']['presets']}
    assert backends == {'lab', 'imagemagick'}


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='ffmpeg is not installed')
def test_a_cube_lut_through_ffmpeg_is_a_preset(tmp_path):
    lines = ['LUT_3D_SIZE 2'] + [f'{1 - r} {1 - g} {1 - b}' for b in (0, 1) for g in (0, 1) for r in (0, 1)]      # the inverting LUT, red varies fastest
    (tmp_path / 'invert.cube').write_text('\n'.join(lines) + '\n')
    T.use(T.read_presets(write_preset(tmp_path / 'mine', 'lut', 'ffmpeg', ['inverted lut', 'negative', '[ru]', 'негатив'], f'ffmpeg -y -v error -i {{src}} -vf lut3d=file={tmp_path}/invert.cube {{dst}}')))
    x = picture(5)
    assert np.abs(T.execute(T.Program(presets=['lut']), x) - (1 - x)).max() < 0.02


@pytest.mark.skipif(shutil.which('gmic') is None, reason='G\'MIC is not installed')
def test_a_gmic_line_is_a_preset(tmp_path):
    T.use(T.read_presets(write_preset(tmp_path / 'mine', 'soft', 'gmic', ['soft', 'blurred', '[ru]', 'мягко'], 'gmic {src} -blur 2 -o {dst}')))
    x = picture(6, (48, 64))
    y = T.execute(T.Program(presets=['soft']), x)
    assert y.shape == x.shape and np.abs(np.diff(y, axis=1)).mean() < 0.5 * np.abs(np.diff(x, axis=1)).mean()          # the noise of the picture is smoothed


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
    folder = write_preset(tmp_path / 'mine', 'dt_up', 'darktable', ['brighter', 'lift', '[ru]', 'ярче'], line % (tmp_path / 'exposure.xmp') + '\ntimeout: 180')
    write_preset(folder, 'dt_plain', 'darktable', ['plain', 'as is', '[ru]', 'как есть'], line.replace('%s ', '') + '\ntimeout: 180')
    T.use(T.read_presets(folder))
    x = picture(7, (64, 80)) * 0.5
    up, plain = T.execute(T.Program(presets=['dt_up']), x), T.execute(T.Program(presets=['dt_plain']), x)
    assert up.shape == x.shape and up.mean() > x.mean() + 0.1                          # the style is applied
    assert np.abs(plain - x).max() < 0.02                                              # a picture that is not a raw file comes out as it is without one


@pytest.mark.skipif(shutil.which('magick') is None and shutil.which('convert') is None, reason='ImageMagick is not installed')
def test_an_imagemagick_line_is_a_preset(tmp_path):
    tool = 'magick' if shutil.which('magick') else 'convert'
    T.use(T.read_presets(write_preset(tmp_path / 'mine', 'dim', 'imagemagick', ['dim it', 'darker', '[ru]', 'темнее'], f'{tool} {{src}} -evaluate Multiply 0.5 {{dst}}')))
    x = picture(4)
    y = T.execute(T.Program(presets=['dim']), x)
    assert 0.3 < y.mean() / x.mean() < 0.7
