"""The teacher of v0id-img: programs of photo processing, their texts (the command, the negation, the notes) and their exact execution.

A program is a preset (or two blended), optional extra operations, a strength and a set of excluded components. It is executed on a float
sRGB image in Lab (deterministic, nothing is quantized between the steps).

A preset is made by a backend: ``lab`` (the exact operations of this file), or a program outside of it (``imagemagick``, ``ffmpeg``, ``gmic``, ``darktable``, ``script``) that is given
the picture and writes the result. What a person says for a preset is in a file ``<preset>_<backend>_phrases.txt`` (one phrase a line); a preset that is not made of the operations of
this file has its command in ``<preset>_<backend>_command.txt``. A preset is known by the hash of what makes the picture (its name, backend, operations and command): a program names its
presets by those hashes, and a dataset keeps their definitions (``training/imgdataset.py``).

Components (what a negation protects): ``brightness`` (every change of L), ``color`` (every change of a and b), ``vignette``, ``grain``,
``sharpness``. A program is rendered into the fields of the prompt: ``edit`` (the command), ``not`` (the negation) and ``note`` (the strength).
"""
import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .imgprompt import srgb_to_lab

VERSION = 'lab-teacher-1'
COMPONENTS = ('brightness', 'color', 'vignette', 'grain', 'sharpness')


# ------------------------------------------------------------------------------------------------------------------ colour
_M_INV = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]))
_WHITE = np.array([0.95047, 1.0, 1.08883])


def lab_to_srgb(lab):
    """CIE Lab (D65) [..., 3] -> sRGB in [0, 1] (clipped to the gamut)."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    delta = 6 / 29
    xyz = np.where(f > delta, f ** 3, 3 * delta ** 2 * (f - 4 / 29)) * _WHITE
    linear = np.clip(xyz @ _M_INV.T, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055)


def hex_to_rgb(code):
    code = code.lstrip('#')
    if len(code) != 6:
        raise ValueError(f'a colour is written #rrggbb, got {code!r}')
    return np.array([int(code[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def _luminance(L):
    """Relative luminance Y of Lab lightness L (0..100) and back."""
    return np.where(L > 8.0, ((L + 16) / 116) ** 3, L / 903.3)


def _lightness(Y):
    return np.where(Y > 216 / 24389, 116 * np.cbrt(np.maximum(Y, 0)) - 16, Y * 24389 / 27)


def _blur(L):
    kernel = np.array([1, 4, 6, 4, 1], np.float64) / 16
    padded = np.pad(L, 2, mode='edge')
    rows = sum(kernel[i] * padded[i:i + L.shape[0], 2:-2] for i in range(5))
    padded = np.pad(rows, ((0, 0), (2, 2)), mode='edge')
    return sum(kernel[i] * padded[:, i:i + L.shape[1]] for i in range(5))


# ------------------------------------------------------------------------------------------------------------------ operations
def _exposure(lab, p, rng):
    lab[..., 0] = np.clip(_lightness(_luminance(lab[..., 0]) * 2.0 ** p['ev']), 0, 100)


def _contrast(lab, p, rng):
    lab[..., 0] = np.clip(50 + (lab[..., 0] - 50) * (1 + p['amount']), 0, 100)


def _fade(lab, p, rng):
    a = p['amount']
    lab[..., 0] = lab[..., 0] * (1 - 0.25 * a) + 22 * a


def _saturation(lab, p, rng):
    lab[..., 1:] *= 1 + p['amount']


def _hue(lab, p, rng):
    t = math.radians(p['degrees'])
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    lab[..., 1], lab[..., 2] = a * math.cos(t) - b * math.sin(t), a * math.sin(t) + b * math.cos(t)


def _warmth(lab, p, rng):
    lab[..., 2] += 22 * p['amount']
    lab[..., 1] += 4 * p['amount']


def _tint(lab, p, rng):
    lab[..., 1] += 22 * p['amount']


def _split_tone(lab, p, rng):
    """Warm highlights and cool shadows (positive amount) or the opposite."""
    lab[..., 2] += 18 * p['amount'] * (lab[..., 0] - 50) / 50
    lab[..., 1] -= 6 * p['amount'] * (lab[..., 0] - 50) / 50


def _color_toward(lab, p, rng):
    target = srgb_to_lab(hex_to_rgb(p['hex']))
    s = p['amount']
    lab[..., 1:] = (1 - s) * lab[..., 1:] + s * target[1:] * (np.maximum(lab[..., 0:1], 1.0) / max(target[0], 1.0)).clip(0.2, 1.5)


def _vignette(lab, p, rng):
    h, w = lab.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    r2 = ((x - (w - 1) / 2) / (w / 2)) ** 2 + ((y - (h - 1) / 2) / (h / 2)) ** 2
    lab[..., 0] = np.clip(lab[..., 0] * (1 - p['amount'] * np.clip(r2 / 2, 0, 1)), 0, 100)


def _grain(lab, p, rng):
    lab[..., 0] = np.clip(lab[..., 0] + rng.normal(0.0, 6.0 * p['amount'], lab.shape[:2]), 0, 100)


def _sharpen(lab, p, rng):
    L = lab[..., 0]
    lab[..., 0] = np.clip(L + p['amount'] * (L - _blur(L)), 0, 100)


# name -> (function, component, the key of the parameter, default range of the random draw)
OPS = {
    'exposure': (_exposure, 'brightness', 'ev', (-1.0, 1.0)), 'contrast': (_contrast, 'brightness', 'amount', (-0.5, 0.6)),
    'fade': (_fade, 'brightness', 'amount', (0.1, 0.5)), 'saturation': (_saturation, 'color', 'amount', (-0.6, 0.6)),
    'hue': (_hue, 'color', 'degrees', (-30.0, 30.0)), 'warmth': (_warmth, 'color', 'amount', (-0.8, 0.8)),
    'tint': (_tint, 'color', 'amount', (-0.6, 0.6)), 'split_tone': (_split_tone, 'color', 'amount', (-0.8, 0.8)),
    'color_toward': (_color_toward, 'color', 'amount', (0.1, 0.6)), 'vignette': (_vignette, 'vignette', 'amount', (0.2, 0.7)),
    'grain': (_grain, 'grain', 'amount', (0.2, 1.0)), 'sharpen': (_sharpen, 'sharpness', 'amount', (0.3, 1.0)),
}

def run_command(preset, image):
    """image: float [H, W, 3] sRGB -> what the command of ``preset`` makes of it. The command is a template with ``{src}`` and ``{dst}``, the
    paths of the picture (8-bit PNG) and of the result, which the command writes in any format that Pillow reads, and ``{tmp}``, an empty folder that is its own for this call (for a
    tool that wants a folder for its settings, as darktable-cli does). It is split like a shell line and run without a shell, in the folder of the repository (a path of a file of the repository, as
    ``presets/darktable/x.xmp``, is written relative to it); a call that outlasts the timeout is an error."""
    import shlex
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as folder:
        src, dst, tmp = Path(folder) / 'src.png', Path(folder) / 'dst.png', Path(folder) / 'tmp'
        tmp.mkdir()
        Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(src)
        args = shlex.split(preset.command.format(src=shlex.quote(str(src)), dst=shlex.quote(str(dst)), tmp=shlex.quote(str(tmp))))
        try:
            subprocess.run(args, check=True, capture_output=True, timeout=preset.timeout, cwd=DEFAULT_PRESETS.parent)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'the command of preset {preset.name!r} took more than {preset.timeout} s (a line "timeout: N" of its command file): {" ".join(args)}') from None
        except FileNotFoundError:
            raise RuntimeError(f'the command of a preset is not installed: {args[0]!r}') from None
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f'the command of a preset failed ({error.returncode}): {" ".join(args)}\n{error.stderr.decode(errors="replace")[-400:]}') from None
        with Image.open(dst) as result:
            out = np.asarray(result.convert('RGB')).astype(np.float64) / 255.0
    if out.shape != image.shape:
        raise ValueError(f'the command of a preset made a picture of {out.shape[1]} x {out.shape[0]}, the source is {image.shape[1]} x {image.shape[0]}: it must keep the size')
    return out


@dataclass
class Op:
    name: str
    value: float
    hex: Optional[str] = None

    @property
    def component(self):
        return OPS[self.name][1]

    def params(self):
        _, _, key, _ = OPS[self.name]
        p = {key: self.value}
        if self.hex:
            p['hex'] = self.hex
        return p


@dataclass
class Program:
    """presets: one name, or two to blend with ``blend`` the weight of the second; ops: extra operations after the preset; strength: the share
    of the result that is mixed into the source; exclude: protected components; seed: of the grain."""
    presets: List[str] = field(default_factory=list)
    ops: List[Op] = field(default_factory=list)
    blend: float = 0.5
    strength: float = 1.0
    exclude: List[str] = field(default_factory=list)
    seed: int = 0

    @property
    def identity(self):
        return not self.presets and not self.ops

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Program(d['presets'], [Op(**o) for o in d['ops']], d['blend'], d['strength'], d['exclude'], d['seed'])


def _steps(program, preset):
    """The operations of a preset (a name or an id): what a protected component is taken out of; none for a preset of your own."""
    return [Op(n, v) for n, v in preset_of(preset).ops]


def execute(program, image):
    """image: float [H, W, 3] sRGB in [0, 1] -> the processed image (same shape, float in [0, 1])."""
    for name in program.exclude:
        if name not in COMPONENTS:
            raise ValueError(f'unknown component {name!r}; choose from {COMPONENTS}')
    source = srgb_to_lab(np.clip(image, 0.0, 1.0))

    def run(presets):
        lab = source.copy()
        rng = np.random.default_rng(program.seed)
        for ref in presets:
            preset = preset_of(ref)
            if preset.command:                 # a preset made by a program outside of this file: what it makes of the picture so far
                lab = srgb_to_lab(np.clip(run_command(preset, lab_to_srgb(lab)), 0.0, 1.0))
                continue
            for op in _steps(program, ref):
                if op.component not in program.exclude:                        # a protected vignette, grain or sharpness is not applied at all
                    OPS[op.name][0](lab, op.params(), rng)
        for op in program.ops:
            if op.component not in program.exclude:
                OPS[op.name][0](lab, op.params(), rng)
        return lab

    if program.identity:
        return np.clip(image, 0.0, 1.0)
    if len(program.presets) == 2:
        lab = (1 - program.blend) * run(program.presets[:1]) + program.blend * run(program.presets[1:])
    else:
        lab = run(program.presets)
    if 'brightness' in program.exclude:
        lab[..., 0] = source[..., 0]
    if 'color' in program.exclude:
        lab[..., 1:] = source[..., 1:]
    lab = source + program.strength * (lab - source)
    return lab_to_srgb(lab)


# ------------------------------------------------------------------------------------------------------------------ texts
_EN = {'preset': 'apply {name}', 'then': 'then', 'blend': 'mix {a} and {b} with weight {w}', 'identity': ['no processing', 'leave it as it is'],
       'exposure': 'exposure {v:+.1f}', 'contrast': 'contrast {v:+.2f}', 'fade': 'fade {v:.2f}', 'saturation': 'saturation {v:+.2f}',
       'hue': 'shift the hue by {v:+.0f} degrees', 'warmth': 'warmth {v:+.2f}', 'tint': 'tint {v:+.2f}', 'split_tone': 'split toning {v:+.2f}',
       'color_toward': 'tint towards {hex} by {v:.2f}', 'vignette': 'vignette {v:.2f}', 'grain': 'grain {v:.2f}', 'sharpen': 'sharpen {v:.2f}',
       'not': {'brightness': 'do not change the brightness', 'color': 'do not change the colors', 'vignette': 'no vignette',
               'grain': 'no grain', 'sharpness': 'do not sharpen'},
       'strength': 'strength {p}%'}
_RU = {'preset': 'примени {name}', 'then': 'затем', 'blend': 'смешай {a} и {b} с весом {w}', 'identity': ['без обработки', 'оставь как есть'],
       'exposure': 'экспозиция {v:+.1f}', 'contrast': 'контраст {v:+.2f}', 'fade': 'выцветание {v:.2f}', 'saturation': 'насыщенность {v:+.2f}',
       'hue': 'сдвинь оттенок на {v:+.0f} градусов', 'warmth': 'теплота {v:+.2f}', 'tint': 'оттенок {v:+.2f}', 'split_tone': 'сплит-тонирование {v:+.2f}',
       'color_toward': 'подтяни к {hex} на {v:.2f}', 'vignette': 'виньетка {v:.2f}', 'grain': 'зерно {v:.2f}', 'sharpen': 'резкость {v:.2f}',
       'not': {'brightness': 'не менять яркость', 'color': 'не менять цвета', 'vignette': 'без виньетки', 'grain': 'без зерна', 'sharpness': 'не добавлять резкость'},
       'strength': 'сила {p}%'}
LANGS = {'en': _EN, 'ru': _RU}           # the languages of the grammar of a program (operations, negation, strength); a preset may have phrases in any other language (a section of its file)

# ------------------------------------------------------------------------------------------------------------------ presets
BACKENDS = {'lab': (), 'imagemagick': ('magick', 'convert'), 'ffmpeg': ('ffmpeg',), 'gmic': ('gmic',), 'darktable': ('darktable-cli',), 'script': ()}      # the programs a backend runs ((): any / none)
PACKAGES = {'imagemagick': 'imagemagick', 'ffmpeg': 'ffmpeg', 'gmic': 'gmic', 'darktable': 'darktable'}                                             # the apt package of a backend
PHRASES_FILE = re.compile(r'(?P<name>[a-z][a-z0-9_]*)_(?P<backend>' + '|'.join(BACKENDS) + r')_phrases\.txt')
DEFAULT_PRESETS = Path(__file__).resolve().parent.parent / 'presets'


@dataclass
class Preset:
    """A look and what makes it. ``ops``: its operations ((name, value) pairs, from its ``_ops.txt``: a preset of the ``lab`` backend has them, one that is a program usually none); ``command``: the line of the program that makes the
    picture (``{src}`` ``{dst}`` ``{tmp}``), None for the ``lab`` backend; ``phrases``: what a person says for it, ``{'en': [...], 'ru': [...], ...}`` (a language it has no phrase in is empty
    and is not trained for it), the first of each language its short name.
    ``id`` is the sha256 of what makes the picture (the name, the backend, the operations, the command, the timeout), not of the phrases."""
    name: str
    backend: str
    phrases: dict
    ops: tuple = ()
    command: Optional[str] = None
    timeout: float = 120

    def __post_init__(self):
        self.ops = tuple((str(n), float(v)) for n, v in self.ops)
        self.phrases = {lang: tuple(texts) for lang, texts in self.phrases.items()}
        for lang in LANGS:
            self.phrases.setdefault(lang, ())
        what = {'name': self.name, 'backend': self.backend, 'ops': [list(o) for o in self.ops], 'command': self.command, 'timeout': self.timeout}
        self.id = hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()

    def short(self, lang):
        return self.phrases[lang][0]

    def to_dict(self):
        return {'name': self.name, 'backend': self.backend, 'ops': [list(o) for o in self.ops], 'command': self.command, 'timeout': self.timeout,
                'phrases': {lang: list(texts) for lang, texts in self.phrases.items()}}

    @staticmethod
    def from_dict(d):
        return Preset(d['name'], d['backend'], d['phrases'], d['ops'], d['command'], d['timeout'])


def check_preset(preset):
    """Raises ValueError that says what is wrong with a preset."""
    name, backend = preset.name, preset.backend
    where = f'preset {name!r} ({backend})'
    if not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError(f'{where}: a name is lower case letters, digits and underscores')
    if backend not in BACKENDS:
        raise ValueError(f'{where}: the backend is one of {sorted(BACKENDS)}')
    if not isinstance(preset.timeout, (int, float)) or isinstance(preset.timeout, bool) or preset.timeout <= 0:
        raise ValueError(f'{where}: the timeout is a number of seconds')
    if backend == 'lab':
        if preset.command or not preset.ops:
            raise ValueError(f'{where}: the lab backend runs operations, which are listed in {name}_lab_ops.txt (one a line: `exposure 0.5`; the operations are {sorted(OPS)}), '
                             f'or give the preset a command ({name}_<backend>_command.txt) and another backend')
    else:
        command = preset.command
        if not isinstance(command, str) or '{src}' not in command or '{dst}' not in command:
            raise ValueError(f'{where}: the command is a line with {{src}} and {{dst}}')
        tools = BACKENDS[backend]
        program = command.split()[0] if command.split() else ''
        if tools and Path(program).name not in tools:
            raise ValueError(f'{where}: a command of the {backend} backend runs {" or ".join(tools)}, this one runs {program!r}')
    every = [t for texts in preset.phrases.values() for t in texts]
    if len(preset.phrases['en']) < 2 or not all(isinstance(t, str) and t.strip() for t in every) or any(len(set(texts)) != len(texts) for texts in preset.phrases.values()):
        raise ValueError(f'{where}: say what it is, in two different phrases of English at least (other languages are optional, each in a section [xx] of the file)')


def imagemagick_line(ops):
    """The ImageMagick command line for the operations that it has (saturation, contrast, exposure). Raises ValueError for any other."""
    args = ['convert', '{src}']
    for name, value in ops:
        if name == 'saturation':
            args += ['-modulate', f'100,{100 * (1 + value):.0f},100']
        elif name == 'contrast':
            args += ['-sigmoidal-contrast' if value > 0 else '+sigmoidal-contrast', f'{1 + 8 * abs(value):.2f},50%']
        elif name == 'exposure':
            args += ['-colorspace', 'RGB', '-evaluate', 'Multiply', f'{2 ** value:.4f}', '-colorspace', 'sRGB']
        else:
            raise ValueError(f'ImageMagick has no command for {name!r} here')
    return ' '.join(args + ['-depth', '8', '{dst}'])


SECTION = re.compile(r'\[([a-z]{2})\]')


def read_phrases(path):
    """The phrases of a file: one a line, blank lines and lines that begin with # are skipped; a line ``[de]`` (the two letters of the language) starts the phrases of that language, before the
    first one they are English. -> {language: [phrases]}, English and Russian always there."""
    phrases, language = {lang: [] for lang in LANGS}, 'en'
    seen = {'en'}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        section = SECTION.fullmatch(line)
        if section is None:
            phrases[language].append(line)
            continue
        language = section[1]
        if language in seen:
            raise ValueError(f'{path}: section {line}: the language is already given (English is the start of the file)')
        seen.add(language)
        phrases.setdefault(language, [])
    return phrases


def read_command(path):
    """A command file: the line of the command, and optionally ``timeout: SECONDS``; blank lines and lines that begin with # are skipped. -> (command, timeout)."""
    command, timeout = None, 120
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('timeout:'):
            try:
                timeout = float(line.split(':', 1)[1])
            except ValueError:
                raise ValueError(f'{path}: "timeout:" is followed by a number of seconds') from None
        elif command is None:
            command = line
        else:
            raise ValueError(f'{path}: one line of command (and a "timeout:" line), no more')
    if command is None:
        raise ValueError(f'{path}: no command')
    return command, timeout


def read_ops(path):
    """An operations file: one a line, ``exposure 0.5`` (the name of an operation of ``OPS`` and its value); blank lines and lines that begin with # are skipped. -> ((name, value), ...)."""
    ops = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        try:
            name, value = parts[0], float(parts[1])
            if len(parts) != 2 or name not in OPS or name == 'color_toward':
                raise ValueError
        except (ValueError, IndexError):
            raise ValueError(f'{path}: {line!r}: a line is an operation and its value, the operation one of {sorted(set(OPS) - {"color_toward"})}') from None
        ops.append((name, value))
    if not ops:
        raise ValueError(f'{path}: no operations')
    return tuple(ops)


def read_presets(*folders):
    """The presets of folders: a file ``<preset>_<backend>_phrases.txt`` makes one preset of that name on that backend. A preset of the ``lab`` backend has its operations in
    ``<preset>_lab_ops.txt``; on the ``imagemagick`` backend a preset that has ``_ops.txt`` and no command gets one made from them (if they are only the operations ImageMagick has). Any other
    preset has ``<preset>_<backend>_command.txt``. -> the list of the presets, in the order of (name, backend)."""
    found = {}
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError(f'{folder}: no such folder of presets')
        for path in sorted(folder.glob('*_phrases.txt')):
            match = PHRASES_FILE.fullmatch(path.name)
            if match is None:
                raise ValueError(f'{path}: a file of phrases is named <preset>_<backend>_phrases.txt, the backend one of {sorted(BACKENDS)}')
            name, backend = match['name'], match['backend']
            if (name, backend) in found:
                raise ValueError(f'{path}: {name} on {backend} is already defined')
            command_file = path.with_name(f'{name}_{backend}_command.txt')
            command, timeout = read_command(command_file) if command_file.exists() else (None, 120)
            ops_file = path.with_name(f'{name}_{backend}_ops.txt')
            ops = read_ops(ops_file) if ops_file.exists() else ()
            if backend == 'imagemagick' and command is None and ops:
                try:
                    command = imagemagick_line(ops)
                except ValueError as error:
                    raise ValueError(f'{path}: {error}; write the command of {name} in {command_file.name}') from None
            if backend != 'lab' and command is None:
                raise ValueError(f'{path}: {name} on {backend} needs a command: write it in {command_file.name}')
            preset = Preset(name, backend, read_phrases(path), ops, command, timeout)
            check_preset(preset)
            found[(name, backend)] = preset
        for path in sorted([*folder.glob('*_command.txt'), *folder.glob('*_ops.txt')]):
            kind = 'command' if path.name.endswith('_command.txt') else 'ops'
            if not path.with_name(path.name.replace(f'_{kind}.txt', '_phrases.txt')).exists():
                raise ValueError(f'{path}: {"a command" if kind == "command" else "operations"} without phrases: write {path.name.replace(f"_{kind}.txt", "_phrases.txt")}')
    if not found:
        raise ValueError(f'no <preset>_<backend>_phrases.txt in {", ".join(map(str, folders))}')
    return [found[key] for key in sorted(found)]


def check_tools(presets):
    """Raises RuntimeError that says which programs of the presets are not installed (and the package to install)."""
    missing = {}
    for preset in presets:
        if preset.command:
            program = preset.command.split()[0]
            if shutil.which(program) is None and not (preset.backend == 'imagemagick' and any(shutil.which(t) for t in BACKENDS['imagemagick'])):
                missing.setdefault((preset.backend, program), []).append(preset.name)
    if missing:
        lines = [f'{program} for {", ".join(sorted(names))}' for (backend, program), names in sorted(missing.items())]
        packages = sorted({PACKAGES[backend] for backend, _ in missing if backend in PACKAGES})
        raise RuntimeError('the programs of some presets are not installed: ' + '; '.join(lines) + (f' (apt install {" ".join(packages)})' if packages else ''))


REGISTRY = {}                      # id -> Preset: the presets the teacher knows now


def use(presets):
    """The teacher knows exactly these presets from now on."""
    REGISTRY.clear()
    for preset in presets:
        REGISTRY[preset.id] = preset


def preset_of(ref):
    """A preset by its id, or by its name (the one on the ``lab`` backend, or the only one of that name)."""
    if ref in REGISTRY:
        return REGISTRY[ref]
    named = [p for p in REGISTRY.values() if p.name == ref]
    if len(named) > 1:
        named = [p for p in named if p.backend == 'lab'] or named
    if len(named) != 1:
        raise KeyError(f'no preset {ref!r}' if not named else f'{len(named)} presets are named {ref!r}: name one by its id')
    return named[0]


def pid(name, backend='lab'):
    """The id of the preset of a name on a backend."""
    for preset in REGISTRY.values():
        if preset.name == name and preset.backend == backend:
            return preset.id
    raise KeyError(f'no preset {name!r} on {backend!r}')


# ------------------------------------------------------------------------------------------------------------------ augmentations
JITTER_OPS = {'exposure': (-1.0, 1.0), 'contrast': (-0.4, 0.4), 'saturation': (-0.5, 0.5), 'warmth': (-0.5, 0.5), 'tint': (-0.4, 0.4)}       # what the exposure and the white balance of two shots of one scene differ by


def random_jitter(rng):
    """A mild random change of the tone and the colour of a picture, as a program of the teacher: one to three of the operations of ``JITTER_OPS``, each with a value in its range.
    It is applied to the *source* before the program of a record is, so the model meets the same command on photos that are darker, brighter, warmer or flatter than the ones it has
    (the target is still exact: the teacher makes it from the changed source)."""
    names = rng.choice(sorted(JITTER_OPS), size=int(rng.integers(1, 4)), replace=False)
    return Program(ops=[Op(str(n), float(np.round(rng.uniform(*JITTER_OPS[n]), 2))) for n in names])


NOISE_PREFIXES = {'en': ['please ', 'can you ', 'i want ', 'just ', 'make it: ', 'hey, '], 'ru': ['пожалуйста, ', 'можешь ', 'хочу: ', 'просто ', 'сделай: ', 'эй, ']}
NOISE_ENDINGS = ['', '', '.', '!']


def say_differently(text, rng, lang='en'):
    """The command (said in ``lang``) as a person might type it: the case, a full stop or an exclamation mark, and, in a language that has openings, a polite or filler one. What it says does not change."""
    out = text.rstrip('.!')
    case = int(rng.integers(0, 3))
    out = out.lower() if case == 1 else out[:1].upper() + out[1:] if case == 2 else out
    if rng.random() < 0.4 and lang in NOISE_PREFIXES:
        prefix = NOISE_PREFIXES[lang][int(rng.integers(0, len(NOISE_PREFIXES[lang])))]
        out = prefix + out
    return out + NOISE_ENDINGS[int(rng.integers(0, len(NOISE_ENDINGS)))]


def _extras(t, program):
    return [t[op.name].format(v=op.value, hex=op.hex) for op in program.ops]


def _edit_texts(program):
    """-> [(language, the command)]: how a program is said, several ways. The identity: the four phrases; a preset alone: all its phrases, in every language it has (a language that has no
    grammar here, that is none but English and Russian, only when there is no negation and no strength to say); a preset with operations: three of its texts and the operations after them;
    two presets: the numbers and two natural phrasings; operations alone: one text per language."""
    en, ru = LANGS['en'], LANGS['ru']
    if program.identity:
        return [('en', p) for p in en['identity']] + [('ru', p) for p in ru['identity']]
    presets = [preset_of(ref) for ref in program.presets]
    names = [preset.name for preset in presets]
    then = lambda lang: ', ' + LANGS[lang]['then'] + ' '
    if len(names) == 2:
        a, b, w = names[0], names[1], program.blend
        shorts = {lang: [preset.short(lang) for preset in presets] for lang in ('en', 'ru')}
        pct = round(100 * w)
        if w <= 0.35:
            natural_en = f'{shorts["en"][0]} with a hint of {shorts["en"][1]}'
        elif w >= 0.65:
            natural_en = f'{shorts["en"][1]} with a hint of {shorts["en"][0]}'
        else:
            natural_en = f'half {shorts["en"][0]}, half {shorts["en"][1]}'
        base = [('en', en['blend'].format(a=a, b=b, w=f'{w:.2f}')), ('en', natural_en),
                ('ru', f'смесь: {shorts["ru"][0]} и {shorts["ru"][1]}, доля второго {pct}%')]
        return [(lang, then(lang).join([text] + _extras(LANGS[lang], program))) for lang, text in base]
    if names:
        texts = presets[0].phrases
        if not program.ops:
            plain = not program.exclude and program.strength >= 1.0
            return [(lang, t) for lang, said in texts.items() if lang in LANGS or plain for t in said]
        chosen = [('en', texts['en'][0]), ('en', texts['en'][1]), ('ru', texts['ru'][0])]
        return [(lang, then(lang).join([text] + _extras(LANGS[lang], program))) for lang, text in chosen]
    return [(lang, then(lang).join(_extras(LANGS[lang], program))) for lang in ('en', 'ru')]


def variants(program):
    """-> the prompts of a program, each a dict of the fields ``edit`` / ``not`` / ``note`` and the ``lang`` of the command: all the phrases of the preset for a preset alone (at least 3), 4 for
    the identity, 3 for the rest of the programs with a preset, 2 for operations alone. The negation and the strength are said in the language of the command."""
    out = []
    for lang, edit in _edit_texts(program):
        t = LANGS.get(lang)
        out.append({'edit': edit, 'not': ', '.join(t['not'][c] for c in program.exclude) if t else '',
                    'note': t['strength'].format(p=round(100 * program.strength)) if t and program.strength < 1.0 else '', 'lang': lang})
    return out


def render(program, lang='en', variant=0):
    """-> {'edit': ..., 'not': ..., 'note': ...}: the fields of the prompt for the program (empty strings when there is nothing to say)."""
    t = LANGS[lang]
    if program.identity:
        edit = t['identity'][variant % len(t['identity'])]
    else:
        names = [preset_of(ref).name for ref in program.presets]
        if len(names) == 2:
            parts = [t['blend'].format(a=names[0], b=names[1], w=f'{program.blend:.2f}')]
        elif names:
            parts = [t['preset'].format(name=names[0])]
        else:
            parts = []
        extras = [t[op.name].format(v=op.value, hex=op.hex) for op in program.ops]
        edit = (', ' + t['then'] + ' ').join([', '.join(parts)] + extras) if parts else ', '.join(extras)
    negation = ', '.join(t['not'][c] for c in program.exclude)
    note = t['strength'].format(p=round(100 * program.strength)) if program.strength < 1.0 else ''
    return {'edit': edit, 'not': negation, 'note': note}


# ------------------------------------------------------------------------------------------------------------------ sampling programs
def random_program(rng, kind=None, exclude_rate=0.3, strength_rate=0.25):
    """kind: 'identity', 'preset', 'preset_ops' (a preset and one or two operations), 'blend', 'ops' or None for a random kind."""
    names = sorted(REGISTRY)                                    # the ids of the presets the teacher knows
    blends = len({REGISTRY[i].name for i in names}) >= 2         # a blend is of two looks: a folder with one preset has none
    kind = kind or rng.choice(['identity', 'preset', 'preset', 'preset_ops'] + ['blend'] * blends + ['ops'])
    program = Program(seed=int(rng.integers(0, 2 ** 31)))
    if kind == 'identity':
        return program
    if kind in ('preset', 'preset_ops'):
        program.presets = [str(rng.choice(names))]
    elif kind == 'blend':
        distinct = sorted({preset_of(i).name for i in names})
        if len(distinct) < 2:
            raise ValueError('a blend needs two presets of different names')
        pair = rng.choice(distinct, size=2, replace=False)                       # two looks, then one maker of each
        program.presets = [str(rng.choice([i for i in names if REGISTRY[i].name == n])) for n in pair]
        program.blend = float(np.round(rng.uniform(0.2, 0.8), 2))
    if kind in ('preset_ops', 'ops'):
        for name in rng.choice([n for n in OPS if n != 'color_toward'] + ['color_toward'], size=int(rng.integers(1, 3)), replace=False):
            lo, hi = OPS[name][3]
            program.ops.append(Op(str(name), float(np.round(rng.uniform(lo, hi), 2)), '#%06x' % int(rng.integers(0, 2 ** 24)) if name == 'color_toward' else None))
    if rng.random() < exclude_rate:
        pool = sorted({op.component for preset in program.presets for op in _steps(program, preset)} | {op.component for op in program.ops})
        pool = [c for c in pool if c in ('brightness', 'color')] if pool else []
        if pool:
            program.exclude = [str(rng.choice(pool))]
    if rng.random() < strength_rate:
        program.strength = float(np.round(rng.uniform(0.3, 0.9), 1))
    return program


def kind_of(program):
    """identity | blend | preset | preset_ops | ops: what a program is made of."""
    if program.identity:
        return 'identity'
    if len(program.presets) == 2:
        return 'blend'
    if program.presets:
        return 'preset_ops' if program.ops else 'preset'
    return 'ops'


def is_held_out(program, share=0.2):
    """Combinations that only the validation split sees (the test of composition): the blends of some pairs of presets and the extra operations
    after some presets, chosen by a hash of the names, never by the photo."""
    import zlib
    key = lambda text: zlib.crc32(text.encode()) % 1000 < share * 1000
    names = [preset_of(ref).name for ref in program.presets]                      # by the name, so a preset is held out whatever backend makes it
    if len(names) == 2:
        return key('|'.join(sorted(names)))
    return bool(names and program.ops and any(key(f'{names[0]}+{op.name}') for op in program.ops))


# ------------------------------------------------------------------------------------------------------------------ a check of a command
def main(argv=None):
    """``python -m training.imgteacher FOLDER PRESET_BACKEND PICTURE RESULT.png``: runs one preset of a folder of presets (``my_film_imagemagick``: the part of the name of its phrases file before
    ``_phrases.txt``) on one picture, as the teacher would, and says what it took and what it changed: the check of a preset before it is made into data."""
    import argparse
    import time
    from PIL import Image
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument('folder', type=Path), p.add_argument('preset'), p.add_argument('picture', type=Path), p.add_argument('result', type=Path)
    args = p.parse_args(argv)
    presets = read_presets(args.folder)
    chosen = [preset for preset in presets if f'{preset.name}_{preset.backend}' == args.preset]
    if not chosen:
        raise SystemExit(f'{args.preset!r} is not in {args.folder}: {[f"{p.name}_{p.backend}" for p in presets]}')
    check_tools(chosen)
    use(presets)
    from .imgdata import flatten
    with Image.open(args.picture) as image:
        x = np.asarray(flatten(image)).astype(np.float64) / 255.0
    started = time.time()
    y = execute(Program(presets=[chosen[0].id]), x)
    Image.fromarray(np.rint(np.clip(y, 0, 1) * 255).astype(np.uint8)).save(args.result)
    lx, ly = srgb_to_lab(x), srgb_to_lab(y)
    print(f'{args.preset}: {x.shape[1]} x {x.shape[0]} in {time.time() - started:.2f} s -> {args.result}; mean change of L* {np.abs(ly[..., 0] - lx[..., 0]).mean():.1f}, '
          f'of the colour {np.abs(ly[..., 1:] - lx[..., 1:]).mean():.1f} (0 would mean the preset did nothing)')


use(read_presets(DEFAULT_PRESETS))                  # the built-in presets, on the lab backend: the teacher knows them until it is told others (``use``)

if __name__ == '__main__':
    main()
