"""The teacher of v0id-img: programs of photo processing, their texts (the command, the negation, the notes) and their exact execution.

A program is a preset (or two blended), optional extra operations, a strength and a set of excluded components. It is executed on a float
sRGB image in Lab (``engine = 'lab'``, deterministic, nothing is quantized between the steps) and the pair (x, y) is written losslessly
by ``write_pair``. The same operations of the subset that ImageMagick has can be executed by ``convert`` (``imagemagick_command``).

Components (what a negation protects): ``brightness`` (every change of L), ``color`` (every change of a and b), ``vignette``, ``grain``,
``sharpness``. A program is rendered into the fields of the prompt: ``edit`` (the command), ``not`` (the negation) and ``note`` (the strength).
"""
import json
import math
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

PRESETS = {
    'warm_sunset': [('warmth', 0.6), ('saturation', 0.15), ('contrast', 0.1), ('vignette', 0.2)],
    'cool_matte': [('warmth', -0.5), ('fade', 0.3), ('saturation', -0.1)],
    'teal_orange': [('split_tone', 0.8), ('contrast', 0.2), ('saturation', 0.1)],
    'bw_contrast': [('saturation', -1.0), ('contrast', 0.4)],
    'vivid': [('saturation', 0.4), ('contrast', 0.2)],
    'film_fade': [('fade', 0.4), ('grain', 0.5), ('warmth', 0.15)],
    'dramatic': [('contrast', 0.5), ('vignette', 0.5), ('saturation', -0.1), ('sharpen', 0.6)],
    'bright_airy': [('exposure', 0.5), ('fade', 0.15), ('saturation', -0.05)],
}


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
    return [Op(n, v) for n, v in PRESETS[preset]]


def execute(program, image, engine='lab'):
    """image: float [H, W, 3] sRGB in [0, 1] -> the processed image (same shape, float in [0, 1])."""
    if engine != 'lab':
        raise ValueError(f'engine {engine!r}: the exact teacher is "lab"; ImageMagick commands come from imagemagick_command')
    for name in program.exclude:
        if name not in COMPONENTS:
            raise ValueError(f'unknown component {name!r}; choose from {COMPONENTS}')
    source = srgb_to_lab(np.clip(image, 0.0, 1.0))

    def run(ops):
        lab = source.copy()
        rng = np.random.default_rng(program.seed)
        for op in ops:
            if op.component in program.exclude:
                continue                       # a protected vignette, grain or sharpness is not applied at all
            OPS[op.name][0](lab, op.params(), rng)
        return lab

    if program.identity:
        return np.clip(image, 0.0, 1.0)
    extra = program.ops
    if len(program.presets) == 2:
        lab = (1 - program.blend) * run(_steps(program, program.presets[0]) + extra) + program.blend * run(_steps(program, program.presets[1]) + extra)
    else:
        lab = run([step for preset in program.presets for step in _steps(program, preset)] + extra)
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
LANGS = {'en': _EN, 'ru': _RU}


def render(program, lang='en', variant=0):
    """-> {'edit': ..., 'not': ..., 'note': ...}: the fields of the prompt for the program (empty strings when there is nothing to say)."""
    t = LANGS[lang]
    if program.identity:
        edit = t['identity'][variant % len(t['identity'])]
    else:
        names = list(program.presets)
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
    kind = kind or rng.choice(['identity', 'preset', 'preset', 'preset_ops', 'blend', 'ops'])
    names = sorted(PRESETS)
    program = Program(seed=int(rng.integers(0, 2 ** 31)))
    if kind == 'identity':
        return program
    if kind in ('preset', 'preset_ops'):
        program.presets = [str(rng.choice(names))]
    elif kind == 'blend':
        program.presets = [str(n) for n in rng.choice(names, size=2, replace=False)]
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
    if len(program.presets) == 2:
        return key('|'.join(sorted(program.presets)))
    return bool(program.presets and program.ops and any(key(f'{program.presets[0]}+{op.name}') for op in program.ops))


# ------------------------------------------------------------------------------------------------------------------ ImageMagick
def imagemagick_command(program, source, target):
    """The ``convert`` command line for the operations of a program that ImageMagick has (saturation, contrast, exposure): a preset made only
    of these, or extra operations of these kinds. Raises ValueError for anything else (use the exact teacher)."""
    ops = [step for preset in program.presets[:1] for step in _steps(program, preset)] + program.ops
    args = ['convert', str(source)]
    for op in ops:
        if op.name == 'saturation':
            args += ['-modulate', f'100,{100 * (1 + op.value):.0f},100']
        elif op.name == 'contrast':
            args += ['-sigmoidal-contrast' if op.value > 0 else '+sigmoidal-contrast', f'{1 + 8 * abs(op.value):.2f},50%']
        elif op.name == 'exposure':
            args += ['-colorspace', 'RGB', '-evaluate', 'Multiply', f'{2 ** op.value:.4f}', '-colorspace', 'sRGB']
        else:
            raise ValueError(f'ImageMagick has no command for {op.name!r} here')
    return args + ['-depth', '8', str(target)]


def run_imagemagick(program, source, target):
    if shutil.which('convert') is None:
        raise RuntimeError('ImageMagick (convert) is not installed')
    subprocess.run(imagemagick_command(program, source, target), check=True, capture_output=True)
    return target


# ------------------------------------------------------------------------------------------------------------------ pairs
def write_pair(directory, name, source, program, lang, variant=0):
    """Writes x.png and y.png (lossless, 8 bit sRGB) and the line of the manifest; returns the record."""
    from PIL import Image
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = execute(program, source)
    to8 = lambda a: np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(to8(source)).save(directory / f'{name}_x.png')
    Image.fromarray(to8(result)).save(directory / f'{name}_y.png')
    record = {'name': name, 'teacher': VERSION, 'lang': lang, 'fields': render(program, lang, variant), 'program': program.to_dict()}
    with (directory / 'manifest.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    return record
