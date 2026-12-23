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

# What a person would say for a preset, written from its operations and not from its pictures: three phrasings in English and two in Russian, and a short name of the look
# for the texts that combine presets. A text says what the look is, not what the numbers are (the numbers are in the program).
PRESET_TEXTS = {
    'warm_sunset': {          # warmth +0.6, a little saturation and contrast, a light vignette
        'en': ['warm golden sunset look', 'make it glow like the golden hour, richer colours and softly darkened corners', 'warmer evening light, slightly punchier, with a gentle vignette'],
        'ru': ['тёплый закатный вид', 'золотой час: теплее, чуть сочнее, мягкие тёмные края'],
        'short': {'en': 'warm sunset glow', 'ru': 'тёплый закат'}},
    'cool_matte': {           # cooler, lifted blacks, a little less saturated
        'en': ['cool matte look', 'cooler tones with faded, lifted blacks', 'a muted, bluish matte finish, slightly less saturated'],
        'ru': ['холодный матовый вид', 'приглуши цвета, сделай холоднее, а чёрные матовыми'],
        'short': {'en': 'cool matte tones', 'ru': 'холодный матовый тон'}},
    'teal_orange': {          # warm highlights and cool shadows, more contrast, a little more saturation
        'en': ['cinematic teal and orange', 'warm highlights and cool teal shadows, a bit more contrast', 'movie colour grade: orange lights, teal darks'],
        'ru': ['кинематографичный бирюзово-оранжевый', 'тёплые света и холодные тени, чуть контрастнее'],
        'short': {'en': 'teal and orange grade', 'ru': 'бирюзово-оранжевая гамма'}},
    'bw_contrast': {          # no colour at all, strong contrast
        'en': ['contrasty black and white', 'turn it into a punchy monochrome', 'black and white with strong contrast'],
        'ru': ['контрастное чёрно-белое', 'сделай чёрно-белым, с сильным контрастом'],
        'short': {'en': 'contrasty black and white', 'ru': 'контрастное чёрно-белое'}},
    'vivid': {                # more saturation and contrast
        'en': ['vivid colours', 'make it pop: richer colours and more contrast', 'punchy and saturated'],
        'ru': ['яркие сочные цвета', 'добавь сочности и контраста'],
        'short': {'en': 'vivid colours', 'ru': 'яркие цвета'}},
    'film_fade': {            # faded blacks, visible grain, a hint of warmth
        'en': ['faded vintage film look', 'old film stock: washed-out blacks, visible grain, a hint of warmth', 'retro analog photo feel'],
        'ru': ['выцветшая плёнка с зерном', 'ретро-плёнка: блёклые тени, зерно, чуть теплее'],
        'short': {'en': 'faded film', 'ru': 'выцветшая плёнка'}},
    'dramatic': {             # strong contrast, a heavy vignette, crisp, slightly desaturated
        'en': ['dramatic moody look', 'high contrast, crisp details and heavy dark corners', 'make it gritty and intense, with slightly muted colours'],
        'ru': ['драматичный вид', 'резче и контрастнее, сильная виньетка, цвета чуть приглушить'],
        'short': {'en': 'dramatic contrast', 'ru': 'драматичный контраст'}},
    'bright_airy': {          # lifted exposure, soft fade, slightly less saturated
        'en': ['bright and airy', 'lift the exposure for a light, soft, airy feel', 'clean light look with gentle, slightly muted colours'],
        'ru': ['светлый воздушный вид', 'подними экспозицию, чтобы стало мягче и легче'],
        'short': {'en': 'bright airy light', 'ru': 'светлый воздушный тон'}},
}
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


def say_differently(text, rng):
    """The command as a person might type it: the case, a full stop or an exclamation mark, a polite or filler opening. What it says does not change."""
    language = 'ru' if any('а' <= c <= 'я' or c == 'ё' for c in text.lower()) else 'en'
    out = text.rstrip('.!')
    case = int(rng.integers(0, 3))
    out = out.lower() if case == 1 else out[:1].upper() + out[1:] if case == 2 else out
    if rng.random() < 0.4:
        prefix = NOISE_PREFIXES[language][int(rng.integers(0, len(NOISE_PREFIXES[language])))]
        out = prefix + out
    return out + NOISE_ENDINGS[int(rng.integers(0, len(NOISE_ENDINGS)))]


def _extras(t, program):
    return [t[op.name].format(v=op.value, hex=op.hex) for op in program.ops]


def _edit_texts(program):
    """-> [(language, the command)]: how a program is said, several ways. The identity: the four phrases; a preset alone: its five texts; a preset with operations: three of its
    texts and the operations after them; two presets: the numbers and two natural phrasings; operations alone: one text per language."""
    en, ru = LANGS['en'], LANGS['ru']
    if program.identity:
        return [('en', p) for p in en['identity']] + [('ru', p) for p in ru['identity']]
    names = list(program.presets)
    then = lambda lang: ', ' + LANGS[lang]['then'] + ' '
    if len(names) == 2:
        a, b, w = names[0], names[1], program.blend
        shorts = {lang: [PRESET_TEXTS[n]['short'][lang] for n in names] for lang in ('en', 'ru')}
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
        texts = PRESET_TEXTS[names[0]]
        if not program.ops:
            return [('en', t) for t in texts['en']] + [('ru', t) for t in texts['ru']]
        chosen = [('en', texts['en'][0]), ('en', texts['en'][1]), ('ru', texts['ru'][0])]
        return [(lang, then(lang).join([text] + _extras(LANGS[lang], program))) for lang, text in chosen]
    return [(lang, then(lang).join(_extras(LANGS[lang], program))) for lang in ('en', 'ru')]


def variants(program):
    """-> the prompts of a program, each a dict of the fields ``edit`` / ``not`` / ``note`` in one language: 5 for a preset, 4 for the identity, 3 for the rest of the
    programs with a preset, 2 for operations alone. The negation and the strength are said in the language of the command."""
    out = []
    for lang, edit in _edit_texts(program):
        t = LANGS[lang]
        out.append({'edit': edit, 'not': ', '.join(t['not'][c] for c in program.exclude),
                    'note': t['strength'].format(p=round(100 * program.strength)) if program.strength < 1.0 else ''})
    return out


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
