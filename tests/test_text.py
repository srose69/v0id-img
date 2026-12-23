"""The C text layer (tokenizer, chat prompt, streaming detokenizer, sampler) against the Python implementations."""
import copy
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from training import chatml as C
from training import data as D
from .conftest import ROOT

SRC = ROOT / 'text' / 'c'
EOS = C.EOS
SPECIALS = len(C.SPECIAL_TOKENS)
ROLE_INDEX = {role: i for i, role in enumerate(C.ROLES)}


class Msg(ctypes.Structure):
    _fields_ = [('role', ctypes.c_int), ('text', ctypes.c_char_p), ('len', ctypes.c_size_t), ('reasoning', ctypes.c_char_p),
                ('reasoning_len', ctypes.c_size_t), ('n_calls', ctypes.c_int), ('calls', ctypes.POINTER(ctypes.c_char_p)),
                ('call_lens', ctypes.POINTER(ctypes.c_size_t))]


class Stream(ctypes.Structure):
    _fields_ = [('pending', ctypes.c_uint8 * 4), ('n', ctypes.c_int)]


class Sampling(ctypes.Structure):
    _fields_ = [('temperature', ctypes.c_float), ('top_p', ctypes.c_float), ('top_k', ctypes.c_int)]


class Rng(ctypes.Structure):
    _fields_ = [('s', ctypes.c_uint64 * 4)]


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not cc:
        pytest.skip('needs a C compiler')
    out = tmp_path_factory.mktemp('text') / 'libv0id_text.so'
    done = subprocess.run([cc, '-O2', '-Wall', '-Wextra', '-Werror', '-std=c99', '-pedantic', '-shared', '-fPIC',
                           *os.environ.get('V0ID_TEXT_CFLAGS', '').split(), str(SRC / 'v0id_text.c'), '-o', str(out), '-lm'], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    lib = ctypes.CDLL(str(out))
    vp, i32p = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)
    lib.v0t_load.restype = vp
    lib.v0t_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.v0t_free.argtypes = [vp]
    lib.v0t_vocab_size.argtypes = [vp]
    lib.v0t_max_token_bytes.argtypes = [vp]
    lib.v0t_encode.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t, i32p, ctypes.c_int]
    lib.v0t_decode.restype = ctypes.c_size_t
    lib.v0t_decode.argtypes = [vp, i32p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.v0t_chat_prompt.argtypes = [vp, ctypes.POINTER(Msg), ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, i32p, ctypes.c_int]
    lib.v0t_stream_push.restype = ctypes.c_size_t
    lib.v0t_stream_push.argtypes = [vp, ctypes.POINTER(Stream), ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    lib.v0t_stream_flush.restype = ctypes.c_size_t
    lib.v0t_stream_flush.argtypes = [ctypes.POINTER(Stream), ctypes.c_char_p, ctypes.c_size_t]
    lib.v0t_rng_seed.argtypes = [ctypes.POINTER(Rng), ctypes.c_uint64]
    lib.v0t_rng_next.restype = ctypes.c_uint64
    lib.v0t_rng_next.argtypes = [ctypes.POINTER(Rng)]
    lib.v0t_rng_uniform.restype = ctypes.c_double
    lib.v0t_rng_uniform.argtypes = [ctypes.POINTER(Rng)]
    lib.v0t_sample.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, i32p, ctypes.c_int, Sampling, ctypes.POINTER(Rng)]
    lib.v0t_default_banned.argtypes = [i32p]
    return lib


CORPUS = ['hello there my friend, how are you today? I\'m fine, they\'ll say we\'ve done it.', 'привет, как дела? всё хорошо, спасибо!',
          'The year 2024 had 366 days; 12:30 PM, 3.14159 and 1,000,000.', 'def f(x):\n    return x * 2  # comment\n\n\nprint(f(21))',
          '日本語のテキストと中文文本，还有한국어 텍스트.', 'emoji 😀🎉 and accents: café naïve Zürich, Ελληνικά, العربية, עברית',
          "I'd you'd he'd she'd we'd they'd it's he's I'm you're we're they've I've you'll he'll don't can't won't", "isn't wasn't 's 't 'd 'm 're 've 'll again",
          'tabs\tand   multiple   spaces\r\nwindows lines\n\n  indented', 'URL https://example.com/a?b=c&d=e#f and email a.b@c.org']


@pytest.fixture(scope='module')
def trained():
    return D.train_tokenizer(CORPUS * 12, 700)


def load(lib, tok_json):
    raw = tok_json.encode()
    handle = lib.v0t_load(raw, len(raw))
    assert handle
    return handle


@pytest.fixture(scope='module')
def tok(lib, trained):
    return load(lib, trained.to_str())


def encode(lib, tok, text):
    raw = text.encode()
    cap = len(raw) + 8
    out = (ctypes.c_int32 * cap)()
    n = lib.v0t_encode(tok, raw, len(raw), out, cap)
    assert 0 <= n <= cap
    return list(out[:n])


def decode(lib, tok, ids):
    arr = (ctypes.c_int32 * max(1, len(ids)))(*ids)
    cap = len(ids) * (lib.v0t_max_token_bytes(tok) + 3) + 8
    buf = ctypes.create_string_buffer(cap)
    n = lib.v0t_decode(tok, arr, len(ids), buf, cap)
    assert n <= cap
    return buf.raw[:n]


ALPHABET = list('abcXYZ019 \t\n\r\x0b\x0c.,!?\'"-_/\\()[]{}<>@#$%^&*+=~`|:;') + [' ', ' ', '　', '\u0085', 'é', 'ñ', 'ß', 'я', 'Ж', 'ё', 'λ', '中', '日', 'の', '한',
                                                                             '😀', '🎉', '́', '٣', '٣', '²', '½', 'Ⅻ', '​', '­', '�', '\x00', '\x1f',
                                                                             "'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "'S", ' ', '  ']

ALPHABET += ['\ufeff', '\u180e', '\u2028', '\u000b', '\u001c']


def random_strings(count, seed=0):
    rng = random.Random(seed)
    for _ in range(count):
        yield ''.join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 40)))


FIXED = ['', ' ', '  ', '\n', ' \n ', 'a', 'a b', 'a  b', 'a   b', ' a', '  a', 'a ', 'a  ', "don't can't I'm we're they've you'll he'd it's", "DON'T 'S",
         '123 4567', 'a1b2', ' 12', '!!! ??? ...', 'x\n\ny', 'x \n\n y', 'tab\t\tsep', ' x', 'x  y', 'çà et là', 'Привет мир', 'one,two;three',
         '😀😀😀', 'a😀b', '(((', "'", "''", "'s'", 'end \n']


def test_encode_matches_the_tokenizers_library(lib, tok, trained):
    mismatches = []
    for text in FIXED + CORPUS + list(random_strings(4000)):
        want = trained.encode(text, add_special_tokens=False).ids
        got = encode(lib, tok, text)
        if want != got:
            mismatches.append((text, want, got))
    assert not mismatches, mismatches[:3]


def test_encode_handles_long_words_and_repeats_quickly(lib, tok, trained):
    for text in ['a' * 20000, 'ab' * 10000, ' ' * 5000 + 'x', 'привет' * 3000, ('word ' * 4000)]:
        assert encode(lib, tok, text) == trained.encode(text, add_special_tokens=False).ids


def test_encode_rejects_invalid_utf8_and_reports_a_truncated_output(lib, tok):
    out = (ctypes.c_int32 * 4)()
    assert lib.v0t_encode(tok, b'ab\xff', 3, out, 4) == -1
    assert lib.v0t_encode(tok, b'\xc0\x80', 2, out, 4) == -1          # overlong
    assert lib.v0t_encode(tok, b'\xed\xa0\x80', 3, out, 4) == -1      # surrogate
    assert lib.v0t_encode(tok, b'hello there my friend', 21, out, 1) > 1   # more ids than the cap


def test_special_token_spellings_in_text_are_plain_text(lib, tok, trained):
    for text in ['<|im_end|>', '<think> hi </think>', '<|im_start|><|endoftext|><tool_call>', '<|fim_middle|>']:
        ids = encode(lib, tok, text)
        assert ids == trained.encode(text, add_special_tokens=False).ids and all(i >= SPECIALS for i in ids)


def test_decode_matches_the_tokenizers_library_including_broken_utf8(lib, tok, trained):
    rng = random.Random(3)
    vocab = trained.get_vocab_size()
    for _ in range(1500):
        ids = [rng.randrange(0, vocab) for _ in range(rng.randint(0, 12))]
        want = trained.decode(ids, skip_special_tokens=False).encode()          # a special token decodes to its spelling
        assert decode(lib, tok, ids) == want, ids
    for text in FIXED + CORPUS:
        ids = trained.encode(text, add_special_tokens=False).ids
        assert decode(lib, tok, ids).decode() == text


def test_the_stream_emits_whole_characters_and_equals_decode(lib, tok, trained):
    rng = random.Random(5)
    vocab = trained.get_vocab_size()
    for case in range(600):
        if case % 2:
            ids = trained.encode(''.join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 30))), add_special_tokens=False).ids
        else:
            ids = [rng.randrange(0, vocab) for _ in range(rng.randint(1, 10))]
        st = Stream()
        cap = lib.v0t_max_token_bytes(tok) + 16
        buf = ctypes.create_string_buffer(cap)
        text = b''
        for i in ids:
            n = lib.v0t_stream_push(tok, ctypes.byref(st), i, buf, cap)
            piece = buf.raw[:n]
            piece.decode()                                    # never half a character
            text += piece
        n = lib.v0t_stream_flush(ctypes.byref(st), buf, cap)
        text += buf.raw[:n]
        assert text == decode(lib, tok, ids), ids


def random_chat(rng, words):
    """A random conversation for the chat prompt: (messages, tools text or None, effort, cap). It ends with a user or tool message."""
    pad = lambda text: rng.choice(['', '', ' ', '\n', ' \t\r\n\x0b\x0c', '\u00a0', '\u2003']) + text + rng.choice(['', '', '\n\n', ' ', '\u00a0'])
    sentence = lambda: ' '.join(rng.choice(words) for _ in range(rng.randint(1, 4)))
    count = rng.randint(1, 6)
    roles = [rng.choice(C.ROLES) for _ in range(count - 1)] + [rng.choice(['user', 'tool'])]
    messages = []
    for role in roles:
        message = {'role': role, 'content': pad(sentence()) if role == 'assistant' else sentence()}
        if role == 'assistant':
            if rng.random() < .5:
                message['reasoning'] = pad(sentence())
            if rng.random() < .4:
                message['tool_calls'] = [C.format_tool_call(rng.choice(['search', 'f', 'get_weather']), {'q': sentence(), 'n': rng.randint(0, 9)}) for _ in range(rng.randint(1, 2))]
        messages.append(message)
    if rng.random() < .05:
        messages[-1]['content'] = rng.choice(['', ' \t\n', '\x0b'])                 # nothing to answer
    tools = C.format_tool_specs([{'name': 'search', 'description': sentence(), 'parameters': {'type': 'object'}}]) if rng.random() < .3 else None
    return messages, tools, rng.choice(C.EFFORTS), rng.choice([5, 20, 60, 100, 160, 250, 400, 1200])


def chat(lib, tok, messages, cap_tokens, effort='high', tools=None, out_cap=4096):
    keep = []

    def raw(text):
        b = (text or '').encode()
        keep.append(b)
        return b
    c_msgs = []
    for m in messages:
        calls = [raw(call) for call in m.get('tool_calls', [])]
        call_arr = (ctypes.c_char_p * max(1, len(calls)))(*calls)
        lens = (ctypes.c_size_t * max(1, len(calls)))(*[len(c) for c in calls])
        keep.extend([call_arr, lens])
        text, reasoning = raw(m['content']), m.get('reasoning')
        c_msgs.append(Msg(ROLE_INDEX[m['role']], text, len(text), raw(reasoning) if reasoning is not None else None,
                          len(reasoning.encode()) if reasoning is not None else 0, len(calls), call_arr, lens))
    arr = (Msg * len(messages))(*c_msgs)
    out = (ctypes.c_int32 * out_cap)()
    spec = tools.encode() if tools else None
    n = lib.v0t_chat_prompt(tok, arr, len(messages), C.EFFORTS.index(effort), spec, len(spec) if spec else 0, cap_tokens, out, out_cap)
    return n, list(out[:n]) if n > 0 else None


def test_chat_prompt_matches_the_python_reference_with_and_without_truncation(lib, tok, trained):
    rng = random.Random(11)
    words = CORPUS + ['ok', 'да', 'что?', 'a' * 90, 'привет ' * 30, '😀' * 25, '日本語' * 20, 'x', '<|im_end|>', '<think>']
    outcomes = {'ok': 0, 'error': 0}
    for _ in range(700):
        messages, tools, effort, cap = random_chat(rng, words)
        try:
            want = C.chat_prompt(messages, trained, cap, tools, effort)
        except ValueError:
            want = None
        n, got = chat(lib, tok, messages, cap, effort, tools)
        if want is None:
            assert n < 0, (messages, cap, effort)
            outcomes['error'] += 1
        else:
            assert got == want, (messages, cap, effort, tools)
            outcomes['ok'] += 1
    assert outcomes['ok'] > 300 and outcomes['error'] > 30                          # both the prompts and the refusals were exercised


def test_chat_prompt_errors(lib, tok):
    assert chat(lib, tok, [{'role': 'assistant', 'content': 'hi'}], 100)[0] == -4
    assert chat(lib, tok, [{'role': 'user', 'content': '  \t\n'}], 100)[0] == -5
    assert chat(lib, tok, [{'role': 'user', 'content': 'hello there'}], 4)[0] == -3          # not even the system turn fits
    assert chat(lib, tok, [{'role': 'user', 'content': 'hello there my friend'}], 400, out_cap=3)[0] == -3
    assert chat(lib, tok, [{'role': 'user', 'content': 'hi'}], 100, effort='high')[0] > 0


def test_the_generated_special_token_blocks_are_up_to_date():
    """The C text layer gets its token ids and chat format strings from training/chatml.py (python text/gen_specials.py)."""
    done = subprocess.run([sys.executable, str(ROOT / 'text' / 'gen_specials.py'), '--check'], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_old_merges_format_loads_the_same(lib, trained):
    data = json.loads(trained.to_str())
    old = copy.deepcopy(data)
    old['model']['merges'] = [' '.join(pair) for pair in data['model']['merges']]
    a, b = load(lib, json.dumps(data)), load(lib, json.dumps(old))
    for text in CORPUS:
        assert encode(lib, a, text) == encode(lib, b, text)
    assert lib.v0t_load(b'{"model": {}}', 13) is None and lib.v0t_load(b'not json', 8) is None


# ---------------------------------------------------------------- sampler
def xoshiro(seed):
    """Independent reference of the generator, in Python integers."""
    mask = (1 << 64) - 1

    def splitmix(x):
        x = (x + 0x9E3779B97F4A7C15) & mask
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return x, z ^ (z >> 31)

    s, x = [], seed
    for _ in range(4):
        x, z = splitmix(x)
        s.append(z)
    rotl = lambda v, k: ((v << k) | (v >> (64 - k))) & mask
    while True:
        result = (rotl((s[1] * 5) & mask, 7) * 9) & mask
        t = (s[1] << 17) & mask
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
        yield result


def test_the_random_stream_is_xoshiro256_starstar_over_splitmix64(lib):
    for seed in (0, 1, 42, 2 ** 63 + 5):
        rng, ref = Rng(), xoshiro(seed)
        lib.v0t_rng_seed(ctypes.byref(rng), seed)
        assert [lib.v0t_rng_next(ctypes.byref(rng)) for _ in range(20)] == [next(ref) for _ in range(20)]
    rng, ref = Rng(), xoshiro(7)
    lib.v0t_rng_seed(ctypes.byref(rng), 7)
    for _ in range(50):
        assert lib.v0t_rng_uniform(ctypes.byref(rng)) == (next(ref) >> 11) / 2.0 ** 53


def draw(lib, logits, banned, temperature, top_p, top_k, rng):
    arr = (ctypes.c_float * len(logits))(*logits)
    ban = (ctypes.c_int32 * max(1, len(banned)))(*banned)
    return lib.v0t_sample(arr, len(logits), ban, len(banned), Sampling(temperature, top_p, top_k), ctypes.byref(rng))


def reference_distribution(logits, banned, temperature, top_p, top_k):
    """The candidate probabilities of chat.sample, spelled out."""
    z = np.array(logits, np.float32)
    z[banned] = -np.inf
    z = z / np.float32(temperature)
    order = sorted(range(len(z)), key=lambda i: (-z[i], i))
    cand = [i for i in order if np.isfinite(z[i])]
    cand = cand[:top_k] if 0 < top_k < len(z) else cand
    p = np.exp(np.array([z[i] for i in cand], np.float64) - z[cand[0]])
    p /= p.sum()
    keep = (np.cumsum(p) - p) < top_p
    keep[0] = True
    cand, p = np.array(cand)[keep], p[keep]
    return dict(zip(cand.tolist(), (p / p.sum()).tolist()))


def test_greedy_is_argmax_over_the_allowed_ids_with_the_lowest_id_on_ties(lib):
    rng = Rng()
    lib.v0t_rng_seed(ctypes.byref(rng), 1)
    gen = np.random.default_rng(0)
    for _ in range(200):
        logits = gen.standard_normal(300).astype(np.float32) * 3
        logits[7] = logits[200] = logits.max() + 1             # a tie at the top
        banned = sorted(gen.choice(300, 6, replace=False).tolist())
        z = logits.copy()
        z[banned] = -np.inf
        assert draw(lib, logits.tolist(), banned, 0.0, 0.9, 40, rng) == int(z.argmax())


def test_sampling_follows_the_python_distribution(lib):
    gen = np.random.default_rng(2)
    logits = (gen.standard_normal(80) * 2).astype(np.float32)
    banned = [0, 1, 2, 3, 5, 6]
    for temperature, top_p, top_k in [(0.8, 0.9, 40), (1.0, 1.0, 0), (0.5, 0.6, 10), (1.3, 0.95, 200), (0.8, 0.0, 40)]:
        want = reference_distribution(logits.tolist(), banned, temperature, top_p, top_k)
        rng = Rng()
        lib.v0t_rng_seed(ctypes.byref(rng), 99)
        n = 30000
        counts = {}
        for _ in range(n):
            t = draw(lib, logits.tolist(), banned, temperature, top_p, top_k, rng)
            counts[t] = counts.get(t, 0) + 1
        assert set(counts) <= set(want), (temperature, top_p, top_k)             # nothing outside top-k / top-p / banned
        for token, p in want.items():
            assert abs(counts.get(token, 0) / n - p) < 0.012 + 0.1 * p, (temperature, top_p, top_k, token)


def test_sampling_with_a_large_top_k_and_degenerate_inputs(lib):
    rng = Rng()
    lib.v0t_rng_seed(ctypes.byref(rng), 3)
    logits = [0.1 * i for i in range(500)]
    assert draw(lib, logits, [], 1.0, 1.0, 400, rng) >= 100                      # top-k 400 of 500 (the malloc path)
    assert draw(lib, logits, [], 0.0, 1.0, 400, rng) == 499
    assert draw(lib, [1.0, 2.0], [0, 1], 0.8, 0.9, 40, rng) == -1                # everything banned
    assert draw(lib, [1.0, float('nan'), 2.0], [], 0.8, 0.9, 40, rng) == -1      # non-finite logits
    assert draw(lib, [1.0, float('inf')], [], 0.0, 0.9, 40, rng) == -1
    many = (ctypes.c_int32 * len(C.banned_ids()))()
    assert lib.v0t_default_banned(many) == len(C.banned_ids()) and list(many[:len(C.banned_ids())]) == C.banned_ids()


def test_top_p_keeps_the_head_whose_mass_before_each_token_is_below_it(lib):
    rng = Rng()
    lib.v0t_rng_seed(ctypes.byref(rng), 8)
    seen = set()
    for _ in range(400):                                     # four equal tokens: 0.25 each; mass before the third is exactly 0.5
        seen.add(draw(lib, [1.0, 1.0, 1.0, 1.0], [], 1.0, 0.5, 0, rng))
    assert seen == {0, 1}
    seen = {draw(lib, [1.0, 1.0, 1.0, 1.0], [], 1.0, 0.51, 0, rng) for _ in range(400)}
    assert seen == {0, 1, 2}
