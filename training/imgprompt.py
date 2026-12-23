"""The prompt of v0id-img: the layout of ``ids``, the statistics of the source image as quantized tokens and as a
continuous vector, and the candidate slots of the n-gram bank. numpy only: it runs in the data pipeline, not on the GPU.

Layout (``cfg.prompt``): ``<|im_start|>`` then a marker and the (cut) text of every enabled field in the order scene, edit, not, note, then
``<|im_end|>`` and PAD up to ``text_len``; then the block of the statistics (100 tokens) at fixed positions ``text_len ... length - 1``.
"""
import math

import numpy as np

from . import chatml as C

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
SAT_PERCENTILES = (5, 50, 95)
FINE_BINS, COARSE_BINS, CUBE = 64, 16, 8
THUMB = 32
LEVELS = C.IMG_BINS                                     # 32 quantization levels
# (group name, number of values): the order of the block
GROUPS = (('lum', 7), ('r', 7), ('g', 7), ('b', 7), ('mean', 3), ('std', 3), ('wb', 2), ('sat', 3), ('hl', 16), ('ha', 16), ('hb', 16))
N_SCALARS = 39                                          # the groups before the histograms
VECTOR_DIM = N_SCALARS + 3 * FINE_BINS + CUBE ** 3 + THUMB * THUMB * 3          # 3815
LAB_RANGES = ((0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0))


# ------------------------------------------------------------------------------------------------------------------ colour
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lab(rgb):
    """sRGB in [0, 1], [..., 3] -> CIE Lab (D65), [..., 3]."""
    rgb = np.asarray(rgb, np.float64)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _M.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# ------------------------------------------------------------------------------------------------------------------ statistics
def _histogram(values, lo, hi, bins):
    counts = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))[0]
    return counts / max(1, values.size)


def image_stats(image):
    """Statistics of a source image: uint8 or float [H, W, 3] in sRGB. -> dict of numpy arrays (all values already scaled to u in [0, 1]
    where the block quantizes them), computed from the image alone."""
    rgb = np.asarray(image)
    rgb = rgb.astype(np.float64) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float64)
    rgb = np.clip(rgb, 0.0, 1.0)
    flat = rgb.reshape(-1, 3)
    lab = srgb_to_lab(flat)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    pct = lambda v: np.percentile(v, PERCENTILES)
    mean = flat.mean(0)
    gains = np.log2(np.maximum(mean[[0, 2]], 1e-6) / max(mean[1], 1e-6))
    scalars = {
        'lum': pct(lab[:, 0] / 100.0), 'r': pct(flat[:, 0]), 'g': pct(flat[:, 1]), 'b': pct(flat[:, 2]),
        'mean': np.array([lab[:, 0].mean() / 100.0, (lab[:, 1].mean() + 128) / 255.0, (lab[:, 2].mean() + 128) / 255.0]),
        'std': np.minimum(lab.std(0) / 64.0, 1.0),
        'wb': (np.clip(gains, -1.0, 1.0) + 1.0) / 2.0,
        'sat': np.minimum(np.percentile(chroma, SAT_PERCENTILES) / 128.0, 1.0),
    }
    fine = [_histogram(lab[:, c], *LAB_RANGES[c], FINE_BINS) for c in range(3)]
    cube = np.histogramdd(np.stack([np.clip(lab[:, c], *LAB_RANGES[c]) for c in range(3)], -1), bins=CUBE, range=LAB_RANGES)[0] / flat.shape[0]
    h, w = rgb.shape[:2]
    ys, xs = np.linspace(0, h, THUMB + 1).astype(int), np.linspace(0, w, THUMB + 1).astype(int)
    thumb = np.array([[rgb[ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)].mean((0, 1)) for j in range(THUMB)] for i in range(THUMB)])
    return {'scalars': scalars, 'fine': np.stack(fine), 'cube': cube, 'thumb': thumb}


def coarse(fine):
    """The 16-bin histograms of the block: sums of four neighbouring bins of the 64-bin ones."""
    return fine.reshape(3, COARSE_BINS, FINE_BINS // COARSE_BINS).sum(-1)


def mass_level(m):
    """u of a histogram bin with mass m: ln(1 + 255 m) / ln 256."""
    return np.log1p(255.0 * np.asarray(m)) / math.log(256.0)


def quantize(u):
    """round(31 u), u in [0, 1] -> level 0..31."""
    return np.rint(31.0 * np.clip(np.asarray(u, np.float64), 0.0, 1.0)).astype(np.int64)


def group_values(stats):
    """The u values of the 87 slots of the block, group by group, in the order of GROUPS."""
    s, hist = stats['scalars'], mass_level(coarse(stats['fine']))
    values = [s['lum'], s['r'], s['g'], s['b'], s['mean'], s['std'], s['wb'], s['sat'], hist[0], hist[1], hist[2]]
    for (name, count), v in zip(GROUPS, values):
        assert len(v) == count, name
    return values


def stat_block_ids(stats):
    """<|vg_stats|>, 11 x (group marker + its values as <|bin_k|>), <|vg_stats_end|>: 100 ids."""
    ids = [C.VG_STATS]
    for marker, values in zip(C.STAT_GROUP_IDS, group_values(stats)):
        ids.append(marker)
        ids.extend((C.BIN_FIRST + quantize(values)).tolist())
    ids.append(C.VG_STATS_END)
    return np.array(ids, np.int64)


def stat_vector(stats):
    """The continuous s(x) (3815 numbers): 39 scalars (u of the groups before the histograms), the Lab histograms 3 x 64 (sqrt of the mass),
    the 8 x 8 x 8 Lab histogram (sqrt of the mass) and the 32 x 32 RGB thumbnail minus 0.5."""
    s = stats['scalars']
    scalars = np.concatenate([s[k] for k in ('lum', 'r', 'g', 'b', 'mean', 'std', 'wb', 'sat')])
    assert scalars.size == N_SCALARS
    vector = np.concatenate([scalars, np.sqrt(stats['fine']).ravel(), np.sqrt(stats['cube']).ravel(), (stats['thumb'] - 0.5).ravel()])
    assert vector.size == VECTOR_DIM
    return vector.astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------ the ids
def block_length():
    return 2 + sum(count for _, count in GROUPS) + len(GROUPS)


assert block_length() == 100


def build_ids(tokenizer, prompt, fields, stats_ids=None):
    """ids [prompt.length] int64. fields: {'scene', 'edit', 'not', 'note'} -> text (a missing or None field is empty, a disabled one is ignored).
    The text of a field is cut to its budget. stats_ids: the block from stat_block_ids (required when prompt.stats.tokens)."""
    ids = [C.IM_START]
    markers = {'scene': C.VG_SCENE, 'edit': C.VG_EDIT, 'not': C.VG_NOT, 'note': C.VG_NOTE}
    for name in prompt.enabled:
        ids.append(markers[name])
        ids.extend(C.enc(tokenizer, C.strip(fields.get(name) or ''))[:prompt.fields[name]])
    ids.append(C.IM_END)
    assert len(ids) <= prompt.text_len, (len(ids), prompt.text_len)
    ids.extend([C.PAD] * (prompt.text_len - len(ids)))
    if prompt.stats.tokens:
        if stats_ids is None or len(stats_ids) != prompt.stats_len:
            raise ValueError('the prompt needs the statistics block (stat_block_ids)')
        ids.extend(np.asarray(stats_ids).tolist())
    return np.array(ids, np.int64)


def pad_mask(ids, prompt):
    """True at the PAD positions of the text part (after <|im_end|>)."""
    ids = np.asarray(ids)
    mask = np.zeros(ids.shape, bool)
    mask[..., :prompt.text_len] = ids[..., :prompt.text_len] == C.PAD
    return mask


def valid_text_mask(ids, prompt):
    """True from the first field marker to <|im_end|> inclusive (the positions pooled in the alignment loss)."""
    ids = np.asarray(ids)
    mask = np.zeros(ids.shape, bool)
    for row in np.ndindex(ids.shape[:-1]):
        end = int(np.nonzero(ids[row][:prompt.text_len] == C.IM_END)[0][0])
        mask[row][1:end + 1] = True
    return mask


def field_spans(ids, prompt):
    """{field: (start, end)} of the text of every enabled field (markers excluded) in one ids row."""
    markers = {'scene': C.VG_SCENE, 'edit': C.VG_EDIT, 'not': C.VG_NOT, 'note': C.VG_NOTE}
    ids = np.asarray(ids)
    end_text = int(np.nonzero(ids[:prompt.text_len] == C.IM_END)[0][0])
    marks = [(name, int(np.nonzero(ids[:prompt.text_len] == markers[name])[0][0])) for name in prompt.enabled]
    spans = {}
    for i, (name, at) in enumerate(marks):
        spans[name] = (at + 1, marks[i + 1][1] if i + 1 < len(marks) else end_text)
    return spans


# ------------------------------------------------------------------------------------------------------------------ the bank
def compress_vocabulary(tokenizer):
    """-> (lookup [vocab] int64, the size of the compressed vocabulary): ``CompressedTokenizer`` of deepseek-ai/Engram. Texts equal after NFKC, NFD, accent
    stripping, lower case and collapsing spaces share an id; a token that is not valid UTF-8 keeps its own piece as the key."""
    from tokenizers import Regex, normalizers
    sentinel = ''
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r'[ \t\r\n]+'), ' '), normalizers.Replace(Regex(r'^ $'), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, ' ')])
    vocab = tokenizer.get_vocab_size()
    keys, lookup, new_tokens = {}, np.empty(vocab, np.int64), 0
    for tid in range(vocab):
        text = tokenizer.decode([tid], skip_special_tokens=False)
        if '�' in text:
            key = tokenizer.id_to_token(tid)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        if key not in keys:
            keys[key], new_tokens = new_tokens, new_tokens + 1
        lookup[tid] = keys[key]
    return lookup, new_tokens


class BankHasher:
    """The addressing of the n-gram bank: the compression of the vocabulary and the multiplicative XOR hash of Engram (``CompressedTokenizer``
    and ``NgramHashMapping`` of deepseek-ai/Engram, engram_demo_v1.py), for one layer: the bank is shared by all blocks.

    Token ids are first mapped to ids of a compressed vocabulary (texts equal after NFKC, NFD, accent stripping, lower case and collapsing
    spaces share an id; a token that is not valid UTF-8 keeps its own piece as the key). ``mix_n(j) = XOR_k(id_{j-k} * a_k)`` with odd
    multipliers a_k drawn from ``default_rng(seed + 10007 * layer)``; the head h of the order n takes ``mix % p_{n,h}`` with the distinct primes
    of ``head_sizes``; the flat slot is the offset of the head plus that."""
    def __init__(self, tokenizer, bank, layer=0):
        from model.config import head_sizes
        lookup, new_tokens = compress_vocabulary(tokenizer)
        self.lookup, self.compressed_size, self.bank = lookup, new_tokens, bank
        half = max(1, (np.iinfo(np.int64).max // new_tokens) // 2)
        draw = np.random.default_rng(bank.seed + 10007 * layer).integers(0, half, size=(max(bank.orders),), dtype=np.int64)
        self.multipliers = draw * 2 + 1
        self.sizes = head_sizes(bank)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)


def bank_slots(ids, hasher, prompt):
    """The candidate slots C of one sample: sorted unique flat slots. n-grams are taken inside every field separately; a window that holds a
    special token (markers, <|im_end|>, PAD, the statistics block) is skipped."""
    ids = np.asarray(ids, np.int64)
    special, orders = len(C.SPECIAL_TOKENS), hasher.bank.orders
    slots = []
    for start, end in field_spans(ids, prompt).values():
        tokens = ids[start:end]
        for j in range(len(tokens)):
            for oi, n in enumerate(orders):
                if j - n + 1 < 0 or (tokens[j - n + 1:j + 1] < special).any():
                    continue
                head0 = oi * hasher.bank.heads_per_order
                compressed = hasher.lookup[tokens[j - n + 1:j + 1]]
                mix = 0
                for k in range(n):
                    mix ^= int(compressed[n - 1 - k]) * int(hasher.multipliers[k])
                for h in range(hasher.bank.heads_per_order):
                    slots.append(int(hasher.offsets[head0 + h]) + mix % hasher.sizes[head0 + h])
    return np.unique(np.array(slots, np.int64)) if slots else np.zeros(0, np.int64)


def pad_slots(rows, size):
    """Candidate lists of a batch -> int64 [B, size] padded with -1."""
    out = np.full((len(rows), size), -1, np.int64)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row[:size]
    return out


# ------------------------------------------------------------------------------------------------------------------ the visual bank
MASK64 = (1 << 64) - 1


def mix64(x):
    """The finalizer of splitmix64 (model/vbank.py does the same on tensors)."""
    x &= MASK64
    x ^= x >> 30
    x = (x * 0xbf58476d1ce4e5b9) & MASK64
    x ^= x >> 27
    x = (x * 0x94d049bb133111eb) & MASK64
    return x ^ (x >> 31)


class VGramHasher:
    """The n-grams of the command for the visual bank: the compressed vocabulary of the text bank and the quotas of ``vbank.fields``."""
    def __init__(self, tokenizer, vbank):
        self.lookup, _ = compress_vocabulary(tokenizer)
        self.vbank = vbank


def command_grams(ids, hasher, prompt):
    """The hashes of the n-grams of the command of one sample: int64 [vbank.grams], -1 where a field has fewer n-grams than its quota. Per field, in the order of
    the prompt: the whole field, its bigrams, its trigrams (a window with a special token is skipped); the first ``quota`` of them. A hash is non-negative, depends
    on the field, the length of the window and the compressed ids of its tokens, and nothing else."""
    from model.config import FIELD_ORDER
    ids, special, spans = np.asarray(ids, np.int64), len(C.SPECIAL_TOKENS), field_spans(ids, prompt)
    out = []
    for slot, name in enumerate(FIELD_ORDER):
        quota = hasher.vbank.fields.get(name, 0)
        if not quota:
            continue
        grams = []
        if name in spans:
            tokens = ids[spans[name][0]:spans[name][1]]
            windows = [(0, len(tokens))] if len(tokens) else []
            windows += [(j, j + n) for n in (2, 3) for j in range(len(tokens) - n + 1)]
            for start, end in windows:
                if (tokens[start:end] < special).any():
                    continue
                h = mix64(hasher.vbank.seed * 31 + slot + 1)
                h = mix64(h ^ (end - start))
                for compressed in hasher.lookup[tokens[start:end]]:
                    h = mix64(h ^ (int(compressed) + 1))
                grams.append(h & ((1 << 63) - 1))
        out.extend(grams[:quota] + [-1] * (quota - len(grams[:quota])))
    return np.array(out, np.int64)
