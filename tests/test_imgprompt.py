"""The prompt of v0id-img: the layout of ids, the block of statistics, the continuous vector, the candidate slots of the bank."""
import numpy as np
import pytest

from model import load_config
from training import chatml as C
from training import data as D
from training import imgprompt as P
from .conftest import ROOT

REF = load_config(ROOT / 'configs/v0id-img-ref.yaml')


@pytest.fixture(scope='module')
def tok():
    texts = ['make it warmer, keep the skin tones', 'сделай теплее', 'a portrait of a girl on a beach at sunset', 'do not touch the sky'] * 8
    return D.train_tokenizer(texts, 600)


@pytest.fixture(scope='module')
def image():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:48, 0:64]
    base = np.stack([x / 64.0, y / 48.0, 0.5 + 0.3 * np.sin(x / 9.0)], -1)
    return np.clip(base + rng.normal(0, 0.02, base.shape), 0, 1)


def test_lab_of_known_colours():
    lab = P.srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(lab[0], [100, 0, 0], atol=0.05)
    np.testing.assert_allclose(lab[1], [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(lab[2], [53.24, 80.09, 67.20], atol=0.1)


def test_the_block_is_100_tokens_in_the_documented_order(image):
    stats = P.image_stats(image)
    block = P.stat_block_ids(stats)
    assert block.shape == (100,) and block[0] == C.VG_STATS and block[-1] == C.VG_STATS_END
    # group markers at the documented offsets, values are <|bin_k|>
    at, seen = 1, []
    for (name, count), marker in zip(P.GROUPS, C.STAT_GROUP_IDS):
        assert block[at] == marker
        values = block[at + 1:at + 1 + count]
        assert ((values >= C.BIN_FIRST) & (values < C.BIN_FIRST + 32)).all()
        seen.append(count)
        at += 1 + count
    assert sum(seen) == 87 and at == 99


def test_quantization_levels_and_mass_scale():
    assert P.quantize([0.0, 1.0, 0.5, -1, 2]).tolist() == [0, 31, 16, 0, 31]
    assert P.mass_level(0.0) == 0 and abs(P.mass_level(1.0) - 1.0) < 1e-12
    # histograms: the 64-bin masses sum to 1 per channel and the 16-bin ones are sums of four bins
    stats = P.image_stats(np.full((8, 8, 3), 0.5))
    np.testing.assert_allclose(stats['fine'].sum(-1), 1.0)
    np.testing.assert_allclose(P.coarse(stats['fine']).sum(-1), 1.0)
    np.testing.assert_allclose(stats['cube'].sum(), 1.0)


def test_continuous_vector_has_the_documented_size(image):
    v = P.stat_vector(P.image_stats(image))
    assert v.shape == (3815,) and v.dtype == np.float32 and P.VECTOR_DIM == 3815
    assert np.isfinite(v).all()


def test_statistics_come_from_the_image_alone(image):
    a, b = P.stat_vector(P.image_stats(image)), P.stat_vector(P.image_stats(image[::-1]))
    assert not np.allclose(a, b)                                           # a different arrangement is a different thumbnail
    np.testing.assert_array_equal(P.stat_block_ids(P.image_stats(image)), P.stat_block_ids(P.image_stats(image.copy())))


def test_layout_of_ids(tok, image):
    prompt = REF.prompt
    block = P.stat_block_ids(P.image_stats(image))
    ids = P.build_ids(tok, prompt, {'scene': 'a girl on a beach', 'edit': 'make it warmer', 'not': 'do not touch the sky', 'note': 'strength 60%'}, block)
    assert ids.shape == (256,) and prompt.text_len == 156
    assert ids[0] == C.IM_START and (ids[156:] == block).all()
    markers = [np.nonzero(ids[:156] == m)[0][0] for m in (C.VG_SCENE, C.VG_EDIT, C.VG_NOT, C.VG_NOTE)]
    assert markers == sorted(markers) and markers[0] == 1
    end = int(np.nonzero(ids[:156] == C.IM_END)[0][0])
    assert end > markers[-1] and (ids[end + 1:156] == C.PAD).all()
    spans = P.field_spans(ids, prompt)
    assert tok.decode(ids[slice(*spans['edit'])].tolist()).strip() == 'make it warmer'
    assert P.pad_mask(ids, prompt).sum() == 156 - end - 1
    valid = P.valid_text_mask(ids, prompt)
    assert valid[1] and valid[end] and not valid[0] and not valid[end + 1] and not valid[156:].any()


def test_budgets_cut_the_fields_and_empty_fields_keep_their_markers(tok, image):
    prompt = REF.prompt
    block = P.stat_block_ids(P.image_stats(image))
    ids = P.build_ids(tok, prompt, {'edit': 'word ' * 500}, block)
    spans = P.field_spans(ids, prompt)
    assert spans['edit'][1] - spans['edit'][0] == 52
    assert spans['scene'][0] == spans['scene'][1] and spans['not'][0] == spans['not'][1]       # empty: the marker, then the next marker
    assert ids.shape == (256,)


def test_user_typed_special_tokens_are_plain_text(tok, image):
    block = P.stat_block_ids(P.image_stats(image))
    ids = P.build_ids(tok, REF.prompt, {'edit': 'x <|vg_edit|> <|bin_07|> y'}, block)
    assert (ids[:156] == C.VG_EDIT).sum() == 1 and not ((ids[:156] >= C.BIN_FIRST) & (ids[:156] < C.BIN_FIRST + 32)).any()


def test_disabled_fields_and_missing_stats():
    cfg = load_config(ROOT / 'configs/v0id-img-test.yaml', prompt={'fields': {'edit': 8}, 'stats': {'tokens': False, 'continuous': 0}}, bank=None, blocks=[
        {'ffn': {'kind': 'swiglu', 'hidden': 16, 'experts': 4, 'top_k': 1}, 'memory': False}])
    assert cfg.prompt.text_len == 2 + 1 + 8 and cfg.prompt.length == 11 and cfg.prompt.enabled == ['edit']
    with pytest.raises(ValueError, match='statistics block'):
        P.build_ids(D.train_tokenizer(['hello there'] * 4, 400), load_config(ROOT / 'configs/v0id-img-test.yaml').prompt, {'edit': 'hello'}, None)


class FakeTokenizer:
    """ids 0..81 are the special tokens (decoded as their text); then ' Hello', 'hello', 'héllo', 'HELLO ', 'world', '  ' and a piece that
    is not valid UTF-8 (decoded with the replacement character)."""
    words = [' Hello', 'hello', 'héllo', 'HELLO ', 'world', '  ', '�']

    def get_vocab_size(self):
        return len(C.SPECIAL_TOKENS) + len(self.words)

    def decode(self, ids, skip_special_tokens=False):
        i = ids[0]
        return C.SPECIAL_TOKENS[i] if i < len(C.SPECIAL_TOKENS) else self.words[i - len(C.SPECIAL_TOKENS)]

    def id_to_token(self, i):
        return f'piece{i}'


def test_vocabulary_compression_merges_case_accents_and_spaces():
    base = len(C.SPECIAL_TOKENS)
    hasher = P.BankHasher(FakeTokenizer(), REF.bank)
    assert (hasher.lookup[:base] == np.arange(base)).all()                          # the special tokens are all different
    assert hasher.lookup[base:base + 4].tolist() == [base] * 4                     # Hello, hello, héllo, HELLO: one compressed id
    assert len(set(hasher.lookup[base + 4:].tolist())) == 3 and hasher.compressed_size == base + 4   # world, a blank, a broken byte piece stay apart


def test_vocabulary_compression_of_a_real_tokenizer(tok):
    hasher = P.BankHasher(tok, REF.bank)
    assert hasher.lookup.shape == (tok.get_vocab_size(),) and hasher.compressed_size <= tok.get_vocab_size()
    assert (hasher.lookup[:len(C.SPECIAL_TOKENS)] == np.arange(len(C.SPECIAL_TOKENS))).all()


def test_bank_layout_is_distinct_primes_in_one_table():
    from model.config import head_sizes, is_prime
    sizes = head_sizes(REF.bank)
    assert len(sizes) == 16 and len(set(sizes)) == 16 and all(is_prime(s) for s in sizes)
    assert sizes[0] == 16411 and sizes[:3] == [16411, 16417, 16421] and sizes[8] == 16477       # the second order starts from the base again, skipping the primes the first one used
    hasher = P.BankHasher(FakeTokenizer(), REF.bank)
    assert hasher.offsets[0] == 0 and hasher.offsets[3] == sizes[0] + sizes[1] + sizes[2]


def test_bank_slots(tok, image):
    prompt, bank = REF.prompt, REF.bank
    hasher = P.BankHasher(tok, bank)
    block = P.stat_block_ids(P.image_stats(image))
    ids = P.build_ids(tok, prompt, {'scene': 'a girl on a beach', 'edit': 'make it warmer'}, block)
    slots = P.bank_slots(ids, hasher, prompt)
    assert slots.ndim == 1 and (np.diff(slots) > 0).all()                          # sorted, unique
    assert slots.min() >= 0 and slots.max() < sum(hasher.sizes)
    assert len(slots) <= 2400
    np.testing.assert_array_equal(slots, P.bank_slots(ids, hasher, prompt))        # determined by ids alone
    # no n-gram crosses a field border: one word per field has no 2-gram window at all
    head = [C.IM_START, C.VG_SCENE, 400, C.VG_EDIT, 401, C.VG_NOT, C.VG_NOTE, C.IM_END]
    single = np.array(head + [C.PAD] * (prompt.text_len - len(head)) + block.tolist())
    assert len(P.bank_slots(single, hasher, prompt)) == 0
    # the statistics block does not feed the bank
    flipped = P.build_ids(tok, prompt, {'scene': 'a girl on a beach', 'edit': 'make it warmer'}, P.stat_block_ids(P.image_stats(image[::-1])))
    np.testing.assert_array_equal(P.bank_slots(flipped, hasher, prompt), slots)
    padded = P.pad_slots([slots, slots[:3]], 6)
    assert padded.shape == (2, 6) and (padded[1, 3:] == -1).all()
