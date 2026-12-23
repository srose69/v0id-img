"""The visual bank: the codes of the latent, the slots (against a scalar reference of the hash), the n-grams of the command, the read, the balance of the slots."""
import copy
import math

import numpy as np
import pytest
import torch
import yaml

from model import build_model
from model.config import VBANK_KEYS, load_config, vbank_sizes
from model.vbank import VisualBank
from training import imgprompt as P
from .conftest import ROOT
from .test_img_model import GRID, PATH, make_batch, run
from .test_img_variants import VBANK, visual_memory

MASK = (1 << 64) - 1
BASE = yaml.safe_load(open(PATH))


def config(**changes):
    data = copy.deepcopy(BASE)
    data['vbank'], data['blocks'] = copy.deepcopy(VBANK), visual_memory(data['blocks'])
    for key, value in changes.items():
        data[key] = value(data[key]) if callable(value) else value
    return load_config(data)


def reference_mix(x):
    x &= MASK
    x ^= x >> 30
    x = (x * 0xbf58476d1ce4e5b9) & MASK
    x ^= x >> 27
    x = (x * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def reference_slot(bank, gram, key, t, h):
    """The slot of the n-gram hash ``gram`` and the key code ``key`` of the template t, head h, with Python integers."""
    inner = reference_mix(key + int(bank.salts[t, h]))
    outer = reference_mix(gram ^ inner)
    return int(bank.offsets[t, h]) + (outer & ((1 << 63) - 1)) % int(bank.sizes[t, h])


def fitted_bank(cfg, channels=8, seed=0):
    bank = VisualBank(cfg.vbank, channels)
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor([4., 3, 2, 1.5, 1, .5, .3, .1])
    bank.fit(torch.randn(4000, channels, generator=g) * scale)
    return bank


# ---------------------------------------------------------------------------------------------------------- the codes and the slots
def test_the_projection_is_the_principal_components_of_the_latents():
    bank = fitted_bank(config())
    assert bool(bank.fitted) and torch.allclose(bank.basis @ bank.basis.t(), torch.eye(6), atol=1e-5)
    assert bank.basis[0].abs().argmax() == 0 and bank.basis[1].abs().argmax() == 1 and bank.basis[2].abs().argmax() == 2      # by decreasing variance


def test_the_coarse_code_is_the_start_of_the_fine_one_and_the_neighbours_follow_the_grid():
    cfg = config()
    bank, (h, w) = fitted_bank(cfg), (4, 5)
    z = torch.randn(3, h * w, 8) * torch.tensor([4., 3, 2, 1.5, 1, .5, .3, .1])
    codes = bank.codes(z, (h, w))
    coarse, fine, frame = codes['coarse'], codes['fine'], codes['frame']
    assert torch.equal(coarse, fine >> (cfg.vbank.fine_bits - cfg.vbank.coarse_bits)) and frame.shape == (3,) and int(frame.max()) < 2 ** cfg.vbank.frame_bits
    c, r, d, l, u = (codes[name].view(3, h, w) if name != 'coarse' else coarse.view(3, h, w) for name in ('coarse', 'right', 'down', 'left', 'up'))
    beyond = 1 << cfg.vbank.coarse_bits
    assert torch.equal(r[:, :, :-1], c[:, :, 1:]) and (r[:, :, -1] == beyond).all()
    assert torch.equal(d[:, :-1], c[:, 1:]) and (d[:, -1] == beyond).all()
    assert torch.equal(l[:, :, 1:], c[:, :, :-1]) and (l[:, :, 0] == beyond).all()
    assert torch.equal(u[:, 1:], c[:, :-1]) and (u[:, 0] == beyond).all()


def test_the_slots_are_the_integer_hash_of_the_ngram_and_the_key():
    cfg = config()
    bank, (h, w) = fitted_bank(cfg), GRID
    z = torch.randn(2, h * w, 8) * 2
    grams = torch.tensor([[5, -1, 123456789012345, 7, 99, 1 << 61], [0, 3, 4, -1, -1, 8]], dtype=torch.long)[:, :cfg.vbank.grams]
    slots = bank.slots(z, GRID, grams)
    heads = cfg.vbank.heads
    keys_n = len(cfg.vbank.keys)
    assert slots.shape == (2, h * w, cfg.vbank.slots) and cfg.vbank.slots == grams.shape[1] * keys_n * heads
    codes = {name: code.tolist() for name, code in bank.codes(z, GRID).items()}
    width = cfg.vbank.coarse_bits + 1
    for b, i in ((0, 0), (0, 7), (1, 13), (1, h * w - 1)):
        c = codes['coarse'][b][i]
        by_name = {'fine': codes['fine'][b][i], 'ahead': c | codes['right'][b][i] << width | codes['down'][b][i] << 2 * width,
                   'behind': c | codes['left'][b][i] << width | codes['up'][b][i] << 2 * width, 'frame': c | codes['frame'][b] << width}
        for gi, gram in enumerate(grams[b].tolist()):
            for t, name in enumerate(cfg.vbank.keys):
                for k in range(heads):
                    expected = -1 if gram < 0 else reference_slot(bank, gram, by_name[name], t, k)
                    assert int(slots[b, i, (gi * keys_n + t) * heads + k]) == expected


def test_slots_stay_in_their_tables_and_depend_on_the_command_and_the_content():
    cfg = config()
    bank = fitted_bank(cfg)
    z, grams = torch.randn(1, 20, 8) * 2, torch.randint(0, 1 << 62, (1, cfg.vbank.grams))
    slots = bank.slots(z, GRID, grams)
    assert slots.min() >= 0 and slots.max() < bank.rows.shape[0] and torch.equal(slots, bank.slots(z, GRID, grams))
    sizes = torch.tensor(vbank_sizes(cfg.vbank))
    starts = torch.cumsum(sizes, 0) - sizes
    columns = slots.view(1, 20, cfg.vbank.grams, len(cfg.vbank.keys) * cfg.vbank.heads)
    assert ((columns >= starts) & (columns < starts + sizes)).all()                                           # every column is a slot of its own table
    other = bank.slots(z, GRID, grams + 1)
    assert (other != slots).float().mean() > 0.9                                                              # another command, other rows
    assert not torch.equal(bank.slots(-z, GRID, grams), slots)                                                # another content, other rows


def test_neighbouring_latents_share_the_slots_of_the_coarse_keys_more_than_of_the_fine_one():
    cfg = config()
    bank = fitted_bank(cfg)
    z = torch.randn(1, 20, 8) * torch.tensor([4., 3, 2, 1.5, 1, .5, .3, .1])
    grams = torch.randint(0, 1 << 62, (1, cfg.vbank.grams))
    a, b = bank.slots(z, GRID, grams), bank.slots(z + 0.02 * torch.randn_like(z), GRID, grams)
    per_key = dict(zip(cfg.vbank.keys, (a == b).view(20, cfg.vbank.grams, len(cfg.vbank.keys), cfg.vbank.heads).float().mean((0, 1, 3))))
    assert per_key['frame'] > 0.8 and per_key['frame'] >= per_key['fine']                                     # the key of coarse codes holds, the fine one is more fragile


# ---------------------------------------------------------------------------------------------------------- the n-grams of the command
def grams_of(tokenizer, cfg, **fields):
    ids = P.build_ids(tokenizer, cfg.prompt, fields, P.stat_block_ids(P.image_stats(np.random.default_rng(0).random((16, 16, 3)))))
    return P.command_grams(ids, P.VGramHasher(tokenizer, cfg.vbank), cfg.prompt)


def test_the_ngrams_of_the_command_fill_the_quotas_of_the_fields(tokenizer):
    cfg = config()
    quotas = cfg.vbank.fields
    got = grams_of(tokenizer, cfg, scene='a quiet beach', edit='make it warmer', **{'not': 'do not change the colors'}, note='')
    assert got.dtype == np.int64 and len(got) == cfg.vbank.grams
    scene, edit, notted, note = np.split(got, np.cumsum([quotas['scene'], quotas['edit'], quotas['not']]))
    assert (scene >= 0).all() and (edit >= 0).all() and (notted >= 0).all() and (note == -1).all()              # the empty field has no n-grams
    assert len({*scene, *edit, *notted}) == len([*scene, *edit, *notted])
    short = grams_of(tokenizer, cfg, edit='w')                                                                   # one token: the whole field only
    assert (short[quotas['scene']:quotas['scene'] + quotas['edit']] >= 0).sum() == 1 and len(tokenizer.encode('w').ids) == 1


def test_the_ngrams_are_stable_and_follow_the_compressed_vocabulary_and_the_field(tokenizer):
    cfg = config()
    a = grams_of(tokenizer, cfg, edit='x y z')
    assert np.array_equal(a, grams_of(tokenizer, cfg, edit='x y z'))
    assert np.array_equal(a, grams_of(tokenizer, cfg, edit='X Y Z'))                                             # texts equal after normalization share the id
    assert not np.array_equal(a, grams_of(tokenizer, cfg, edit='x y q'))
    moved = grams_of(tokenizer, cfg, **{'not': 'x y z'})
    q = cfg.vbank.fields
    assert set(a[q['scene']:q['scene'] + q['edit']][:3]).isdisjoint(set(moved[q['scene'] + q['edit']:q['scene'] + q['edit'] + q['not']]))      # the same words in another field


def test_the_bigrams_follow_the_whole_field_and_the_trigrams_the_bigrams(tokenizer):
    cfg = config(vbank=dict(VBANK, fields={'edit': 6}), prompt=lambda p: dict(p, fields={'edit': 8, 'scene': 0, 'not': 0, 'note': 0}))
    got = grams_of(tokenizer, cfg, edit='one two three four')
    ids = P.build_ids(tokenizer, cfg.prompt, {'edit': 'one two three four'}, P.stat_block_ids(P.image_stats(np.random.default_rng(0).random((16, 16, 3)))))
    start, end = P.field_spans(ids, cfg.prompt)['edit']
    count = end - start
    assert (got >= 0).sum() == min(6, 1 + (count - 1) + (count - 2)) and len(set(got.tolist())) == len(got)


# ---------------------------------------------------------------------------------------------------------- the model
def test_a_prepared_bank_gives_the_same_velocity_and_is_made_once():
    cfg = config()
    model = build_model(cfg).eval()
    model.vbank.fit(torch.randn(500, cfg.vae.token_channels))
    batch = make_batch(cfg)
    with torch.no_grad():
        direct = run(model, batch).velocities[-1][1]
        prep = model.visual_prep(batch['source'], GRID, batch['vgrams'])
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        again = model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'], vprep=prep).velocities[-1][1]
    assert torch.equal(direct, again)
    assert prep.rows.shape == (2, GRID[0] * GRID[1], cfg.vbank.slots, cfg.vbank.row_dim) and prep.valid.shape == prep.slots.shape == prep.inv_rms.shape


def test_a_slot_that_was_never_trained_reads_as_nearly_nothing():
    cfg = config()
    model = build_model(cfg).eval()
    model.vbank.fit(torch.randn(500, cfg.vae.token_channels))
    batch = make_batch(cfg)
    prep = model.visual_prep(batch['source'], GRID, batch['vgrams'])
    reader = model.blocks[0].vreader
    u, temb = torch.randn(2, GRID[0] * GRID[1], cfg.dim), torch.randn(2, cfg.dim)
    cold = reader(u, temb, prep).abs().mean()
    torch.nn.init.kaiming_uniform_(reader.value_proj.weight, a=math.sqrt(5))                 # the default initialization of a Linear
    assert cold < 0.1 * reader(u, temb, prep).abs().mean()


def test_the_read_depends_on_the_command_and_the_visual_rows_learn():
    cfg = config()
    model = build_model(cfg).train()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(2.0)
        model.vbank.rows.normal_(0, 1.0)
        for block in model.blocks:
            for e in block.moe.experts:
                e.mem_proj.weight.normal_(0, 0.5)
    model.vbank.fit(torch.randn(500, cfg.vae.token_channels))
    batch = make_batch(cfg)
    base = run(model, batch).velocities[-1][1].detach()
    other = dict(batch, vgrams=batch['vgrams'] + 12345)
    assert not torch.allclose(run(model, other).velocities[-1][1], base)
    run(model, batch).velocities[-1][1].pow(2).mean().backward()
    assert model.vbank.rows.grad.abs().sum() > 0
    touched = (model.vbank.rows.grad.abs().sum(-1) > 0).sum()
    assert 0 < touched < model.vbank.rows.shape[0]                                                  # only the rows of the slots that were chosen


def test_the_balance_follows_the_load_of_the_chosen_slots_in_training_only():
    cfg = config()
    model = build_model(cfg)
    model.vbank.fit(torch.randn(500, cfg.vae.token_channels))
    batch = make_batch(cfg)
    run(model.eval(), batch)
    assert model.vbank.load.sum() == 0 and not model.vbank.candidate.any()
    run(model.train(), batch)
    assert model.vbank.load.sum() > 0 and model.vbank.candidate.sum() > 0
    candidates = model.vbank.candidate.clone()
    model.update_router_bias()
    assert model.vbank.selection_bias.abs().sum() > 0 and model.vbank.load.sum() == 0
    assert model.vbank.selection_bias[~candidates].abs().sum() == 0                                 # only the candidates of the batch were moved


def test_the_projection_travels_with_the_weights():
    cfg = config()
    model = build_model(cfg)
    model.vbank.fit(torch.randn(500, cfg.vae.token_channels) * 3)
    other = build_model(cfg)
    assert not bool(other.vbank.fitted)
    other.load_state_dict(model.state_dict())
    assert bool(other.vbank.fitted) and torch.equal(other.vbank.basis, model.vbank.basis) and torch.equal(other.vbank.mean, model.vbank.mean)


# ---------------------------------------------------------------------------------------------------------- the config
@pytest.mark.parametrize('changes,message', [
    (dict(vbank=lambda v: dict(v, fields={'edit': 3, 'tone': 1})), 'unknown keys'),
    (dict(vbank=lambda v: dict(v, fields={'edit': 0, 'scene': 0, 'not': 0, 'note': 0})), 'at least one n-gram'),
    (dict(vbank=lambda v: dict(v, fields={'edit': -1})), r'vbank.fields.edit'),
    (dict(vbank=lambda v: dict(v, coarse_bits=7)), 'coarse_bits <= fine_bits'),
    (dict(vbank=lambda v: dict(v, fine_bits=900)), 'coarse_bits <= fine_bits'),
    (dict(vbank=lambda v: dict(v, frame_bits=9)), 'frame_bits'),
    (dict(vbank=lambda v: dict(v, heads=40)), 'at most 256'),
    (dict(vbank=lambda v: dict(v, top_k=99)), 'at most 256 and at least top_k'),
    (dict(vbank=lambda v: dict(v, heat=1)), 'unknown keys'),
    (dict(vbank=lambda v: dict(v, keys=[])), 'vbank.keys'),
    (dict(vbank=lambda v: dict(v, keys=['fine', 'fine'])), 'vbank.keys'),
    (dict(vbank=lambda v: dict(v, keys=['coarse'])), 'vbank.keys'),
    (dict(vbank=None), 'needs a vbank'),
    (dict(prompt=lambda p: dict(p, fields=dict(p['fields'], note=0))), 'does not have'),
])
def test_invalid_visual_bank_keys_name_the_key(changes, message):
    with pytest.raises(ValueError, match=message):
        config(**changes)


def test_the_config_round_trips_with_a_visual_bank():
    from model import config_from_dict, config_to_dict
    cfg = config()
    assert config_from_dict(config_to_dict(cfg)) == cfg and cfg.blocks[0].vmemory and cfg.vbank.slots == 6 * len(VBANK_KEYS) * 2
