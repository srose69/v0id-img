"""The command as one vector (``V0IDImg.command_vector``) enters the trunk in three places: the time embedding that every sublayer is modulated by (``command_in``), the shift of the input of the shared
expert (``command_shared``) and the initial state of the trunk (``command_res``). A model stored before they existed loads with them at zero and computes what it did."""
import copy

import numpy as np
import pytest
import torch

from model import build_model
from training import chatml as C
from training import imgprompt as P
from training.imgrun import load_stored
from .test_img_model import cfg, make_batch, run  # noqa: F401  (the fixture)
from .test_img_variants import CUDA, build, forward, needs_cuda


def vector(model, cfg, ids):
    prefix = model.encode_prompt(ids, torch.zeros(ids.shape[0], model.stat_proj.in_features))
    return prefix.command


def test_the_command_is_one_vector_of_unit_rms_that_reads_the_words_and_not_the_padding_or_the_statistics(cfg):
    model = build_model(cfg).eval()
    ids = make_batch(cfg).get('ids')
    with torch.no_grad():
        base = vector(model, cfg, ids)
        assert base.shape == (2, cfg.dim)
        torch.testing.assert_close(base.pow(2).mean(-1).sqrt(), torch.ones(2), rtol=1e-4, atol=1e-4)
        other_stats = ids.clone()
        other_stats[:, cfg.prompt.text_len:] = other_stats[:, cfg.prompt.text_len:].roll(5, 1)
        torch.testing.assert_close(vector(model, cfg, other_stats), base, rtol=0, atol=1e-6)             # the statistics of the source are not the command
        word = ids.clone()
        word[:, 3] = C.BIN_FIRST + C.IMG_BINS + 7
        assert not torch.allclose(vector(model, cfg, word), base)                                       # a word of the command is
        pad = ids.clone()
        pad[:, cfg.prompt.text_len - 3:cfg.prompt.text_len] = C.PAD
        torch.testing.assert_close(vector(model, cfg, pad), base, rtol=0, atol=1e-6)                     # the PAD after <|im_end|> is not


def test_the_command_moves_the_output_through_the_embedding_and_not_through_it_when_the_weight_is_zero(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    with torch.no_grad():
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        other = copy.copy(prefix)
        other.command = prefix.command.roll(1, 0)                                                        # the same text part and K/V, the command vector of the other item
        args = (batch['noisy'], batch['source'], batch['radio'], batch['sigma'])
        a = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        b = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        assert not torch.allclose(a, b)                                                                  # the command is in the modulation
        model.command_in.weight.zero_()
        model.command_shared.weight.zero_()
        model.command_res.weight.zero_()                                                                 # the three places the vector enters
        a = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        b = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        none = copy.copy(prefix)
        none.command = None
        c = model(*args, none, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        torch.testing.assert_close(a, b), torch.testing.assert_close(a, c)                              # with a zero weight, or with no command, nothing is added


def test_the_weights_of_the_command_start_as_weak_noise_and_get_a_gradient(cfg):
    model = build_model(cfg).train()
    batch = make_batch(cfg)
    run(model, batch).velocities[-1][1].square().mean().backward()
    for weight in (model.command_in.weight, model.command_shared.weight, model.command_res.weight):
        assert 0 < float(weight.std()) < 0.1
        assert weight.grad is not None and float(weight.grad.abs().sum()) > 0


def test_the_command_shifts_the_input_of_the_shared_expert_of_every_block_and_only_that(cfg):
    """With the weight of the time embedding at zero, the vector of the command still moves the output: through the shift of the modulation set of the shared expert, which every path reads."""
    from model.block import SH
    from model.model import _Pass
    model = build_model(cfg).eval()
    model.command_in.weight.data.zero_()
    model.command_res.weight.data.zero_()                                                                # only the shift of the shared expert is left
    batch = make_batch(cfg)
    with torch.no_grad():
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        other = copy.copy(prefix)
        other.command = prefix.command.roll(1, 0)
        a = _Pass(model, model.time_embedding(batch['sigma']), (4, 5), prefix, batch['slots'], None, False, 'cpu', {}, sigma=batch['sigma'])
        b = _Pass(model, model.time_embedding(batch['sigma']), (4, 5), other, batch['slots'], None, False, 'cpu', {}, sigma=batch['sigma'])
        sets = [i for i in range(a.mod_all.shape[1]) if not torch.allclose(a.mod_all[:, i], b.mod_all[:, i])]
        assert sets == [SH]                                                                              # one set of the modulation carries the command
        shift = a.mod_all[:, SH, 0] - b.mod_all[:, SH, 0]
        assert float(shift.abs().max()) > 0 and torch.equal(a.mod_all[:, SH, 1:], b.mod_all[:, SH, 1:])      # its shift, and not its scale or its gate
        args = (batch['noisy'], batch['source'], batch['radio'], batch['sigma'])
        x = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        y = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        assert not torch.allclose(x, y)
        model.command_shared.weight.data.zero_()
        x = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        y = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        torch.testing.assert_close(x, y)                                                                 # with both weights at zero the vector adds nothing


def test_the_text_part_starts_on_one_scale_like_a_transformer(cfg):
    model = build_model(cfg).eval()
    rms = lambda t: float(t.float().pow(2).mean().sqrt())
    words = model.embedding.weight[C.BIN_FIRST + C.IMG_BINS:]
    bins = model.embedding.weight[C.BIN_FIRST:C.BIN_FIRST + C.IMG_BINS]
    assert 0.9 < rms(words) < 1.1 and 0.4 < rms(bins) < 1.2                                              # a word and a bin of the statistics are vectors of one size
    layers = len(model.text_layers)
    for layer in model.text_layers:
        assert abs(float(layer.attn.q_proj.weight.std()) - 0.02) < 0.004
        assert abs(float(layer.attn.o_proj.weight.std()) - 0.02 / (2 * layers) ** 0.5) < 0.004              # what writes into the stream is smaller, by the number of layers
        assert abs(float(layer.mlp.down_proj.weight.std()) - 0.02 / (2 * layers) ** 0.5) < 0.004
    batch = make_batch(cfg)
    with torch.no_grad():
        embedded = model.up(model.embedding(batch['ids']))
        assert 0.4 < rms(embedded) < 1.5
        stream = embedded
        for layer in model.text_layers:
            added = layer.attn(layer.norm_attn(stream))
            assert rms(added) < 0.5 * rms(stream)                                                        # a layer adds a share of the stream, it does not replace it
            stream = stream + added
            added = layer.mlp(layer.norm_mlp(stream))
            assert rms(added) < 0.5 * rms(stream)
            stream = stream + added
        prefix = model.encode_prompt(batch['ids'], batch['stat'] * 0 + torch.from_numpy(np.asarray(P.stat_vector(P.image_stats(np.random.default_rng(0).random((16, 16, 3)))), dtype=np.float32))[None])
        assert 0.5 < rms(prefix.T) < 2 and 0.3 < rms(prefix.S) < 3                                          # the continuous tokens of the statistics are at the scale of the text, 1


def test_a_model_stored_without_the_weight_loads_with_it_at_zero_and_computes_what_it_did(cfg):
    stored = build_model(cfg).eval()
    state = {k: v.clone() for k, v in stored.state_dict().items()}
    new = ('command_in.weight', 'command_shared.weight', 'command_res.weight')
    old_state = {k: v for k, v in state.items() if k not in new}
    old_state['blocks.0.attn.k_pad'] = torch.zeros(1)                                                    # the learned key of a PAD position, which the model has not any more
    loaded = build_model(cfg).eval()
    load_stored(loaded, old_state)
    assert all(float(getattr(loaded, name.split('.')[0]).weight.abs().sum()) == 0 for name in new)
    stored.load_state_dict({**state, **{name: torch.zeros_like(state[name]) for name in new}})            # what the older model computed: no command term
    batch = make_batch(cfg)
    with torch.no_grad():
        torch.testing.assert_close(run(loaded, batch).velocities[-1][1], run(stored, batch).velocities[-1][1])
    with pytest.raises(RuntimeError, match='do not fit'):
        load_stored(build_model(cfg), {**old_state, 'nothing.weight': torch.zeros(1)})
    with pytest.raises(RuntimeError, match='do not fit'):
        load_stored(build_model(cfg), {k: v for k, v in old_state.items() if k != 'embedding.weight'})


def test_the_command_is_in_the_initial_state_of_the_trunk_next_to_the_source(cfg):
    """y_0 = E_n + E_s + W_r f + W_t c: with only that weight left, another command gives another output, and the term is the same for every token of the picture."""
    model = build_model(cfg).eval()
    for name in ('command_in', 'command_shared'):
        getattr(model, name).weight.data.zero_()
    batch = make_batch(cfg)
    with torch.no_grad():
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        other = copy.copy(prefix)
        other.command = prefix.command.roll(1, 0)
        args = (batch['noisy'], batch['source'], batch['radio'], batch['sigma'])
        x = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        y = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        assert not torch.allclose(x, y)
        term = model.command_res(prefix.command)
        assert term.shape == (2, cfg.dim) and float(term.pow(2).mean().sqrt()) > 0.1               # a term of a size that the state has (rms of the sum of the others is about 1)
        model.command_res.weight.zero_()
        x = model(*args, prefix, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        y = model(*args, other, (4, 5), slots=batch['slots'], vgrams=batch.get('vgrams')).velocities[-1][1]
        torch.testing.assert_close(x, y)


@needs_cuda
@pytest.mark.parametrize('name', ['static', 'mhc'])
def test_the_kernels_give_the_same_output_with_the_command_in_the_embedding(name):
    model, cfg = build(name, seed=4)
    model.command_in.weight.data.mul_(8)                                                                 # strong, so that a path that dropped it would show
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        model.disable_kernels()
        reference = forward(model, batch).velocities[-1][1]
        model.enable_kernels()
        fast = forward(model, batch).velocities[-1][1]
    torch.testing.assert_close(fast, reference, rtol=2e-3, atol=2e-3)
