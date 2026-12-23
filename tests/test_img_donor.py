"""The initialisation of the experts from a SwiGLU donor: carrying the function over, the width, the thresholds, writing into the experts."""
import pytest
import torch
from torch.nn import functional as F

from model import build_model, load_config
from model import donor as DN
from model.experts import SwiGLUExpert, SwiMGLUExpert
from .conftest import ROOT

TEST = ROOT / 'configs/v0id-img-test.yaml'


def make_donor(d=32, hidden=64, rank=8, n=1200, seed=0):
    """A random SwiGLU expert and tokens like the real ones: low rank, off-centre."""
    g = torch.Generator().manual_seed(seed)
    G, U = torch.randn(hidden, d, generator=g) / d ** 0.5, torch.randn(hidden, d, generator=g) / d ** 0.5
    D = torch.randn(d, hidden, generator=g) / hidden ** 0.5
    basis = torch.randn(rank, d, generator=g)
    tokens = lambda count: torch.randn(count, rank, generator=g) @ basis / rank ** 0.5 + 0.3 * torch.randn(1, d, generator=g) + 0.02 * torch.randn(count, d, generator=g)
    return (G, U, D), tokens


def relative(a, b):
    return float((a - b).square().sum() / b.square().sum())


def test_a_swiglu_target_reproduces_the_donor():
    (G, U, D), tokens = make_donor()
    x, held = tokens(1000), tokens(300)
    result = DN.convert_expert(G, U, D, x, 'swiglu')
    expert = SwiGLUExpert(32, 64, mem_dim=4)
    DN.write_expert(expert, result['weights'])
    assert result['mode'] == 'fit' and result['error'] < 1e-3
    assert relative(expert(held), DN.donor_function(G, U, D, held)) < 1e-2                          # the ridge (1e-2 of the mean diagonal) biases P a little


def test_a_swimglu_target_keeps_most_of_the_function_and_the_fit_beats_the_scalar():
    (G, U, D), tokens = make_donor(seed=1)
    x, held = tokens(1000), tokens(300)
    fit = DN.convert_expert(G, U, D, x, 'swimglu')
    scalar = DN.convert_expert(G, U, D, x[:100], 'swimglu')                       # 100 tokens: the scalar mode
    assert fit['mode'] == 'fit' and scalar['mode'] == 'scalar'
    target = DN.donor_function(G, U, D, held)
    out = {}
    for name, result in (('fit', fit), ('scalar', scalar)):
        expert = SwiMGLUExpert(32, 64, mem_dim=4)
        DN.write_expert(expert, result['weights'])
        out[name] = relative(expert(held), target)
    assert out['fit'] < out['scalar'] < 1.0 and out['fit'] < 0.35


def test_the_masks_of_a_converted_swimglu_expert():
    (G, U, D), tokens = make_donor(seed=2)
    result = DN.convert_expert(G, U, D, tokens(500), 'swimglu')
    expert = SwiMGLUExpert(32, 64, mem_dim=4)
    DN.write_expert(expert, result['weights'])
    masks = expert.binary_masks().detach()
    assert (masks[0] == result['weights']['to_gate'].float()).all() and (masks[1:] == 1).all()          # the rest of the terms have no value branch
    W = result['weights']['W']
    assert torch.equal(W, torch.where(result['weights']['to_gate'], G, U))
    x = tokens(20)
    manual = F.silu(x @ (W * masks[0]).T) * (x @ (W * (1 - masks[0])).T) @ expert.down_proj.weight.T
    torch.testing.assert_close(expert(x), manual, atol=1e-5, rtol=1e-4)


def test_a_narrower_trunk_keeps_the_function_of_low_rank_tokens():
    (G, U, D), tokens = make_donor(d=32, hidden=64, rank=8)
    x, held = tokens(1500), tokens(400)
    G2, U2, D2, x2 = DN.reduce_width(G, U, D, x, 16, hidden=48)
    assert G2.shape == (48, 16) and U2.shape == (48, 16) and D2.shape == (16, 48) and x2.shape == (1500, 16)
    result = DN.convert_expert(G2, U2, D2, x2, 'swiglu')
    expert = SwiGLUExpert(16, 48)
    DN.write_expert(expert, result['weights'])
    q_in, _, q_out = DN.width_basis(x, DN.donor_function(G, U, D, x), 16)
    narrow = expert(held @ q_in.T)
    wide = DN.donor_function(G, U, D, held) @ q_out.T
    assert relative(narrow, wide) < 0.15                                                           # the 8-dimensional signal fits in 16 dims


def test_the_thresholds_of_tokens():
    (G, U, D), tokens = make_donor(seed=3)
    assert DN.convert_expert(G, U, D, tokens(10), 'swiglu')['mode'] == 'unseen'
    fallback = DN.convert_expert(G, U, D, tokens(10), 'swiglu', fallback=0.7)
    assert fallback['mode'] == 'fallback' and torch.allclose(fallback['weights']['P'], D.T * 0.7)
    scalar = DN.convert_expert(G, U, D, tokens(100), 'swiglu')
    assert scalar['mode'] == 'scalar' and scalar['scalar'] == pytest.approx(1.0, abs=1e-4)           # the donor's own down is already the best scalar
    assert DN.convert_expert(G, U, D, tokens(300), 'swiglu')['mode'] == 'fit'


def test_neurons_are_kept_by_how_much_they_write():
    (G, U, D), tokens = make_donor(seed=4)
    x = tokens(500)
    D = D.clone()
    D[:, :8] *= 0.0                                                                                # eight neurons write nothing
    G2, U2, D2, _ = DN.reduce_width(G, U, D, x, 32, hidden=56)
    assert D2.shape == (32, 56) and (D2.norm(dim=0) > 0).all()                                     # they were dropped


def donor_for(dim, hidden, experts, shared_hidden, seed=0):
    layers = [make_donor(dim, hidden, seed=seed + i) for i in range(experts)]
    shared = make_donor(dim, shared_hidden, seed=seed + 99)
    return ({'experts': [w for w, _ in layers], 'shared': shared[0]},
            {'experts': [t(800) for _, t in layers], 'shared': shared[1](800)})


@pytest.mark.parametrize('index,kind', [(0, 'swiglu'), (1, 'swimglu')])
def test_a_block_is_initialised_from_a_donor_layer(index, kind):
    cfg = load_config(TEST)
    model = build_model(cfg)
    block = model.blocks[index]
    assert block.block.ffn.kind == kind
    donor, calibration = donor_for(cfg.dim, 80, 6, 100)
    calibration['experts'][2] = calibration['experts'][2][:10]                                      # an expert that saw 10 tokens: a fallback
    calibration['experts'][4] = None                                                                  # and one that saw none
    report = DN.init_block(block, donor, calibration)
    assert report['expert0']['mode'] == 'fit' and report['expert3']['mode'] == 'fit'
    assert report['expert2']['mode'] == 'fallback' and report['expert4']['mode'] == 'fallback' and report['shared']['mode'] == 'fit'
    held = donor_for(cfg.dim, 80, 6, 100)[1]['experts'][0]
    G, U, D = donor['experts'][0]
    keep = DN.neuron_scores(G, U, D, calibration['experts'][0]).topk(block.block.ffn.hidden).indices.sort().values
    target = DN.donor_function(G, U, D, held)                                                         # the whole donor expert
    s, factor = report['expert0']['input_scale'], report['expert0']['output_scale']
    got = block.moe.experts[0](held / s) / factor                                                     # the expert takes tokens at unit rms and writes in the range of the trunk
    assert relative(got, target) < 0.5                                                                # 80 -> 48 neurons, one term of SwiMGLU: most of it stays
    assert keep.numel() == block.block.ffn.hidden


@pytest.mark.parametrize('index', [0, 1])
def test_transplanted_experts_write_in_the_range_of_the_ones_that_are_not(index):
    """Tokens of a donor are at a small rms (here 0.2): the same weights on the unit-rms inputs of the trunk would give an output hundreds of times larger than the one of a
    fresh expert, and the router would learn to avoid them. After the transplant every expert of the block, the ones with and without tokens, is at one range."""
    torch.manual_seed(0)
    cfg = load_config(TEST)
    block = build_model(cfg).blocks[index]
    donor, calibration = donor_for(cfg.dim, 80, 6, 100)
    calibration['experts'] = [t * 0.2 for t in calibration['experts']]
    calibration['experts'][2] = calibration['experts'][2][:10]
    calibration['experts'][4] = None
    fresh = {i: DN._rms(block.moe.experts[i](torch.randn(400, cfg.dim))) for i in range(6)}          # the start of the experts before the transplant
    report = DN.init_block(block, donor, calibration)
    assert report['expert0']['input_scale'] < 0.5                                                       # the tokens were small
    unit = torch.randn(400, cfg.dim)
    for i in range(6):
        out = DN._rms(block.moe.experts[i](unit))
        assert 0.3 < out / fresh[i] < 3.0, (i, report[f'expert{i}']['mode'], out, fresh[i])           # fit, fallback and scalar alike, tokens or Gaussian probes


def test_init_donor_command_writes_a_checkpoint_that_train_can_start_from(tmp_path):
    from training import data as D
    from training import imgtrain
    cfg = load_config(TEST)
    tok = D.train_tokenizer(['hello there my friend'] * 8, 400)
    tok.save(str(tmp_path / 'tok.json'))
    donor, calibration = donor_for(cfg.dim, 80, 6, 100)
    torch.save({'blocks': {0: {'donor': donor, 'calibration': calibration}}}, tmp_path / 'donor.pt')
    imgtrain.main(['--config', str(TEST), '--init-donor', str(tmp_path / 'donor.pt'), '--tokenizer', str(tmp_path / 'tok.json'), '--out', str(tmp_path / 'init.pt')])
    payload = torch.load(tmp_path / 'init.pt', map_location='cpu', weights_only=False)
    assert payload['format'] == 'v0id-img-ckpt-v1' and payload['report']['block1']['expert0']['mode'] == 'fit' and 'block2' not in payload['report']
    fresh = build_model(load_config(TEST, vocab_size=tok.get_vocab_size()))
    fresh.load_state_dict(payload['state'])
    untouched = build_model(load_config(TEST, vocab_size=tok.get_vocab_size()))
    assert not torch.equal(fresh.blocks[0].moe.experts[0].gate_proj.weight, untouched.blocks[0].moe.experts[0].gate_proj.weight)     # block 1 changed
    assert fresh.blocks[0].moe.experts[0].gate_proj.weight.shape[0] == 48                                # the best 48 neurons of the donor's 80


def test_a_donor_with_fewer_experts_is_refused_and_a_narrow_donor_needs_tokens():
    cfg = load_config(TEST)
    block = build_model(cfg).blocks[0]
    donor, calibration = donor_for(cfg.dim, 80, 4, 100)
    with pytest.raises(ValueError, match='needs 6'):
        DN.init_block(block, donor, calibration)
    wide, calibration = donor_for(256, 80, 6, 100)
    calibration['experts'][1] = None
    report = DN.init_block(block, wide, calibration)                                                    # wider donor: PCA to the width of the trunk
    assert report['expert0']['mode'] == 'fit' and report['expert1']['mode'] == 'untouched'
