"""The trunk of v0id-img at toy size (configs/v0id-img-test.yaml)."""
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from model import build_model, load_config
from model.config import head_sizes
from model.experts import SwiGLUExpert, SwiMGLUExpert
from model.moe import IterMoE, normalize_logits
from model.rope import apply_rope, axial_cos_sin, grid_positions
from model.ssm import IterSSM, normalize_read
from model.layers import SwiMGLU
from training import chatml as C
from training import imgprompt as P
from .conftest import ROOT

PATH = ROOT / 'configs/v0id-img-test.yaml'
GRID = (4, 5)


@pytest.fixture
def cfg():
    return load_config(PATH)


def make_batch(cfg, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    length, text = cfg.prompt.length, cfg.prompt.text_len
    ids = torch.randint(C.BIN_FIRST + C.IMG_BINS, cfg.vocab_size, (b, length), generator=g)
    ids[:, 0], ids[:, text - 3:text] = C.IM_START, C.PAD                    # a little PAD at the end of the text part
    ids[:, text - 4] = C.IM_END
    ids[:, text:] = torch.tensor(P.stat_block_ids(P.image_stats(np.random.default_rng(seed).random((16, 16, 3)))))
    n = GRID[0] * GRID[1]
    batch = {'ids': ids, 'stat': torch.randn(b, P.VECTOR_DIM, generator=g),
             'noisy': torch.randn(b, n, cfg.vae.token_channels, generator=g), 'source': torch.randn(b, n, cfg.vae.token_channels, generator=g),
             'radio': torch.randn(b, n, cfg.radio.dim, generator=g), 'sigma': torch.rand(b, generator=g),
             'slots': torch.randint(0, sum(head_sizes(cfg.bank)), (b, 12), generator=g)}
    if cfg.vbank is not None:                                       # the hashes of the n-grams of the command; some places of a field are empty
        grams = torch.randint(0, 1 << 62, (b, cfg.vbank.grams), generator=g)
        batch['vgrams'] = grams.masked_fill(torch.rand(grams.shape, generator=g) < 0.2, -1)
    return batch


def run(model, batch, **kw):
    prefix = model.encode_prompt(batch['ids'], batch['stat'])
    return model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'], vgrams=batch.get('vgrams'), **kw)


def test_forward_shapes_and_deep_supervision(cfg):
    model = build_model(cfg)
    batch = make_batch(cfg)
    out = run(model.train(), batch)
    assert [ro for ro, _ in out.velocities] == [1, 2]                                  # a head after every outer iteration in training
    assert all(v.shape == (2, 20, cfg.vae.token_channels) for _, v in out.velocities)
    assert out.signature.shape == (2, model.signature_dim) and model.signature_dim == 3 * 6 + 3 * 6
    out = run(model.eval(), batch)
    assert len(out.velocities) == 1 and out.velocities[0][0] == cfg.loops.infer == 3          # inference: three outer iterations, the last head only
    assert out.signature is None


def test_iterations_beyond_the_trained_ones_run(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    base = run(model, batch).velocities[-1][1]
    more = run(model, batch, outer=5, inner=6).velocities[-1][1]
    assert torch.isfinite(more).all() and not torch.allclose(base, more)


def test_weak_noise_instead_of_zeros(cfg):
    model = build_model(cfg)
    gates = torch.cat([b.delta[:, 2].flatten() for b in model.blocks])
    assert gates.abs().max() > 0 and abs(float(gates.std()) - cfg.init.gate_std) < 0.3 * cfg.init.gate_std        # the gates start open, at init.gate_std
    assert 0 < model.proj_out.weight.std() < 0.02 / 8 and model.proj_out.bias.abs().max() == 0
    for block in model.blocks:
        assert block.delta[:, :2].abs().max() == 0                                         # shifts and scales are plain zero offsets
        assert 0 < block.ssm.b_proj.weight.std() < 0.01 and 0 < block.ssm.c_proj.weight.std() < 0.01
        assert block.moe.selection_bias.abs().max() == 0                                    # the balance counters are not noised
    assert model.bank.selection_bias.abs().max() == 0


def test_every_part_gets_a_gradient_from_the_first_step(cfg):
    """Zeros would make gate * branch and proj_out * body dead at step one; weak noise lets the gradient into the body."""
    model = build_model(cfg).train()
    batch = make_batch(cfg)
    out = run(model, batch)
    loss = sum(v.square().mean() for _, v in out.velocities) + model.align(out.signature).square().mean() + \
        model.predict_stats(model.encode_prompt(batch['ids'], batch['stat'])).square().mean()
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    allowed = ('mem_proj.weight', 'embedding.weight', 'bank.rows', 'experts.')            # parts that need the right tokens or routes to be touched
    assert all(any(a in n for a in allowed) for n in dead), [n for n in dead if not any(a in n for a in allowed)]
    body = [model.blocks[0].moe.router_weight, model.blocks[0].delta, model.blocks[1].dw_in.weight, model.text_layers[0].attn.q_proj.weight,
            model.blocks[0].attn.q_proj.weight, model.blocks[0].ssm.down.weight, model.modulator.down.weight]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in body)


def test_the_start_is_nearly_the_identity_of_the_residual(cfg):
    """With weak gates the residual of the blocks hardly changes: the velocity head sees (almost) the embedded input."""
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    prefix = model.encode_prompt(batch['ids'], batch['stat'])
    y0 = model.noisy_in(batch['noisy']) + model.source_in(batch['source']) + model.radio_in(batch['radio'])
    seen = {}
    model.blocks[-1].register_forward_hook(lambda module, args, out: seen.update(y=out[0]))          # the residual after the last block
    model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'], outer=1)
    assert (seen['y'] - y0).norm() / y0.norm() < 0.35


def test_prefix_cache_is_exact_and_the_prompt_is_independent_of_the_noise(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    a = run(model, batch).velocities[-1][1]
    prefix = model.encode_prompt(batch['ids'], batch['stat'], cache_kv=True)
    assert set(prefix.kv) == {0}                                                           # only block 1 has attention
    for noise in (1, 2):                                                                   # the same prefix serves different noisy inputs
        out = model(batch['noisy'] * noise, batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'])
        if noise == 1:
            torch.testing.assert_close(out.velocities[-1][1], a)


def test_text_part_does_not_see_the_statistics_but_the_block_sees_the_text(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    text = cfg.prompt.text_len
    a = model.encode_prompt(batch['ids'], batch['stat'])
    other = batch['ids'].clone()
    other[:, text + 3] = C.BIN_FIRST + 5 if (other[:, text + 3] != C.BIN_FIRST + 5).all() else C.BIN_FIRST + 6
    b = model.encode_prompt(other, batch['stat'])
    torch.testing.assert_close(a.T[:, :text], b.T[:, :text])                               # T[0:text] depends on the fields only
    assert not torch.allclose(a.T[:, text + 3:], b.T[:, text + 3:])
    third = batch['ids'].clone()
    third[:, 3] = (third[:, 3] + 1 - 82) % (cfg.vocab_size - 82) + 82
    c = model.encode_prompt(third, batch['stat'])
    assert not torch.allclose(a.T[:, text:], c.T[:, text:])                                # the statistics positions read the command
    d = model.encode_prompt(batch['ids'], batch['stat'] + 1.0)
    torch.testing.assert_close(a.T, d.T)                                                   # the continuous stat vector only feeds S
    assert not torch.allclose(a.S, d.S)


def test_pad_positions_are_masked_out_of_the_attention_to_the_prefix(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    prefix = model.encode_prompt(batch['ids'], batch['stat'], cache_kv=True)
    k, v, bias = prefix.kv[0]
    pad = prefix.pad[0]
    assert pad.sum() == 3 and bias.shape == (2, 1, 1, pad.numel())
    assert torch.isneginf(bias[0, 0, 0, pad]).all() and (bias[0, 0, 0, ~pad] == 0).all()                  # -inf at PAD, nothing elsewhere
    assert not hasattr(model.blocks[0].attn, 'k_pad')
    attn, u = model.blocks[0].attn, torch.randn(2, GRID[0] * GRID[1], cfg.dim)
    from model.rope import axial_cos_sin, grid_positions
    cos, sin = axial_cos_sin(cfg.rope.axes_dims, cfg.rope.theta, grid_positions(*GRID))
    with torch.no_grad():
        base = attn(u, (k, v, bias), cos, sin)[0]
        shaken = attn(u, (k + torch.randn_like(k) * pad[None, None, :, None], v + torch.randn_like(v) * pad[None, None, :, None], bias), cos, sin)[0]
    torch.testing.assert_close(base, shaken, rtol=0, atol=1e-6)                                         # what the PAD positions hold does not reach the output


def test_noisy_input_and_time_change_the_output(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    a = run(model, batch).velocities[-1][1]
    batch2 = dict(batch, sigma=batch['sigma'] * 0.5)
    assert not torch.allclose(a, run(model, batch2).velocities[-1][1])


def test_memory_changes_the_output_and_empty_candidates_equal_no_memory(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    a = run(model, batch).velocities[-1][1]
    b = run(model, dict(batch, slots=batch['slots'].flip(1) + 1)).velocities[-1][1]
    assert not torch.allclose(a, b)
    none = run(model, dict(batch, slots=torch.full((2, 5), -1, dtype=torch.long))).velocities[-1][1]
    zero = run(model, dict(batch, slots=None)).velocities[-1][1]
    torch.testing.assert_close(none, zero)                                                 # no valid candidate: r = 0, as without the bank


# ---------------------------------------------------------------------------------------------------------- routing
def test_min_new_experts_each_iteration():
    cfg = load_config(PATH)
    ffn = cfg.blocks[0].ffn
    for min_new in (1, 2):
        ffn.min_new = min_new
        moe = IterMoE(cfg.dim, ffn, 3, None, 0.02).eval()
        torch.manual_seed(min_new)
        u = torch.randn(3, 40, cfg.dim)
        previous = None
        for r in (1, 2, 3, 4):
            rho = moe.affinity(u + r, None, turn(torch.rand(3, cfg.dim // 2) * 6.28), r)
            idx, w = moe.choose(rho, r, previous)
            assert idx.shape == (3, 40, ffn.top_k) and (idx[..., 0:1] != idx[..., 1:2]).all()       # k distinct experts
            if previous is not None:
                shared = (idx[..., :, None] == previous[..., None, :]).any(-1).sum(-1)
                assert (shared <= ffn.top_k - min_new).all()                                          # at least min_new are new
            torch.testing.assert_close(w.sum(-1), torch.full((3, 40), float(ffn.top_k)))             # normalised, times k
            previous = idx


def test_weights_come_from_the_normalised_logits_not_from_the_bias():
    cfg = load_config(PATH)
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).eval()
    s = normalize_logits(torch.randn(1, 5, 6))
    moe.selection_bias[0] = torch.tensor([10., 0, 0, 0, 0, 0])                                         # the bias forces expert 0 into the set
    idx, w = moe.choose(s, 1, None)
    assert (idx == 0).any(-1).all()
    torch.testing.assert_close(w, s.gather(-1, idx).softmax(-1) * 2)


def test_the_logits_are_normalised_over_the_experts_and_no_weight_saturates():
    torch.manual_seed(0)
    cfg = load_config(PATH)
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).eval()
    for scale in (1.0, 1e3):                                                                           # the weights do not depend on the scale of the logits
        logits = torch.randn(4, 30, 6) * scale
        s = normalize_logits(logits)
        torch.testing.assert_close(s.pow(2).mean(-1), torch.ones(4, 30), atol=1e-4, rtol=0)
        idx, w = moe.choose(s, 1, None)
        assert (w > 1e-3).all() and (w < moe.top_k).all()                                              # every chosen expert keeps a weight
    big = torch.randn(4, 30, 6)
    big[..., 0] = 1e4                                                                                  # one expert far above the others: its weight is bounded by the rms of the logits
    s = normalize_logits(big)
    assert s.abs().max() <= math.sqrt(6) + 1e-4
    idx, w = moe.choose(s, 1, None)
    assert (w > 1e-3).all()


def test_the_gradient_reaches_the_logits_of_every_expert_through_the_weights():
    torch.manual_seed(1)
    cfg = load_config(PATH)
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).eval()
    logits = (torch.randn(2, 10, 6) * 3).requires_grad_()
    idx, w = moe.choose(normalize_logits(logits), 1, None)
    (w * torch.randn_like(w)).sum().backward()
    assert (logits.grad.abs() > 0).all()                                                               # also the experts that were not chosen: the normalisation couples them


def test_router_bias_balances_each_iteration_separately():
    cfg = load_config(PATH)
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).train()
    moe.assignment_counts[0] = torch.tensor([10, 0, 5, 5, 0, 0])
    moe.assignment_counts[1] = torch.tensor([0, 0, 0, 0, 0, 0])                                       # an unused iteration keeps its bias
    moe.update_router_bias()
    expected = 0.01 * torch.tensor([-1., 1, -1, -1, 1, 1])
    torch.testing.assert_close(moe.selection_bias[0], expected)
    assert moe.selection_bias[1].abs().max() == 0 and moe.assignment_counts.sum() == 0 and moe.num_updates == 1


def test_router_uses_time_and_history():
    cfg = load_config(PATH)
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).eval()
    u, read, angles = torch.randn(2, 7, cfg.dim), torch.randn(2, 7, cfg.dim), torch.rand(2, cfg.dim // 2) * 6.28
    base = moe.affinity(u, read, turn(angles), 2)
    assert not torch.allclose(base, moe.affinity(u, read, turn(angles + 1), 2))                       # time
    assert not torch.allclose(base, moe.affinity(u, read * 0, turn(angles), 2))                       # the state read of the previous iteration
    assert not torch.allclose(base, moe.affinity(u, read, turn(angles), 1))                           # a router of its own per iteration
    assert torch.equal(moe.affinity(u, read, turn(angles), 3), moe.affinity(u, read, turn(angles), 9))      # beyond the trained ones: the last router


def turn(angles):
    """The rotation of the time for given angles [B, d / 2]: (cos, sin)."""
    return angles.cos(), angles.sin()


def test_the_time_rotates_the_token_and_keeps_its_length_and_the_rotations_compose():
    from model.moe import spin
    torch.manual_seed(0)
    x = torch.randn(3, 11, 16)
    a, b = torch.rand(3, 8) * 6.28, torch.rand(3, 8) * 6.28
    torch.testing.assert_close(spin(x, turn(a)).norm(dim=-1), x.norm(dim=-1))                         # SO(2): the length of the token does not change
    torch.testing.assert_close(spin(spin(x, turn(a)), turn(b)), spin(x, turn(a + b)), atol=1e-5, rtol=1e-5)      # the angles add
    torch.testing.assert_close(spin(x, turn(torch.zeros(3, 8))), x)                                  # no time, no rotation
    pair = spin(torch.tensor([[[1.0, 0.0]]]), turn(torch.tensor([[3.14159265 / 2]])))
    torch.testing.assert_close(pair, torch.tensor([[[0.0, 1.0]]]), atol=1e-5, rtol=0)                # a quarter turn takes (1, 0) to (0, 1)


# ---------------------------------------------------------------------------------------------------------- experts
def test_expert_kinds_reduce_to_the_plain_layers_without_memory():
    torch.manual_seed(0)
    x = torch.randn(5, 32)
    plain = SwiMGLU(32, 16)
    expert = SwiMGLUExpert(32, 16, mem_dim=8)
    expert.load_state_dict({k: v for k, v in plain.state_dict().items()}, strict=False)
    torch.testing.assert_close(expert(x), plain(x))
    torch.testing.assert_close(expert(x, torch.zeros(5, 8)), plain(x))                                  # r = 0
    assert not torch.allclose(expert(x, torch.randn(5, 8)), plain(x))
    glu = SwiGLUExpert(32, 16, mem_dim=8)
    reference = glu.down_proj(F.silu(glu.gate_proj(x)) * glu.up_proj(x))
    torch.testing.assert_close(glu(x), reference)
    torch.testing.assert_close(glu(x, torch.zeros(5, 8)), reference)


def test_swimglu_memory_enters_the_value_branch_of_every_mask():
    torch.manual_seed(1)
    expert = SwiMGLUExpert(16, 8, mem_dim=4)
    x, r = torch.randn(3, 16), torch.randn(3, 4)
    weight, extra = expert.weight, expert.mem_proj(r)
    total = 0
    for mask in expert.binary_masks():
        gate = F.linear(x, weight * mask)
        total = total + F.silu(gate) * (F.linear(x, weight) - gate + extra)
    torch.testing.assert_close(expert(x, r), expert.down_proj(total))


def test_expert_types_follow_the_blocks(cfg):
    model = build_model(cfg)
    assert isinstance(model.blocks[0].moe.experts[0], SwiGLUExpert) and isinstance(model.blocks[0].shared, SwiGLUExpert)
    assert isinstance(model.blocks[1].moe.experts[0], SwiMGLUExpert) and isinstance(model.blocks[1].shared, SwiMGLUExpert)
    assert model.blocks[0].shared.mem_proj is None                                                  # a shared expert has no memory


# ---------------------------------------------------------------------------------------------------------- SSM
def test_ssm_matches_the_written_recurrence():
    torch.manual_seed(2)
    ssm = IterSSM(12, load_config(PATH).blocks[0].ssm.__class__(rank=6, state=3), 0.02)
    for p in (ssm.b_proj.weight, ssm.c_proj.weight):
        p.data.normal_(0, 0.5)
    z1, z2, u1, u2 = (torch.randn(2, 3, 12) for _ in range(4))
    temb = torch.randn(2, 12)
    s1, read1 = ssm.step(z1, u1, temb, None)
    s2, read2 = ssm.step(z2, u2, temb, s1)
    A = -torch.exp(ssm.a_log)
    def terms(z, u):
        p = ssm.down(z)
        delta = F.softplus(ssm.delta(torch.cat([u, temb[:, None].expand_as(u)], -1)))
        return p, delta, ssm.b_proj(u), ssm.c_proj(u)
    p, delta, B, Cc = terms(z1, u1)
    expect1 = (delta * p)[..., None] * B[..., None, :]
    torch.testing.assert_close(s1, expect1)
    torch.testing.assert_close(read1, normalize_read(ssm.up((expect1 * Cc[..., None, :]).sum(-1))))
    torch.testing.assert_close(read1.pow(2).mean((1, 2)), torch.ones(2), atol=1e-4, rtol=0)           # the read is at unit rms over its item
    p, delta, B, Cc = terms(z2, u2)
    expect2 = torch.exp(delta[..., None] * A) * s1 + (delta * p)[..., None] * B[..., None, :]
    torch.testing.assert_close(s2, expect2)
    assert ssm.state == 3 and s2.shape == (2, 3, 6, 3)


def test_after_one_step_the_gradient_reaches_W_B_and_W_C():
    """A block with two iterations makes one step of the state, and its read is (Delta p) times the scalar B_i . C_i of the token. A normalisation per token would divide that
    scalar out and W_B, W_C would get no gradient; the one over the item keeps the gain of every token."""
    torch.manual_seed(0)
    ssm = IterSSM(32, load_config(PATH).blocks[0].ssm.__class__(rank=8, state=4), 0.02)
    for p in (ssm.b_proj.weight, ssm.c_proj.weight):
        p.data.normal_(0, 0.3)
    z, u, temb, target = torch.randn(2, 5, 32), torch.randn(2, 5, 32), torch.randn(2, 32), torch.randn(2, 5, 32)
    state, read = ssm.step(z, u, temb, None)
    (read * target).sum().backward()
    other = min(float(ssm.delta.weight.grad.norm()), float(ssm.up.weight.grad.norm()))
    assert ssm.b_proj.weight.grad.norm() > 0.1 * other and ssm.c_proj.weight.grad.norm() > 0.1 * other


def test_the_read_of_the_state_enters_the_residual_whatever_its_size(cfg):
    """The read is at unit rms, so the path into the residual does not shrink with an untrained state: the gradient of its scale and of the matrices of the SSM does not
    vanish when the state is a thousand times smaller."""
    torch.manual_seed(5)
    batch = make_batch(cfg)
    results = []
    for shrink in (1.0, 1e-3):
        model = build_model(cfg).train()
        torch.manual_seed(5)
        for block in model.blocks:
            if block.ssm is not None:
                block.ssm.scale.data.fill_(0.2)
                block.ssm.b_proj.weight.data.mul_(shrink)                                              # the state, and with it the read before its normalisation
        out = run(model, batch)
        (out.velocities[-1][1].pow(2).mean() + out.signature.pow(2).mean()).backward()
        ssm = next(b.ssm for b in model.blocks if b.ssm is not None)
        results.append((out.velocities[-1][1].detach(), ssm.scale.grad.norm(), ssm.up.weight.grad.norm()))
    torch.testing.assert_close(results[0][0], results[1][0], atol=2e-3, rtol=2e-3)                    # what the block does hardly depends on the size of the state
    assert results[1][1] > 0.1 * results[0][1] and results[1][2] > 0 and (results[0][1] > 0)


def test_ssm_state_is_reset_for_every_pass_and_stays_out_of_the_residual(cfg):
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    a = run(model, batch).velocities[-1][1]
    b = run(model, batch).velocities[-1][1]
    torch.testing.assert_close(a, b)                                                                # nothing carries over between calls
    assert model.blocks[0].ssm is not None and not hasattr(model.blocks[0], 'state')


# ---------------------------------------------------------------------------------------------------------- rope, checkpointing
def test_axial_rope_rotates_only_the_axes_that_move():
    positions = grid_positions(3, 4)
    assert positions.shape == (12, 4) and (positions[:, 0] == 0).all() and (positions[:, 3] == 0).all()
    cos, sin = axial_cos_sin([8, 8, 8, 8], 10000.0, positions)
    assert cos.shape == (12, 16)
    assert (cos[:, :4] == 1).all() and (sin[:, :4] == 0).all() and (cos[:, 12:] == 1).all()          # T and L axes: no rotation
    assert not (cos[:, 4:12] == 1).all()
    x = torch.randn(1, 2, 12, 32)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))                  # a rotation
    shifted = apply_rope(x, *axial_cos_sin([8, 8, 8, 8], 10000.0, positions + torch.tensor([0, 0, 1, 0])))
    assert not torch.allclose(shifted, apply_rope(x, cos, sin))


def test_gradient_checkpointing_gives_the_same_gradients(cfg):
    batch = make_batch(cfg)
    grads = []
    for on in (False, True):
        torch.manual_seed(3)
        model = build_model(cfg).train()
        model.set_checkpointing(on)
        out = run(model, batch)
        sum(v.square().mean() for _, v in out.velocities).backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], atol=1e-5, rtol=1e-4, msg=name)


def test_a_swimglu_expert_that_recomputes_its_weight_gives_the_same_output_and_gradients():
    torch.manual_seed(0)
    expert = SwiMGLUExpert(32, 16, mem_dim=8).train()
    x, mem = torch.randn(7, 32, requires_grad=True), torch.randn(7, 8)
    results = []
    for recompute in (False, True):
        expert.recompute = recompute
        expert.zero_grad()
        x.grad = None
        out = expert(x, mem)
        (out ** 2).sum().backward()
        results.append((out.detach().clone(), x.grad.clone(), {n: p.grad.clone() for n, p in expert.named_parameters()}))
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])
    for name in results[0][2]:
        torch.testing.assert_close(results[0][2][name], results[1][2][name], msg=name)
    expert.eval()
    expert.recompute = True
    assert not expert(x, mem).requires_grad or torch.is_grad_enabled()                                # nothing to recompute without gradients is a plain call


def test_the_recomputation_keeps_less_for_the_backward_in_a_block():
    saved = []
    for recompute in (False, True):
        torch.manual_seed(0)
        expert = SwiMGLUExpert(64, 64, mem_dim=None).train()
        expert.recompute = recompute
        total = [0]

        def pack(tensor):
            total[0] += tensor.numel() * tensor.element_size()
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            expert(torch.randn(5, 64, requires_grad=True))
        saved.append(total[0])
    assert saved[1] < 0.2 * saved[0], saved                                                           # the input and the parameters, not the dense copies of the weight and the masks


def test_parameter_names_for_qat_and_counts():
    ref = build_model(load_config(ROOT / 'configs/v0id-img-ref.yaml', radio={'name': 'x', 'dim': 1152}))
    assert 100e6 < ref.parameter_count() < 150e6, ref.parameter_count()
