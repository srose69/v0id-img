"""The training kernels of v0id-img (primitives/cuda/train/ through dynamik/cuda_img.py, models/img/kernels.py and models/img/fused.py): every kernel with its
backward against the autograd of the PyTorch expressions it replaces, then the whole model against the PyTorch blocks (the loss and the gradient of every
parameter)."""
import math
import os
import shutil

import pytest
import torch
from torch.nn import functional as F

from model import build_model, load_config
from model import fused
from model.common import modulate as torch_modulate
from model.common import rms
from model.moe import normalize_logits
from .test_img_kernels import toy_model
from .test_img_model import GRID, PATH, make_batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (shutil.which('nvcc') or os.path.exists('/usr/local/cuda-12.0/bin/nvcc')),
                                reason='needs CUDA and nvcc')
CUDA = torch.device('cuda')


@pytest.fixture(scope='module')
def K():
    if shutil.which('nvcc') is None:
        os.environ['NVCC'] = '/usr/local/cuda-12.0/bin/nvcc'
    from model.kernels import Kernels
    return Kernels(CUDA)


def leaf(*shape, scale=1.0, seed=0):
    g = torch.Generator(device=CUDA).manual_seed(seed + sum(shape))
    return (torch.randn(*shape, device=CUDA, generator=g) * scale).requires_grad_()


def compare(fn_kernel, fn_torch, inputs, atol=2e-5, rtol=1e-4):
    """Both functions on the same leaves; the outputs and the gradients (against one random cotangent per output) must agree."""
    outs_k, outs_t = fn_kernel(*inputs), fn_torch(*inputs)
    outs_k, outs_t = (outs_k,) if torch.is_tensor(outs_k) else outs_k, (outs_t,) if torch.is_tensor(outs_t) else outs_t
    cot = [torch.randn_like(o) for o in outs_t]
    grads_k = torch.autograd.grad(outs_k, inputs, cot, allow_unused=True)
    grads_t = torch.autograd.grad(outs_t, inputs, cot, allow_unused=True)
    for a, b in zip(outs_k, outs_t):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    for i, (a, b) in enumerate(zip(grads_k, grads_t)):
        assert (a is None) == (b is None), f'input {i}: one gradient is None'
        if a is not None:
            torch.testing.assert_close(a, b, atol=atol * 5, rtol=rtol * 5, msg=lambda m: f'gradient of input {i}: {m}')


def test_modulate(K):
    b, n, d = 3, 40, 64
    x, m, delta = leaf(b * n, d), leaf(b, 3, d), leaf(3, d, scale=0.1)
    ref = lambda x, m, delta: torch_modulate(x.view(b, n, d), (m + delta)[:, 0:1], (m + delta)[:, 1:2]).reshape(b * n, d)
    compare(lambda x, m, delta: fused.Modulate.apply(K, x, m, delta, n, 1e-6), ref, [x, m, delta])


@pytest.mark.parametrize('dil', [1, 2, 4])
def test_dw_gate(K, dil):
    b, h, w, d = 2, 9, 11, 32
    y, u, taps, m, delta = leaf(b, h, w, d), leaf(b, h, w, d), leaf(9, d), leaf(b, 3, d), leaf(3, d, scale=0.1)
    def ref(y, u, taps, m, delta):
        conv = F.conv2d(u.permute(0, 3, 1, 2), taps.t().reshape(d, 1, 3, 3), padding=dil, dilation=dil, groups=d).permute(0, 2, 3, 1)
        return y + (m + delta)[:, 2][:, None, None, :] * conv
    compare(lambda *a: fused.DwGate.apply(K, *a, dil), ref, [y, u, taps, m, delta])


@pytest.mark.parametrize('with_memory', [False, True])
def test_expert_activations(K, with_memory):
    n, h = 37, 24
    g, v, e = leaf(n, h), leaf(n, h), leaf(n, h)
    if with_memory:
        compare(lambda g, v, e: fused.SwigluAct.apply(K, g, v, e), lambda g, v, e: F.silu(g) * (v + e), [g, v, e])
    else:
        compare(lambda g, v: fused.SwigluAct.apply(K, g, v, None), lambda g, v: F.silu(g) * v, [g, v])
    z = leaf(n, 5 * h)
    def ref(z, e=None):
        f, gs = z[:, :h], z[:, h:].view(n, 4, h)
        return (F.silu(gs) * (f[:, None] - gs + (0 if e is None else e[:, None]))).sum(1)
    if with_memory:
        compare(lambda z, e: fused.SwimgluAct.apply(K, z, e), ref, [z, e])
    else:
        compare(lambda z: fused.SwimgluAct.apply(K, z, None), ref, [z])


@pytest.mark.parametrize('with_memory', [False, True])
def test_gather_and_combine(K, with_memory):
    rows, k, e, d, dr, n = 90, 3, 8, 64, 16, 30
    idx = torch.stack([torch.randperm(e)[:k] for _ in range(rows)]).int().to(CUDA)
    counts, offsets, order, pos_of, expert_of = K.bucket(idx, e)
    tok, ex = order.long() // k, expert_of.long()
    u, mem, a, c = leaf(rows, d), leaf(rows, dr), leaf(e, d, scale=0.1), leaf(e, d, scale=0.1)
    def gather_ref(u, mem, a, c):
        return u[tok] * (1 + a[ex]) + c[ex], mem[tok]
    if with_memory:
        compare(lambda *t: fused.Gather.apply(K, *t, order, pos_of, expert_of, offsets, k), gather_ref, [u, mem, a, c])
    else:
        compare(lambda u, a, c: fused.Gather.apply(K, u, None, a, c, order, pos_of, expert_of, offsets, k)[0], lambda u, a, c: gather_ref(u, mem, a, c)[0], [u, a, c])
    y_experts, wgt, y, m, delta = leaf(rows * k, d), leaf(rows, k).abs().detach().requires_grad_(), leaf(rows, d), leaf(rows // n, 3, d), leaf(3, d, scale=0.1)
    def combine_ref(Y, wgt, y, m, delta):
        z = (wgt[:, :, None] * Y[pos_of.long().view(rows, k)]).sum(1)
        gate = (m + delta)[:, 2].repeat_interleave(n, 0)
        return y + gate * z, z
    compare(lambda *t: fused.Combine.apply(K, t[0], pos_of, *t[1:], k, n), combine_ref, [y_experts, wgt, y, m, delta])


@pytest.mark.parametrize('experts,k,min_new', [(16, 4, 1), (6, 2, 1), (130, 5, 2)])
def test_route_weights(K, experts, k, min_new):
    rows = 200
    logits, bias = leaf(rows, experts, scale=2.0), torch.randn(experts, device=CUDA) * 0.2
    def kernel(logits):
        idx, wgt = fused.Route.apply(K, logits, bias, None, k, min_new)
        return wgt
    idx = fused.Route.apply(K, logits, bias, None, k, min_new)[0]
    def ref(logits):
        return normalize_logits(logits).gather(-1, idx.long()).softmax(-1) * k           # the gradient reaches the logits of every expert through the normalisation
    compare(kernel, ref, [logits])


def test_ssm_chain(K):
    rows, rho, n = 50, 16, 4
    pre, p, bv, cv, a_log = leaf(rows, rho), leaf(rows, rho), leaf(rows, n, scale=0.5), leaf(rows, n, scale=0.5), leaf(rho, n, scale=0.3)
    def ref(pre, p, bv, cv, a_log):
        a, state, outs = -torch.exp(a_log), None, []
        for scale in (1.0, 0.5, 2.0):
            delta = F.softplus(pre)
            write = (delta * p * scale)[..., None] * bv[:, None, :]
            state = write if state is None else torch.exp(delta[..., None] * a) * state + write
            outs.append((state * cv[:, None, :]).sum(-1))
        return torch.cat(outs, 1)
    def kernel(pre, p, bv, cv, a_log):
        a, state, outs = -torch.exp(a_log), None, []
        for scale in (1.0, 0.5, 2.0):
            state, out = fused.Ssm.apply(K, state, pre, p * scale, bv, cv, a)
            outs.append(out)
        return torch.cat(outs, 1)
    compare(kernel, ref, [pre, p, bv, cv, a_log], atol=5e-5, rtol=2e-4)


@pytest.mark.parametrize('topk,c', [(4, 60), (2, 13), (4, 3)])
def test_memory(K, topk, c):
    b, n, dr = 2, 30, 24
    scores, values = leaf(b * n, c, scale=3.0), leaf(b, c, dr)
    bias = torch.randn(b, c, device=CUDA) * 0.1
    valid = torch.rand(b, c, device=CUDA) > 0.25
    valid[1, :] = False                                                                       # an item without any candidate reads nothing
    k = min(topk, c)
    def kernel(scores, values):
        return fused.Memory.apply(K, scores, bias, valid.to(torch.uint8), values, k, n)[0]
    def ref(scores, values):
        a = scores.view(b, n, c)
        alpha = torch.sigmoid(torch.sign(a) * a.abs().clamp_min(1e-6).sqrt())
        chosen = torch.topk((alpha + bias[:, None]).masked_fill(~valid[:, None], float('-inf')), k, dim=-1).indices
        alpha_k = alpha.gather(-1, chosen) * valid.gather(1, chosen.reshape(b, -1)).reshape(chosen.shape)
        weights = alpha_k / alpha_k.sum(-1, keepdim=True).clamp_min(1e-9)
        gathered = values.gather(1, chosen.reshape(b, -1, 1).expand(-1, -1, dr)).reshape(b, n, -1, dr)
        return (gathered * weights[..., None]).sum(-2).reshape(b * n, dr)
    compare(kernel, ref, [scores, values], atol=5e-5, rtol=2e-4)


def test_the_sums_over_rows_are_the_same_on_every_run(K):
    """No atomic adds of floats: the gradient of the modulation, the taps and the gates is bitwise reproducible."""
    b, n, d = 4, 333, 64
    x, m, delta = leaf(b * n, d), leaf(b, 3, d), leaf(3, d)
    cot = torch.randn(b * n, d, device=CUDA)
    first = torch.autograd.grad(fused.Modulate.apply(K, x, m, delta, n, 1e-6), [m, delta], cot)
    for _ in range(3):
        again = torch.autograd.grad(fused.Modulate.apply(K, x, m, delta, n, 1e-6), [m, delta], cot)
        assert all(torch.equal(a, c) for a, c in zip(first, again))


# ---------------------------------------------------------------------------------------------------------- the whole model
def loss_and_grads(model, batch, kernels):
    (model.enable_kernels(inference=False) if kernels else model.disable_kernels())
    model.train().zero_grad()
    batch = {key: v.to(CUDA) for key, v in batch.items()}
    prefix = model.encode_prompt(batch['ids'], batch['stat'])
    out = model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'])
    loss = sum(v.float().pow(2).mean() for _, v in out.velocities) + out.signature.pow(2).mean()
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}, out


def test_the_model_trains_the_same_with_the_kernels():
    model, cfg = toy_model(5)
    batch = make_batch(cfg)
    ref_loss, ref_grads, ref_out = loss_and_grads(model, batch, False)
    loss, grads, out = loss_and_grads(model, batch, True)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out.signature, ref_out.signature, atol=1e-5, rtol=1e-4)
    assert set(grads) == set(ref_grads), set(grads) ^ set(ref_grads)
    assert any(name.startswith('blocks.0.ssm') for name in grads) and any('mem_proj' in name for name in grads) and any('reader' in name for name in grads)
    for name, grad in grads.items():
        scale = ref_grads[name].abs().max().clamp_min(1e-8)
        assert (grad - ref_grads[name]).abs().max() / scale < 2e-3, f'{name}: relative difference {(grad - ref_grads[name]).abs().max() / scale:.2e}'


def test_a_step_with_the_kernels_lowers_the_loss():
    model, cfg = toy_model(6)
    batch = make_batch(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(12):
        loss, _, _ = loss_and_grads(model, batch, True)
        optimizer.step()
        model.update_router_bias()
        losses.append(float(loss))
    assert losses[-1] < losses[0] * 0.9


def test_an_nvfp4_qat_model_trains_with_the_kernels():
    pytest.importorskip('mlops.optim')
    from training.imgrun import qat_include
    from training.qat import convert_to_qat
    model, cfg = toy_model(7)
    convert_to_qat(model, CUDA, include=qat_include)
    batch = make_batch(cfg)
    ref_loss, ref_grads, _ = loss_and_grads(model, batch, False)
    loss, grads, _ = loss_and_grads(model, batch, True)
    torch.testing.assert_close(loss, ref_loss, atol=1e-4, rtol=1e-3)
    assert set(grads) == set(ref_grads)


def test_the_recomputed_experts_give_the_same_gradients_on_the_training_kernels(K):
    from tests.test_img_variants import build, make_batch, forward
    grads = []
    for on in (False, True):
        model, cfg = build('static', seed=5)
        model.to(CUDA).train()
        model.enable_kernels(inference=False)
        model.set_checkpointing(on)
        batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
        out = forward(model, batch)
        sum(v.float().pow(2).mean() for _, v in out.velocities).backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    scale = max(float(g.abs().max()) for g in grads[0].values())
    for name in grads[0]:
        assert float((grads[0][name] - grads[1][name]).abs().max()) < 1e-4 * scale, name
