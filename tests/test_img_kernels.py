"""The CUDA kernels of v0id-img inference (primitives/cuda/img.cuh through dynamik/cuda_img.py and models/img/fast.py) against the PyTorch blocks."""
import copy
import math
import shutil

import pytest
import torch
from torch.nn import functional as F

from model import build_model, load_config
from model.block import LOOP0
from model.common import modulate as torch_modulate
from model.common import rms
from .conftest import ROOT
from .test_img_model import GRID, PATH, make_batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (shutil.which('nvcc') or __import__('os').path.exists('/usr/local/cuda-12.0/bin/nvcc')),
                                reason='needs CUDA and nvcc')
CUDA = torch.device('cuda')


@pytest.fixture(scope='module')
def K():
    import os
    if shutil.which('nvcc') is None:
        os.environ['NVCC'] = '/usr/local/cuda-12.0/bin/nvcc'
    from model.kernels import Kernels
    return Kernels(CUDA)


def test_the_kernels_of_a_model_live_in_its_folder(monkeypatch, tmp_path):
    from dynamik.build import kernel_dir
    monkeypatch.setenv('V0ID_KERNEL_DIR', str(tmp_path))
    assert kernel_dir('anything') == str(tmp_path)                                   # one folder for everything, as the tests use
    monkeypatch.delenv('V0ID_KERNEL_DIR')
    folder = ROOT / 'kernels' / '.test-folder'
    try:
        assert kernel_dir('.test-folder') == str(folder) and folder.is_dir()
    finally:
        folder.rmdir()


def tol(dtype):
    return dict(atol=2e-5, rtol=1e-4) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)


DTYPES = [torch.float32, torch.float16]


def test_a_model_runs_on_kernels_that_have_its_sizes_baked_in(monkeypatch, tmp_path):
    from .test_img_model import run
    monkeypatch.setenv('V0ID_KERNEL_DIR', str(tmp_path))
    cfg = load_config(PATH)
    model = build_model(cfg).to(CUDA)
    batch = {key: value.to(CUDA) for key, value in make_batch(cfg).items()}
    model.enable_kernels()
    with torch.no_grad():
        run(model.eval(), batch)                                                          # the inference kernels
    run(model.train(), batch).velocities[-1][1].pow(2).mean().backward()                  # the training kernels, forward and backward
    assert model._kernels.lib.misses == {}                                                # every call found the instance with its sizes
    assert len(model._kernels.lib.entries[('body', 'f32')][1]) == 2                       # the two blocks of the toy model ran by one call each (two different instances)
    infer, train = next(tmp_path.glob('infer_*.cu')).read_text(), next(tmp_path.glob('train_*.cu')).read_text()
    assert 'v0img_modulate_f32__D128(' in infer and 'v0img_dw_gate_f16__D128_dil2(' in infer and 'modulate<float, 128>(' in infer and 'if (D != 128) return 1000;' in infer
    assert 'v0img_route__E6_K2_min_new1(' in infer and 'v0img_ssm_step_f32__rho16_n4(' in infer and 'v0tr_gather_backward__D128_Dr16_K2(' in train
    assert 'v0tr_swiglu_forward(' in train and not list(tmp_path.glob('cuda_img_*'))      # the generic library was not built
    assert 'body<float, 1, 128, 48, 64, 6, 2, 1, 16, 16, 0, 0, 16, 4, 1, 0, 0>(' in infer   # a whole block with its sizes: SwiGLU, D 128, h 48, shared 64, 6 experts, 2 chosen, ...


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('padded_below, grouped_below', [(0, 0), (10 ** 9, 0), (0, 10 ** 9)], ids=['expert by expert', 'padded batched GEMMs', 'grouped GEMM'])
@pytest.mark.parametrize('block', [0, 1])                                                  # the toy model has SwiGLU and SwiMGLU blocks, with the memory and without it
def test_the_experts_of_a_block_in_one_call_equal_the_torch_path(dtype, padded_below, grouped_below, block):
    from model import fast
    cfg = load_config(PATH)
    model = build_model(cfg).to(CUDA)
    if dtype == torch.float16:
        model.half()
    model.enable_kernels()
    fb = model._fast.blocks[block]
    torch.manual_seed(block)
    b, n, d, kk = 2, 20, cfg.dim, fb.block.moe.top_k
    rows = b * n
    u = torch.randn(rows, d, device=CUDA).to(dtype)
    mem = torch.randn(rows, fb.mem_dim, device=CUDA).to(dtype) if fb.mem_dim else None
    idx = torch.rand(rows, fb.block.moe.experts_n, device=CUDA).topk(kk, 1).indices.int()
    wgt = torch.rand(rows, kk, device=CUDA)
    lm, delta = torch.randn(b, 3, d, device=CUDA).to(dtype), torch.randn(3, d, device=CUDA).to(dtype)
    y0 = torch.randn(rows, d, device=CUDA).to(dtype)
    outs = []
    old = fast.PADDED_BELOW, fast.GROUPED_BELOW
    fast.PADDED_BELOW, fast.GROUPED_BELOW = padded_below, grouped_below
    try:
        for fn in (fb.routed, fb.routed_reference):
            y, z = y0.clone(), torch.empty(rows, d, dtype=dtype, device=CUDA)
            fn(u, mem, idx, wgt, n, y, z, lm, delta)
            outs.append((y, z))
    finally:
        fast.PADDED_BELOW, fast.GROUPED_BELOW = old
    for got, expected in zip(*outs):
        torch.testing.assert_close(got, expected, **tol(dtype))


@pytest.mark.parametrize('n, tile', [(150, 128), (40, 32)], ids=['the large tile', 'the small tile'])
@pytest.mark.parametrize('block', [0, 1])
def test_the_grouped_gemm_takes_experts_of_any_size_and_the_tiles_of_one_launch(monkeypatch, block, n, tile):
    """Experts that get no row, a few rows, and more than a tile (the last tile partial); the grouped GEMM must be what ran, with the tile of the mean rows per expert,
    and what it gives is the torch path's."""
    from torch.profiler import ProfilerActivity, profile
    from model import fast
    cfg = load_config(PATH)
    model = build_model(cfg).to(CUDA)
    model.enable_kernels()
    fb = model._fast.blocks[block]
    torch.manual_seed(7 + block)
    b, d, kk, experts = 2, cfg.dim, fb.block.moe.top_k, fb.block.moe.experts_n
    rows = b * n
    assert kk == 2 and experts >= 6
    idx = torch.zeros(rows, kk, dtype=torch.int32, device=CUDA)
    idx[:, 0], idx[:, 1] = 0, 1                                                              # experts 0 and 1 get every row: several tiles, the last one partial
    idx[:5, 1] = 2                                                                            # expert 2: 5 rows
    idx[5:12, 0], idx[5:12, 1] = 3, 2                                                         # expert 3: 7 rows, expert 2 gets 7 more; the others get none
    u = torch.randn(rows, d, device=CUDA)
    mem = torch.randn(rows, fb.mem_dim, device=CUDA) if fb.mem_dim else None
    wgt = torch.rand(rows, kk, device=CUDA)
    lm, delta = torch.randn(b, 3, d, device=CUDA), torch.randn(3, d, device=CUDA)
    y0 = torch.randn(rows, d, device=CUDA)
    results = {}
    for grouped in (True, False):
        monkeypatch.setattr(fast, 'GROUPED_BELOW', 10 ** 9 if grouped else 0)
        y, z = y0.clone(), torch.empty(rows, d, device=CUDA)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fb.routed(u, mem, idx, wgt, n, y, z, lm, delta)
            torch.cuda.synchronize()
        results[grouped] = (y, z, [e.key for e in prof.key_averages() if 'ggemm_k' in e.key])
    y_ref, z_ref = y0.clone(), torch.empty(rows, d, device=CUDA)
    fb.routed_reference(u, mem, idx, wgt, n, y_ref, z_ref, lm, delta)
    assert results[True][2] and not results[False][2]
    assert all(f', {tile}, ' in key for key in results[True][2])
    for got, expected in zip(results[True][:2], (y_ref, z_ref)):
        torch.testing.assert_close(got, expected, **tol(torch.float32))


@pytest.mark.parametrize('items', [1, 3], ids=['one item', 'three items'])
@pytest.mark.parametrize('block', [0, 1])
def test_the_experts_in_pieces_of_the_tokens_give_what_one_piece_gives(monkeypatch, block, items):
    """A piece is some tokens of the only item, or whole items of a batch (the modulation is per item); a tiny budget makes pieces of one token / one item."""
    from model import fast
    cfg = load_config(PATH)
    model = build_model(cfg).to(CUDA)
    model.enable_kernels()
    fb = model._fast.blocks[block]
    torch.manual_seed(11 + block)
    n, d, kk = 24, cfg.dim, fb.block.moe.top_k
    rows = items * n
    u = torch.randn(rows, d, device=CUDA)
    mem = torch.randn(rows, fb.mem_dim, device=CUDA) if fb.mem_dim else None
    idx = torch.rand(rows, fb.block.moe.experts_n, device=CUDA).topk(kk, 1).indices.int()
    wgt = torch.rand(rows, kk, device=CUDA)
    lm, delta, y0 = torch.randn(items, 3, d, device=CUDA), torch.randn(3, d, device=CUDA), torch.randn(rows, d, device=CUDA)
    outs = []
    for budget in (0.0, 1e-4, 0.05):                                                                   # one piece, a token (or an item) at a time, a few tokens
        monkeypatch.setattr(fast, 'ROUTED_CHUNK_MB', budget)
        y, z = y0.clone(), torch.empty(rows, d, device=CUDA)
        fb.routed(u, mem, idx, wgt, n, y, z, lm, delta)
        outs.append((y, z))
    for got in outs[1:]:
        for a, b in zip(got, outs[0]):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)


def test_a_call_with_other_sizes_than_the_model_has_takes_the_generic_kernel(monkeypatch, tmp_path):
    from model.kernels import Kernels
    monkeypatch.setenv('V0ID_KERNEL_DIR', str(tmp_path))
    k = Kernels(CUDA, load_config(PATH))
    torch.manual_seed(0)
    b, n, d = 2, 8, 64                                                                    # the model has D = 128
    x, m = torch.randn(b * n, d, device=CUDA), torch.randn(b, 3, d, device=CUDA)
    torch.testing.assert_close(k.modulate(x, m, None, n, 1e-6).view(b, n, d), torch_modulate(x.view(b, n, d), m[:, None, 0], m[:, None, 1]), atol=2e-5, rtol=1e-4)
    assert k.lib.misses == {'modulate_f32': 1} and next(tmp_path.glob('cuda_img_*.cu'))


@pytest.mark.parametrize('dtype', DTYPES)
def test_modulate_is_rmsnorm_with_scale_and_shift(K, dtype):
    torch.manual_seed(0)
    b, n, d = 3, 20, 192
    x, m, delta = (torch.randn(b * n, d, device=CUDA).to(dtype), torch.randn(b, 3, d, device=CUDA).to(dtype), torch.randn(3, d, device=CUDA).to(dtype))
    out = K.modulate(x, m, delta, n, 1e-6)
    mm = (m + delta).view(b, 1, 3, d)
    expected = torch_modulate(x.view(b, n, d), mm[:, :, 0], mm[:, :, 1])
    torch.testing.assert_close(out.view(b, n, d), expected, **tol(dtype))
    torch.testing.assert_close(K.modulate(x, m, None, n, 1e-6).view(b, n, d), torch_modulate(x.view(b, n, d), m[:, None, 0], m[:, None, 1]), **tol(dtype))


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('dil', [1, 2, 4])
def test_dw_gate_adds_the_gated_depthwise_convolution(K, dtype, dil):
    torch.manual_seed(1)
    b, h, w, d = 2, 7, 9, 48
    y, u = torch.randn(b, h, w, d, device=CUDA).to(dtype), torch.randn(b, h, w, d, device=CUDA).to(dtype)
    weight, m, delta = torch.randn(d, 9, device=CUDA).to(dtype), torch.randn(b, 3, d, device=CUDA).to(dtype), torch.randn(3, d, device=CUDA).to(dtype)
    conv = F.conv2d(u.permute(0, 3, 1, 2), weight.view(d, 1, 3, 3), padding=dil, dilation=dil, groups=d).permute(0, 2, 3, 1)
    gate = (m[:, 2] + delta[2])[:, None, None, :]
    expected = y + gate * conv
    K.dw_gate(y, u, weight.t().contiguous(), m, delta, dil)                                    # the kernel takes the taps as rows: [9, D]
    torch.testing.assert_close(y, expected, **tol(dtype))


@pytest.mark.parametrize('experts,k,min_new', [(16, 4, 1), (6, 2, 1), (40, 8, 3), (130, 5, 2)])
def test_route_follows_the_rule_of_new_experts(K, experts, k, min_new):
    from model.moe import IterMoE, normalize_logits
    cfg = load_config(PATH)
    cfg.blocks[0].ffn.experts, cfg.blocks[0].ffn.top_k, cfg.blocks[0].ffn.min_new = experts, k, min_new
    moe = IterMoE(cfg.dim, cfg.blocks[0].ffn, 3, None, 0.02).to(CUDA).eval()
    torch.manual_seed(2)
    moe.selection_bias.normal_(0, 0.2)
    rows = 300
    logits = torch.randn(1, rows, experts, device=CUDA) * 2
    rho = normalize_logits(logits)
    # first iteration: plain top-k; the second: the rule with the previous set
    idx1, w1 = K.route(logits.view(rows, experts), moe.selection_bias[0].contiguous(), None, k, min_new)
    ref_idx1, ref_w1 = moe.choose(rho, 1, None)
    assert torch.equal(idx1.long().sort(-1).values, ref_idx1[0].sort(-1).values)
    idx2, w2 = K.route(logits.view(rows, experts), moe.selection_bias[1].contiguous(), idx1, k, min_new)
    ref_idx2, ref_w2 = moe.choose(rho, 2, ref_idx1)
    assert torch.equal(idx2.long().sort(-1).values, ref_idx2[0].sort(-1).values)
    # the weights belong to the experts, whatever the order of the slots
    got = torch.zeros(rows, experts, device=CUDA).scatter(1, idx2.long(), w2)
    want = torch.zeros(rows, experts, device=CUDA).scatter(1, ref_idx2[0], ref_w2[0])
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    shared = (idx2.long()[:, :, None] == idx1.long()[:, None, :]).any(-1).sum(-1)
    assert (shared <= k - min_new).all()                                                       # at least min_new experts of the new set are new


def test_bucket_sorts_the_pairs_by_expert(K):
    torch.manual_seed(3)
    rows, k, e = 400, 4, 16
    idx = torch.stack([torch.randperm(e)[:k] for _ in range(rows)]).int().to(CUDA)
    counts, offsets, order, pos_of, expert_of = K.bucket(idx, e)
    assert counts.tolist() == torch.bincount(idx.flatten().long(), minlength=e).tolist()
    assert offsets.tolist() == [0] + torch.cumsum(counts, 0).tolist()
    flat = idx.flatten().long()
    assert (flat[order.long()] == expert_of.long()).all() and (expert_of[1:] >= expert_of[:-1]).all()      # sorted by expert
    for start, stop in zip(offsets[:-1].tolist(), offsets[1:].tolist()):
        assert (order[start + 1:stop] > order[start:stop - 1]).all()                                        # stable: inside an expert the pairs keep their order
    assert all(torch.equal(K.bucket(idx, e)[2], order) for _ in range(3))                                   # and the same on every run
    assert (order[pos_of.long()] == torch.arange(rows * k, device=CUDA)).all()                           # pos_of is the inverse of order


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('padded', [False, True])
def test_gather_and_combine_around_the_experts(K, dtype, padded):
    torch.manual_seed(4)
    rows, k, e, d, dr = 90, 3, 8, 64, 16
    u, mem = torch.randn(rows, d, device=CUDA).to(dtype), torch.randn(rows, dr, device=CUDA).to(dtype)
    a, c = torch.randn(e, d, device=CUDA).to(dtype) * 0.1, torch.randn(e, d, device=CUDA).to(dtype) * 0.1
    idx = torch.stack([torch.randperm(e)[:k] for _ in range(rows)]).int().to(CUDA)
    wgt = torch.rand(rows, k, device=CUDA)
    counts, offsets, order, pos_of, expert_of = K.bucket(idx, e)
    cap = (int(counts.max()) + 7) // 8 * 8 if padded else 0
    x = K.gather(u, mem, a, c, order, expert_of, offsets, k, cap, e)
    tok, ex = order.long() // k, expert_of.long()
    row = ex * cap + (torch.arange(rows * k, device=CUDA) - offsets.long()[ex]) if padded else torch.arange(rows * k, device=CUDA)
    assert x.shape[0] == (e * cap if padded else rows * k)
    torch.testing.assert_close(x[row, :d], u[tok] * (1 + a[ex]) + c[ex], **tol(dtype))
    torch.testing.assert_close(x[row, d:], mem[tok], **tol(dtype))
    if padded:
        used = torch.zeros(x.shape[0], dtype=torch.bool, device=CUDA)
        used[row] = True
        assert (x[~used] == 0).all()                                                           # the padding is zeros
    assert (K.gather(u, None, a, c, order, expert_of, offsets, k, cap, e)[row][:, d:] == 0).all()
    y_experts = torch.randn(x.shape[0], d, device=CUDA).to(dtype)
    y, m, delta = torch.randn(rows, d, device=CUDA).to(dtype), torch.randn(1, 3, d, device=CUDA).to(dtype), torch.randn(3, d, device=CUDA).to(dtype)
    z = torch.empty_like(y)
    source = row[pos_of.long()] if padded else pos_of.long()
    expected_z = (wgt[:, :, None] * y_experts[source.view(rows, k)].float()).sum(1)
    expected_y = y.float() + (m[0, 2] + delta[2]).float() * expected_z.to(dtype).float()
    K.combine(y, y_experts, pos_of, expert_of, offsets, wgt, z, m, delta, k, rows, cap)
    torch.testing.assert_close(z.float(), expected_z, **tol(dtype))
    torch.testing.assert_close(y.float(), expected_y, **tol(dtype))


@pytest.mark.parametrize('dtype', DTYPES)
def test_expert_activations(K, dtype):
    torch.manual_seed(5)
    n, h = 70, 40
    z = torch.randn(n, 2 * h, device=CUDA).to(dtype)
    torch.testing.assert_close(K.swiglu_act(z, h), F.silu(z[:, :h].float()).to(dtype) * z[:, h:], **tol(dtype))
    z = torch.randn(n, 6 * h, device=CUDA).to(dtype)
    f, g, mem = z[:, :h].float(), z[:, h:5 * h].float().view(n, 4, h), z[:, 5 * h:].float()
    expected = (F.silu(g) * (f[:, None] - g + mem[:, None])).sum(1)
    torch.testing.assert_close(K.swimglu_act(z, h, True).float(), expected, **tol(dtype))
    expected = (F.silu(g) * (f[:, None] - g)).sum(1)
    torch.testing.assert_close(K.swimglu_act(z, h, False).float(), expected, **tol(dtype))


@pytest.mark.parametrize('dtype', DTYPES)
def test_ssm_step_is_the_recurrence(K, dtype):
    from model.ssm import IterSSM, normalize_read
    from model.config import SsmConfig
    torch.manual_seed(6)
    ssm = IterSSM(48, SsmConfig(rank=16, state=4), 0.02).to(CUDA)
    for p in (ssm.b_proj.weight, ssm.c_proj.weight):
        p.data.normal_(0, 0.4)
    rows = 50
    z, u = torch.randn(1, rows, 48, device=CUDA), torch.randn(1, rows, 48, device=CUDA)
    temb = torch.randn(1, 48, device=CUDA)
    state_ref, read1 = ssm.step(z, u, temb, None)
    state_ref2, read2 = ssm.step(z * 0.5, u, temb, state_ref)
    A = -torch.exp(ssm.a_log.float())
    state = torch.empty(rows, 16, 4, device=CUDA)
    cast = lambda t: t.reshape(rows, -1).to(dtype).contiguous()
    pre = cast(F.linear(torch.cat([u, temb[:, None].expand_as(u)], -1), ssm.delta.weight, ssm.delta.bias))
    args = (ssm.b_proj(u).reshape(rows, -1).contiguous(), ssm.c_proj(u).reshape(rows, -1).contiguous(), A.contiguous())      # B, C and A stay float
    out1 = K.ssm_step(state, pre, cast(ssm.down(z)), *args, True)
    torch.testing.assert_close(state, state_ref.reshape(rows, 16, 4), **tol(dtype))
    torch.testing.assert_close(normalize_read(ssm.up(out1.float()).view(1, rows, -1))[0], read1[0], atol=2e-2 if dtype == torch.float16 else 1e-5, rtol=2e-2 if dtype == torch.float16 else 1e-4)
    out2 = K.ssm_step(state, pre, cast(ssm.down(z * 0.5)), *args, False)
    torch.testing.assert_close(state, state_ref2.reshape(rows, 16, 4), **tol(dtype))
    torch.testing.assert_close(normalize_read(ssm.up(out2.float()).view(1, rows, -1))[0], read2[0], atol=2e-2 if dtype == torch.float16 else 1e-5, rtol=2e-2 if dtype == torch.float16 else 1e-4)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('topk,c', [(4, 60), (2, 13), (4, 3)])
def test_memory_read_is_the_reader_of_the_bank(K, dtype, topk, c):
    torch.manual_seed(7)
    b, n, dr = 2, 30, 24
    scores = torch.randn(b * n, c, device=CUDA) * 3
    bias = torch.randn(b, c, device=CUDA) * 0.1
    valid = torch.rand(b, c, device=CUDA) > 0.25
    valid[1, :] = False                                                                       # an item without any candidate reads nothing
    values = torch.randn(b, c, dr, device=CUDA).to(dtype)
    out = K.memory_read(scores, bias, valid.to(torch.uint8), values, min(topk, c), n)
    a = scores.view(b, n, c)
    alpha = torch.sigmoid(torch.sign(a) * a.abs().clamp_min(1e-6).sqrt())
    score = (alpha + bias[:, None]).masked_fill(~valid[:, None], float('-inf'))
    chosen = torch.topk(score, min(topk, c), dim=-1).indices
    picked_valid = valid.gather(1, chosen.reshape(b, -1)).reshape(chosen.shape)
    alpha_k = alpha.gather(-1, chosen) * picked_valid
    weights = alpha_k / alpha_k.sum(-1, keepdim=True).clamp_min(1e-9)
    gathered = values.float().gather(1, chosen.reshape(b, -1, 1).expand(-1, -1, dr)).reshape(b, n, -1, dr)
    expected = (gathered * weights[..., None]).sum(-2)
    torch.testing.assert_close(out.view(b, n, dr).float(), expected, **tol(dtype))
    assert (out.view(b, n, dr)[1] == 0).all()


# ---------------------------------------------------------------------------------------------------------- the whole model
def run(model, batch, device=CUDA, **kw):
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        out = model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'], **kw)
    return out.velocities[-1][1].float()


def toy_model(seed=0, cfg=None):
    cfg = cfg or load_config(PATH)
    torch.manual_seed(seed)
    model = build_model(cfg).to(CUDA).eval()
    with torch.no_grad():                                                                     # the weak start is nearly the identity: make every part act
        for name, p in model.named_parameters():
            if p.dim() > 1 and 'bank' not in name:                                            # the rows of the banks start at unit rms already
                p.mul_(2.0)
        for block in model.blocks:
            block.delta[:, 2].normal_(0, 0.5)
            block.ssm.b_proj.weight.normal_(0, 0.3)
            block.ssm.c_proj.weight.normal_(0, 0.3)
        model.proj_out.weight.normal_(0, 0.2)
    return model, cfg


@pytest.mark.parametrize('padded_below, grouped_below', [(0, 0), (10 ** 9, 0), (0, 10 ** 9)], ids=['expert by expert', 'padded batched GEMMs', 'grouped GEMM'])
def test_the_model_with_kernels_is_the_model_without(monkeypatch, padded_below, grouped_below):
    from model import fast
    monkeypatch.setattr(fast, 'PADDED_BELOW', padded_below)
    monkeypatch.setattr(fast, 'GROUPED_BELOW', grouped_below)
    calls = []
    original = fast.FastBlock.run
    monkeypatch.setattr(fast.FastBlock, 'run', lambda self, y, ctx: calls.append(self.block.index) or original(self, y, ctx))
    model, cfg = toy_model()
    batch = make_batch(cfg)
    reference = run(model, batch)
    assert calls == []                                                                         # without enable_kernels nothing of the fast path runs
    model.enable_kernels()
    fast_out = run(model, batch)
    assert calls == [0, 1] * cfg.loops.infer                                                   # every block of every outer iteration went through the kernels
    torch.testing.assert_close(fast_out, reference, atol=2e-4, rtol=1e-3)
    assert reference.abs().mean() > 0.05                                                       # the comparison is not between two near-zero outputs
    fast_more = run(model, batch, outer=3, inner=4)                                            # more iterations than trained: the clamped routers and embeddings
    model.disable_kernels()
    torch.testing.assert_close(fast_more, run(model, batch, outer=3, inner=4), atol=5e-4, rtol=2e-3)


def test_the_kernels_are_used_only_without_gradients():
    model, cfg = toy_model(1)
    model.enable_kernels()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    prefix = model.encode_prompt(batch['ids'], batch['stat'])
    model.train()
    out = model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'])
    out.velocities[-1][1].sum().backward()                                                     # training: the PyTorch blocks, gradients flow
    assert model.blocks[0].moe.router_weight.grad is not None


def test_a_half_model_runs_with_kernels():
    model, cfg = toy_model(2)
    batch = make_batch(cfg)
    reference = run(model, batch)
    plain = copy.deepcopy(model).half()
    batch16 = dict(batch, noisy=batch['noisy'].half(), source=batch['source'].half(), radio=batch['radio'].half())
    floor = (run(plain, batch16) - reference).abs().mean() / reference.abs().mean()           # half precision of PyTorch itself: the router may choose another expert for a token whose scores are close
    model.half().enable_kernels()
    out = run(model, batch16)
    assert torch.isfinite(out).all()
    assert (out - reference).abs().mean() / reference.abs().mean() < 1.5 * floor + 0.02       # the kernels are no further from float32 than the half model of PyTorch is


def test_an_nvfp4_qat_model_runs_with_kernels():
    pytest.importorskip('mlops.optim')
    from training.imgrun import qat_include
    from training.qat import convert_to_qat
    model, cfg = toy_model(3)
    convert_to_qat(model, CUDA, include=qat_include)
    batch = make_batch(cfg)
    reference = run(model, batch)
    model.enable_kernels()
    fast = run(model, batch)
    torch.testing.assert_close(fast, reference, atol=2e-3, rtol=5e-3)                         # the caches hold the dequantized weights of the QAT layers
    assert any(hasattr(b.moe.experts[0].gate_proj, 'dequantized') or hasattr(b.moe.experts[0], 'qat_weight') for b in model.blocks)


def test_a_config_without_memory_and_ssm_runs_with_kernels():
    data = __import__('yaml').safe_load(open(PATH))
    data['bank'] = None
    for block in data['blocks']:
        block['memory'] = False
        block['ssm'] = None
    cfg = load_config(data)
    torch.manual_seed(4)
    model = build_model(cfg).to(CUDA).eval()
    with torch.no_grad():
        for block in model.blocks:
            block.delta[:, 2].normal_(0, 0.5)
        model.proj_out.weight.normal_(0, 0.2)
    batch = make_batch(load_config(PATH))
    batch['slots'] = None
    batch = {k: v for k, v in batch.items() if v is not None}
    def go():
        with torch.no_grad():
            prefix = model.encode_prompt(batch['ids'].to(CUDA), batch['stat'].to(CUDA))
            return model(batch['noisy'].to(CUDA), batch['source'].to(CUDA), batch['radio'].to(CUDA), batch['sigma'].to(CUDA), prefix, GRID).velocities[-1][1]
    reference = go()
    model.enable_kernels()
    torch.testing.assert_close(go(), reference, atol=2e-4, rtol=1e-3)
