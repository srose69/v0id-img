"""The experts of a block as NVFP4 on the device, read by the GEMMs of NVFP4EffMA (model/fp4.py, primitives/cuda/img/fp4.cuh): the same model as the one that has the
decoded weights as dense tensors, in both ways the activations can enter (W4A16 exact, W4A8 on int8) and in both types."""
import copy

import pytest
import torch
import yaml

from model import build_model, fast, fp4
from model.config import load_config
from training import imgbundle
from .test_img_model import PATH, make_batch, run

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not fp4.available(), reason='needs CUDA, nvcc and nvfp4effma')
CUDA = torch.device('cuda')


def sized_for_nvfp4(**blocks):
    """The toy config with the sizes that NVFP4 takes (inputs of the GEMMs a multiple of 64): the hidden size of the experts and of the shared expert, the memory."""
    data = copy.deepcopy(yaml.safe_load(open(PATH)))
    data['bank']['read_dim'] = 64
    for block in data['blocks']:
        block['ffn']['hidden'], block['shared']['hidden'] = 64, 128
        block.update(blocks)
    return load_config(data)


def models(cfg, seed=0):
    """-> (a model whose experts are the NVFP4 weights decoded to dense float32, the same weights kept as NVFP4), both on the device."""
    torch.manual_seed(seed)
    source = build_model(cfg)
    with torch.no_grad():                                                   # the weak start is nearly the identity: make every part act
        for name, p in source.named_parameters():
            if p.dim() > 1 and 'bank' not in name:                          # the rows of the banks start at unit rms already
                p.mul_(2.0)
        for block in source.blocks:
            block.delta[:, 2].normal_(0, 0.5)
            block.ssm.b_proj.weight.normal_(0, 0.3)
            block.ssm.c_proj.weight.normal_(0, 0.3)
        source.proj_out.weight.normal_(0, 0.2)
    packed = imgbundle.pack_state(source.state_dict(), 'nvfp4')              # post-training quantization of the weights of the experts
    dense, resident, kept = build_model(cfg), build_model(cfg), {}
    dense.load_state_dict(imgbundle.dense_state(packed), strict=False)
    resident.load_state_dict(imgbundle.dense_state(packed, kept), strict=False)
    assert kept and all('experts' in name or 'shared' in name for name in kept)
    imgbundle.keep_resident(resident, kept)
    return dense.to(CUDA).eval(), resident.to(CUDA).eval()


@pytest.fixture
def restore():
    old = fast.FP4, fast.FP4_ACT
    yield
    fast.FP4, fast.FP4_ACT = old


@pytest.mark.parametrize('act', ['exact', 'int8'], ids=['W4A16', 'W4A8'])
def test_experts_kept_as_nvfp4_give_the_dense_model(restore, act):
    """W4A16 is the same model up to the order of the sums. W4A8 adds the noise of int8 activations; the router, which takes the top k of scores, may then choose another
    expert for a token whose scores are close, and that token's result differs by more than the noise: so the mean of the difference is what is bounded here, and the
    accuracy of the GEMMs themselves is in the next test, where the choice of the experts is fixed."""
    cfg = sized_for_nvfp4()
    dense, resident = models(cfg)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        dense.enable_kernels()
        reference = run(dense, batch).velocities[-1][1]
        fast.FP4_ACT = act
        resident.enable_kernels()
        got = run(resident, batch).velocities[-1][1]
    assert all(fb.fp4 is not None for fb in resident._fast.blocks.values())
    assert all(fb.up_stack is None for fb in resident._fast.blocks.values())                     # no dense copy of an expert exists
    assert torch.isfinite(got).all() and reference.abs().mean() > 0.05
    if act == 'exact':
        assert (got - reference).abs().max() / reference.abs().max() < 2e-4
    else:
        assert (got - reference).abs().mean() / reference.abs().mean() < 0.25, (got - reference).abs().mean() / reference.abs().mean()   # the toy is a chaotic network; a wrong GEMM would be near 1


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
@pytest.mark.parametrize('act, tolerance', [('exact', 1e-4), ('int8', 0.02)], ids=['W4A16', 'W4A8'])
@pytest.mark.parametrize('block', [0, 1])                                                             # SwiGLU and SwiMGLU, both with the memory
def test_the_experts_of_a_block_on_nvfp4_equal_the_dense_ones_for_the_same_choice_of_experts(restore, dtype, act, tolerance, block):
    cfg = sized_for_nvfp4()
    dense, resident = models(cfg, seed=2)
    if dtype == torch.float16:
        dense.half(), resident.half()
        tolerance = 1e-2 if act == 'exact' else 0.03
    dense.enable_kernels()
    resident.enable_kernels()
    a, b = dense._fast.blocks[block], resident._fast.blocks[block]
    assert a.fp4 is None and b.fp4 is not None
    fast.FP4_ACT = act
    torch.manual_seed(block)
    batch, n, d, kk = 2, 30, cfg.dim, a.block.moe.top_k
    rows = batch * n
    u, mem = torch.randn(rows, d, device=CUDA).to(dtype), torch.randn(rows, a.mem_dim, device=CUDA).to(dtype)
    idx = torch.rand(rows, a.block.moe.experts_n, device=CUDA).topk(kk, 1).indices.int()
    wgt = torch.rand(rows, kk, device=CUDA)
    lm, delta, y0 = (torch.randn(batch, 3, d, device=CUDA).to(dtype), torch.randn(3, d, device=CUDA).to(dtype), torch.randn(rows, d, device=CUDA).to(dtype))
    outs = []
    for fb in (a, b):
        y, z = y0.clone(), torch.empty(rows, d, dtype=dtype, device=CUDA)
        fb.routed(u, mem, idx, wgt, n, y, z, lm, delta)
        outs.append((y, z))
    for got, expected in zip(outs[1], outs[0]):
        got, expected = got.float(), expected.float()
        assert (got - expected).abs().max() / expected.abs().max() < tolerance, (got - expected).abs().max() / expected.abs().max()


@pytest.mark.parametrize('act', ['exact', 'int8'], ids=['W4A16', 'W4A8'])
def test_the_nvfp4_experts_in_pieces_of_the_tokens_give_what_one_piece_gives(restore, monkeypatch, act):
    cfg = sized_for_nvfp4()
    _, resident = models(cfg, seed=4)
    resident.enable_kernels()
    fb = resident._fast.blocks[1]                                                                      # SwiMGLU with the memory
    monkeypatch.setattr(fast, 'FP4_ACT', act)
    torch.manual_seed(5)
    items, n, d, kk = 2, 24, cfg.dim, fb.block.moe.top_k
    rows = items * n
    u, mem = torch.randn(rows, d, device=CUDA), torch.randn(rows, fb.mem_dim, device=CUDA)
    idx = torch.rand(rows, fb.block.moe.experts_n, device=CUDA).topk(kk, 1).indices.int()
    wgt = torch.rand(rows, kk, device=CUDA)
    lm, delta, y0 = torch.randn(items, 3, d, device=CUDA), torch.randn(3, d, device=CUDA), torch.randn(rows, d, device=CUDA)
    outs = []
    for budget in (0.0, 1e-4):
        monkeypatch.setattr(fast, 'ROUTED_CHUNK_MB', budget)
        y, z = y0.clone(), torch.empty(rows, d, device=CUDA)
        fb.routed(u, mem, idx, wgt, n, y, z, lm, delta)
        outs.append((y, z))
    for a, b in zip(*outs):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)


def test_the_nvfp4_weights_are_a_fraction_of_the_dense_ones(restore):
    cfg = sized_for_nvfp4()
    _, resident = models(cfg)
    resident.enable_kernels()
    fb = resident._fast.blocks[0]
    stacks = fb.fp4[3]
    swimglu = resident.blocks[1].moe.experts[0]
    assert swimglu.mask_logits.numel() == 0 and swimglu.mask_bits.dtype == torch.uint8                # the masks stay one bit per weight, no float logits are made
    nvfp4_bytes = sum(s.nbytes for s in stacks)
    dense_bytes = sum(s.rows * s.cols * 4 for s in stacks)                                         # what the same matrices are in float32
    assert nvfp4_bytes < dense_bytes / 6


def test_a_block_that_cannot_run_as_one_call_decodes_its_nvfp4_weights(restore):
    cfg = sized_for_nvfp4()
    dense, resident = models(cfg)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    fast.FP4 = 'off'                                                                              # the dense path from NVFP4 parts that were kept: decoded on the fly
    with torch.no_grad():
        dense.enable_kernels()
        resident.enable_kernels()
        assert all(fb.fp4 is None for fb in resident._fast.blocks.values())
        torch.testing.assert_close(run(resident, batch).velocities[-1][1], run(dense, batch).velocities[-1][1], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize('act', ['exact', 'int8'])
def test_the_half_model_runs_on_the_nvfp4_gemms(restore, act):
    cfg = sized_for_nvfp4()
    dense, resident = models(cfg, seed=1)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    fast.FP4_ACT = act
    batch16 = dict(batch, noisy=batch['noisy'].half(), source=batch['source'].half(), radio=batch['radio'].half())
    with torch.no_grad():                                                                         # the same weights, half, dense against NVFP4
        dense.half().enable_kernels()
        reference = run(dense, batch16).velocities[-1][1].float()
        resident.half().enable_kernels()
        got = run(resident, batch16).velocities[-1][1].float()
    assert all(fb.fp4 is not None for fb in resident._fast.blocks.values()) and resident._kernels.lib.misses == {}
    assert torch.isfinite(got).all()
    if act == 'exact':                                                                            # (W4A8 on half: the choice of experts is too sensitive in this toy; see the block test)
        assert (got - reference).abs().mean() / reference.abs().mean() < 0.02


def test_a_block_with_one_weight_that_has_no_nvfp4_form_runs_on_dense_weights(restore):
    """With the toy sizes (hidden 48, memory 16) the up projections of the experts are NVFP4 in the bundle (128 inputs) and the down and memory ones are not (48, 16 inputs):
    the block then decodes what is NVFP4 and runs dense, as the model with everything decoded does."""
    cfg = load_config(PATH)
    torch.manual_seed(0)
    source = build_model(cfg)
    packed = imgbundle.pack_state(source.state_dict(), 'nvfp4')
    assert any('experts' in n and n.endswith('gate_proj.q4') for n in packed) and not any('experts' in n and n.endswith('down_proj.q4') for n in packed)
    dense, resident, kept = build_model(cfg), build_model(cfg), {}
    dense.load_state_dict(imgbundle.dense_state(packed), strict=False)
    resident.load_state_dict(imgbundle.dense_state(packed, kept), strict=False)
    imgbundle.keep_resident(resident, kept)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        dense.to(CUDA).eval().enable_kernels()
        resident.to(CUDA).eval().enable_kernels()
        assert all(fb.fp4 is None for fb in resident._fast.blocks.values())
        torch.testing.assert_close(run(resident, batch).velocities[-1][1], run(dense, batch).velocities[-1][1], atol=1e-5, rtol=1e-4)


def write_bundle(cfg, packed, path):
    """A bundle of the packed tensors with a placeholder tokenizer: what ``load`` needs (training/imgbundle.py)."""
    import io
    import json
    import zipfile
    from tokenizers import Tokenizer, models
    from model import config_to_dict
    weights = io.BytesIO()
    torch.save({'format': imgbundle.FORMAT, 'state': packed}, weights)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as bundle:
        bundle.writestr('meta.json', json.dumps({'format': imgbundle.FORMAT, 'name': cfg.name, 'dtype': 'nvfp4', 'radio_dim': None}))
        bundle.writestr('config.json', json.dumps(config_to_dict(cfg)))
        bundle.writestr('model.pt', weights.getvalue())
        bundle.writestr('tokenizer.json', Tokenizer(models.WordLevel({'a': 0}, unk_token='a')).to_str())
    return path


def test_a_bundle_loaded_resident_never_makes_the_dense_weights_of_the_experts(restore, tmp_path):
    cfg = sized_for_nvfp4()
    torch.manual_seed(3)
    source = build_model(cfg, radio_dim=24)
    path = write_bundle(cfg, imgbundle.pack_state(source.state_dict(), 'nvfp4'), tmp_path / 'm.srs')
    resident, *_ = imgbundle.load(path, resident=True)
    assert not [n for n, p in resident.named_parameters() if p.is_meta]                           # nothing is left on the meta device
    for block in resident.blocks:
        for expert in list(block.moe.experts) + [block.shared]:
            assert all(p.numel() == 0 for p in expert.parameters())                                # no dense weight of an expert exists, nor logits of a mask
        assert all(hasattr(p, 'fp4_parts') for p in (block.moe.experts[0].gate_proj if block.block.ffn.kind == 'swiglu' else block.moe.experts[0],))
    dense, *_ = imgbundle.load(path)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        dense.to(CUDA).enable_kernels()
        resident.to(CUDA).enable_kernels()
        assert all(fb.fp4 is not None for fb in resident._fast.blocks.values())
        got, expected = run(resident, batch).velocities[-1][1], run(dense, batch).velocities[-1][1]
    assert (got - expected).abs().max() / expected.abs().max() < 2e-4
