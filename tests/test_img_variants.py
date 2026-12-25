"""The parts of the text model v0id that v0id-img takes over, and how they run: the residual connections (plain, gate, mhc), the per-layer embeddings (PLE) of
the text layers and of the blocks, and K/V shared between attention blocks (``kv_from``). Each is checked in the config, in the model, and on the three paths:
PyTorch, the training kernels (model/fused.py) and the inference kernels (model/fast.py)."""
import copy

import pytest
import torch
import yaml

from model import build_model
from model.config import load_config as load_img_config
from .test_img_model import GRID, PATH, make_batch

BASE = yaml.safe_load(open(PATH))
CUDA = torch.device('cuda')
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA and nvcc')


def variant(**changes):
    """The toy config with top-level keys replaced; a value may be a function of the old one."""
    data = copy.deepcopy(BASE)
    for key, value in changes.items():
        data[key] = value(data[key]) if callable(value) else value
    return load_img_config(data)


def kv_from(blocks):
    blocks[1]['attn'] = {'heads': 4, 'kv_heads': 2, 'head_dim': 32, 'kv_from': 0}
    return blocks


def static_second(blocks):
    blocks[1]['residual'] = 'static'
    return blocks


def fewer_loops(blocks):
    blocks[0]['loops'] = 2                                          # the other block has 3: the model has three sets of loop connections
    return blocks


def visual_memory(blocks):
    blocks[0]['vmemory'] = True
    blocks[1]['vmemory'] = True
    blocks[1]['memory'] = False                                    # one block reads both banks, the other only the visual one
    return blocks


VBANK = {'fields': {'scene': 1, 'edit': 3, 'not': 1, 'note': 1}, 'heads': 2, 'table': 61, 'row_dim': 16, 'read_dim': 8, 'top_k': 4, 'coarse_bits': 3,
         'fine_bits': 6, 'frame_bits': 2}


VARIANTS = {
    'vbank': dict(vbank=VBANK, blocks=visual_memory),
    'gate': dict(residual={'type': 'gate'}),
    'mhc': dict(residual={'type': 'mhc', 'streams': 3, 'sinkhorn_iters': 5}),
    'static': dict(residual={'type': 'static', 'streams': 3, 'sinkhorn_iters': 5}),
    'fewer': dict(residual={'type': 'static', 'streams': 3, 'sinkhorn_iters': 5}, blocks=fewer_loops),
    'mixed': dict(residual={'type': 'mhc', 'streams': 2, 'sinkhorn_iters': 4}, blocks=static_second),
    'ple': dict(ple={'dim': 16}),
    'kv_from': dict(blocks=kv_from),
    'all': dict(residual={'type': 'mhc', 'streams': 2, 'sinkhorn_iters': 4}, ple={'dim': 16}, blocks=kv_from),
}


# ---------------------------------------------------------------------------------------------------------- the config
def test_the_defaults_are_the_scheme_without_them():
    cfg = load_img_config(BASE)
    assert cfg.residual.type == 'plain' and cfg.ple is None and cfg.ple_blocks == [] and not cfg.ple_text and cfg.kv_sources() == []
    keys = build_model(cfg).state_dict().keys()
    assert not [k for k in keys if '.residuals.' in k or 'ple' in k.split('.')[0] or 'ple_read' in k or 'readout' in k]      # a plain checkpoint has no new keys


def test_the_config_reads_the_new_keys():
    cfg = variant(**VARIANTS['all'])
    assert (cfg.residual.type, cfg.residual.streams, cfg.ple.dim) == ('mhc', 2, 16)
    assert cfg.ple_blocks == [0, 1] and cfg.ple_text and cfg.kv_sources() == [0] and cfg.blocks[1].kv_owner == 0
    off = variant(ple={'dim': 16}, text_layers=lambda t: dict(t, ple=False), blocks=lambda b: [dict(b[0], ple=False), b[1]])
    assert off.ple_blocks == [1] and not off.ple_text


@pytest.mark.parametrize('changes,message', [
    (dict(residual={'type': 'lstm'}), 'residual.type'),
    (dict(residual={'type': 'mhc', 'streams': 1}), 'residual.streams'),
    (dict(residual={'type': 'mhc', 'sinkhorn_iters': 0}), 'sinkhorn_iters'),
    (dict(residual={'kind': 'mhc'}), 'unknown keys'),
    (dict(ple={'dim': 0}), 'ple.dim'),
    (dict(ple={'width': 8}), 'unknown keys'),
    (dict(blocks=lambda b: [dict(b[0], attn=dict(b[0]['attn'], kv_from=0)), b[1]]), 'earlier block'),
    (dict(blocks=lambda b: [b[0], dict(b[1], attn={'heads': 4, 'kv_heads': 2, 'head_dim': 32, 'kv_from': 1})]), 'earlier block'),
    (dict(blocks=lambda b: [dict(b[0], attn=None), dict(b[1], attn={'heads': 4, 'kv_heads': 2, 'head_dim': 32, 'kv_from': 0})]), 'no attention of its own'),
    (dict(blocks=lambda b: [b[0], dict(b[1], attn={'heads': 4, 'kv_heads': 1, 'head_dim': 32, 'kv_from': 0})]), 'must match the source'),
    (dict(blocks=lambda b: [dict(b[0], ple='yes'), b[1]]), 'ple must be'),
    (dict(blocks=lambda b: [dict(b[0], residual='lstm'), b[1]]), r'blocks\[0\].residual must be one of'),
    (dict(blocks=lambda b: [dict(b[0], residual='mhc'), b[1]]), 'layout of the state'),
    (dict(residual={'type': 'static'}, blocks=lambda b: [dict(b[0], residual='gate'), b[1]]), 'layout of the state'),
])
def test_invalid_values_name_the_key(changes, message):
    with pytest.raises(ValueError, match=message):
        variant(**changes)


# ---------------------------------------------------------------------------------------------------------- the model
def build(name, seed=0):
    cfg = variant(**VARIANTS[name])
    torch.manual_seed(seed)
    model = build_model(cfg)
    with torch.no_grad():                                                   # the weak start is nearly the identity: make every new part act
        for name, p in model.named_parameters():
            if p.dim() > 1 and 'bank' not in name:                          # the rows of the banks start at unit rms already
                p.mul_(2.0)
        for block in model.blocks:
            block.delta[:, 2].normal_(0, 0.5)
            block.ssm.b_proj.weight.normal_(0, 0.3)
            block.ssm.c_proj.weight.normal_(0, 0.3)
        model.proj_out.weight.normal_(0, 0.2)
        for module in model.modules():
            if getattr(module, 'output_norm', None) is not None:
                module.output_norm.weight.fill_(1.0)
    return model, cfg


def forward(model, batch, **kw):
    prefix = model.encode_prompt(batch['ids'], batch['stat'])
    return model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'], vgrams=batch.get('vgrams'), **kw)


def is_new(name):
    return '.residuals.' in name or '_residual.' in name or 'ple' in name.split('.')[0] or 'ple_read' in name or 'readout' in name or name.startswith('vbank.') \
        or '.vreader.' in name


@pytest.mark.parametrize('name', [n for n in VARIANTS if n != 'fewer'])                  # 'fewer' has a connection that a pass of the trained loops does not run: see below
def test_the_model_runs_and_every_new_parameter_learns(name):
    model, cfg = build(name)
    batch = make_batch(cfg)
    out = forward(model.train(), batch)
    assert out.velocities[-1][1].shape == (2, 20, cfg.vae.token_channels) and torch.isfinite(out.velocities[-1][1]).all()
    sum(v.pow(2).mean() for _, v in out.velocities).backward()
    new =[n for n, _ in model.named_parameters() if is_new(n)]
    assert new or name == 'kv_from'
    dead = [n for n, p in model.named_parameters() if is_new(n) and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not dead, dead
    assert len(forward(model.eval(), batch).velocities) == 1


def test_mhc_runs_on_streams_and_reads_them_out():
    model, cfg = build('mhc')
    keys = model.state_dict()
    assert any(k.startswith('readout.head') for k in keys) and any(k.startswith('text_readout.head') for k in keys)
    assert model.blocks[0].residuals[1].streams == 3 and model.text_layers[0].attn_residual.streams == 3


@pytest.mark.parametrize('kernels', [False, pytest.param(True, marks=needs_cuda)])
def test_an_effort_may_ask_a_block_for_more_iterations_than_it_was_trained_with_also_in_training(kernels):
    from model.block import LOOP0
    model, cfg = build('fewer')
    assert all(m is not None for block in model.blocks for m in block.residuals[LOOP0:LOOP0 + model.max_loops])       # a connection for every iteration the loop can run
    batch = make_batch(cfg)
    if kernels:
        model.to(CUDA).enable_kernels(inference=False)
        batch = {k: v.to(CUDA) for k, v in batch.items()}
    out = forward(model.train(), batch, outer=1, inner=5)                                       # the first block was trained with 2
    sum(v.pow(2).mean() for _, v in out.velocities).backward()
    assert torch.isfinite(out.velocities[-1][1]).all()
    assert all(p.grad is not None for n, p in model.named_parameters() if '.residuals.' in n)


def test_a_block_chooses_its_own_residual_among_the_types_of_the_layout_of_the_state():
    from model.hyper_connections import ManifoldHyperConnection, StaticHyperConnection
    model, cfg = build('mixed')
    assert [b.residual_type for b in model.blocks] == ['mhc', 'static'] and not any(b.plain for b in model.blocks)
    assert all(isinstance(m, ManifoldHyperConnection) for m in model.blocks[0].residuals if m is not None)
    assert all(isinstance(m, StaticHyperConnection) for m in model.blocks[1].residuals if m is not None)
    assert model.text_layers[0].attn_residual.streams == 2 and isinstance(model.text_layers[0].attn_residual, ManifoldHyperConnection)       # the text layers use the config's own
    assert all(isinstance(m, StaticHyperConnection) for m in build('static')[0].text_layers[0].modules() if hasattr(m, 'res_bias')) \
        and not any(n.endswith('res_bias') for n, _ in model.blocks[0].named_parameters()) and any(n.endswith('res_bias') for n, _ in model.blocks[1].named_parameters())
    static = StaticHyperConnection(8, 3, 6)
    pre, post, mix = static.mappings(torch.zeros(5, 3, 8))
    assert torch.allclose(mix.sum(0), torch.ones(3), atol=1e-3) and torch.allclose(mix.sum(1), torch.ones(3), atol=1e-3) and post.shape == pre.shape == (3,)


def test_only_blocks_with_a_gate_residual_do_not_run_as_one_call():
    from dynamik.cuda_img import body_sizes
    plain = variant()
    assert [body_sizes(plain, b) is not None for b in plain.blocks] == [True, True]
    assert body_sizes(plain, plain.blocks[0])[-2:] == (0, 0)                             # no streams, no mhc
    mixed = variant(**VARIANTS['mixed'])                                                 # block 0 mhc (2 streams), block 1 static
    assert [body_sizes(mixed, b)[-2:] for b in mixed.blocks] == [(2, 1), (2, 0)]
    assert body_sizes(variant(residual={'type': 'gate'}), plain.blocks[0]) is None


def test_a_block_that_reads_the_visual_bank_runs_as_one_call_when_its_rows_are_of_a_width_the_kernel_takes():
    from dynamik.cuda_img import body_sizes
    visual = variant(**VARIANTS['vbank'])                                                # block 0 reads both banks (16 + 8 columns), block 1 only the visual one
    sizes = [body_sizes(visual, b) for b in visual.blocks]
    assert [(s[7], s[8], s[9], s[10]) for s in sizes] == [(16 + 8, 16, 16, 8), (8, 0, 16, 8)]            # the memory, the text part, the row of the bank, the visual part
    odd = variant(vbank=dict(VBANK, row_dim=24), blocks=visual_memory)
    assert [body_sizes(odd, b) for b in odd.blocks] == [None, None]                      # 24 / 4 lanes do not divide a warp
    many = variant(vbank=dict(VBANK, top_k=20, fields={'scene': 2, 'edit': 4, 'not': 2, 'note': 2}), blocks=visual_memory)
    assert [body_sizes(many, b) for b in many.blocks] == [None, None]                    # more than 16 chosen rows


@needs_cuda
def test_the_inference_kernels_read_the_visual_bank_in_half():
    model, cfg = build('vbank', seed=5)
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        reference = forward(model, batch).velocities[-1][1]
        batch16 = dict(batch, noisy=batch['noisy'].half(), source=batch['source'].half(), radio=batch['radio'].half())
        floor = (forward(copy.deepcopy(model).half(), batch16).velocities[-1][1].float() - reference).abs().mean() / reference.abs().mean()     # half precision of PyTorch itself
        model.half().enable_kernels()
        out = forward(model, batch16).velocities[-1][1]
    assert len(model._kernels.lib.entries[('body', 'f16')][1]) == 2 and model._kernels.lib.misses == {}
    assert torch.isfinite(out).all() and (out.float() - reference).abs().mean() / reference.abs().mean() < 1.5 * floor + 0.02


@needs_cuda
def test_the_visual_bank_of_the_kernels_is_read_by_slot_and_no_matrix_of_the_rows_is_made():
    model, cfg = build('vbank', seed=6)
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        reference = model.visual_prep(batch['source'], GRID, batch['vgrams'])                         # PyTorch: the rows of the candidates of every token
        model.enable_kernels()
        lazy = model.visual_prep(batch['source'], GRID, batch['vgrams'])
        assert reference.rows is not None and lazy.rows is None and lazy.inv_rms is None
        assert lazy.table_inv.shape == (model.vbank.rows.shape[0],)
        rows, inv = lazy.per_token()                                                                   # what a block that runs in PyTorch makes of it, once
        torch.testing.assert_close(rows, reference.rows)
        torch.testing.assert_close(inv, reference.inv_rms)
        forward(model, batch, vprep=lazy)                                                              # a lazy prep given to a pass: the blocks read it by slot


def test_a_block_with_kv_from_has_only_queries_and_reads_the_kv_of_the_source():
    model, cfg = build('kv_from', seed=1)
    reader = model.blocks[1].attn
    assert reader.shares_kv and not any(hasattr(reader, name) for name in ('k_proj', 'v_proj', 'norm_k', 'k_sink'))
    seen = {}
    model.blocks[0].attn.register_forward_hook(lambda module, args, out: seen.__setitem__('exported', out[1]))
    reader.register_forward_pre_hook(lambda module, args: seen.__setitem__('read', args[4]))
    forward(model.eval(), make_batch(cfg))
    assert all(a is b for a, b in zip(seen['exported'], seen['read']))        # the very tensors the source computed: k (RoPE applied), v, sink key


def test_ple_reads_the_text_table_and_the_initial_state():
    model, cfg = build('ple')
    assert model.text_ple.token_table.weight.shape == (cfg.vocab_size, cfg.text_layers.count * 16)
    assert model.trunk_ple.embedding_proj.weight.shape == (2 * 16, cfg.dim) and not hasattr(model.trunk_ple, 'token_table')
    batch = make_batch(cfg)
    base = forward(model.eval(), batch).velocities[-1][1].detach().clone()
    with torch.no_grad():
        model.blocks[1].ple_read.output_norm.weight.zero_()
    assert not torch.allclose(forward(model, batch).velocities[-1][1], base)


@pytest.mark.parametrize('name', ['ple', 'all'])                                                          # the state of one stream, and of two
def test_the_read_of_the_per_layer_embedding_in_pieces_of_the_tokens_is_the_read_in_one(monkeypatch, name):
    from model import block
    model, cfg = build(name, seed=7)
    batch = make_batch(cfg)
    with torch.no_grad():
        whole = forward(model.eval(), batch).velocities[-1][1]
        monkeypatch.setattr(block, 'PLE_PIECE', 3)                                                    # 20 tokens: pieces of 3, the last of 2
        pieces = forward(model, batch).velocities[-1][1]
    torch.testing.assert_close(pieces, whole, atol=5e-6, rtol=1e-4)                                   # the normalised read of the SSM keeps the relative noise of a tiny state


def test_a_checkpoint_of_the_plain_scheme_loads_into_a_model_with_the_new_parts():
    model, _ = build('all')
    plain = build_model(load_img_config(BASE))
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing                                       # everything the plain checkpoint has is in the model; the new parts are what it lacks


# ---------------------------------------------------------------------------------------------------------- the kernels
def grads(model, batch, kernels):
    (model.enable_kernels(inference=False) if kernels else model.disable_kernels())
    model.train().zero_grad()
    out = forward(model, batch)
    loss = sum(v.float().pow(2).mean() for _, v in out.velocities) + out.signature.pow(2).mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@needs_cuda
@pytest.mark.parametrize('name', VARIANTS)
def test_the_training_kernels_agree_with_pytorch(name):
    model, cfg = build(name, seed=3)
    model.to(CUDA)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    ref_loss, ref = grads(model, batch, False)
    loss, got = grads(model, batch, True)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-4)
    assert set(got) == set(ref)
    floor = 1e-5 * max(g.abs().max() for g in ref.values())                    # a gradient at the noise of float32 (5e-8 of a scalar) is compared to that floor
    for n, g in got.items():
        scale = ref[n].abs().max().clamp_min(floor)
        limit = 5e-2 if '.ssm.' in n else 6e-3                                                            # the read of the SSM is normalised: the float32 noise of a tiny state is kept in
        assert (g - ref[n]).abs().max() / scale < limit, f'{n}: {(g - ref[n]).abs().max() / scale:.2e}'   # the gradients of the SSM (PyTorch float32 itself is off by 3e-2 there against float64)


@needs_cuda
@pytest.mark.parametrize('name', VARIANTS)
def test_the_inference_kernels_agree_with_pytorch(name):
    model, cfg = build(name, seed=4)
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    with torch.no_grad():
        reference = forward(model, batch).velocities[-1][1]
        model.enable_kernels()
        fast = forward(model, batch).velocities[-1][1]
        torch.testing.assert_close(fast, reference, atol=3e-4, rtol=2e-3)
        one_call = {fb.body_sizes for fb in model._fast.blocks.values() if fb.body_sizes is not None}
        assert len(model._kernels.lib.entries[('body', 'f32')][1]) == len(one_call) and model._kernels.lib.misses == {}      # every block that can ran as one call
        assert bool(one_call) == (name != 'gate')
        more = forward(model, batch, outer=3, inner=4).velocities[-1][1]
        model.disable_kernels()
        torch.testing.assert_close(more, forward(model, batch, outer=3, inner=4).velocities[-1][1], atol=1e-3, rtol=3e-3)
