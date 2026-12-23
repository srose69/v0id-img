import pytest
import torch

from model import build_model, load_config
from training.optim import build_optimizer
from .conftest import ROOT

TOY = ROOT / 'configs/v0id-img-test.yaml'


def toy():
    torch.manual_seed(0)
    return build_model(load_config(TOY))


def named(group, model):
    ids = {id(p): n for n, p in model.named_parameters()}
    return {ids[id(p)] for p in group['params']}


def test_muon_gets_hidden_matrices_and_adamw_everything_else():
    model = toy()
    muon, adam = build_optimizer(model, 'muon', torch.device('cpu'), 1e-3).optimizers
    muon_names = {n for g in muon.param_groups for n in named(g, model)}
    adam_names = {n for g in adam.param_groups for n in named(g, model)}
    assert not muon_names & adam_names
    assert muon_names | adam_names == {n for n, _ in model.named_parameters()}
    for included in ('blocks.0.attn.q_proj.weight', 'blocks.0.moe.experts.0.gate_proj.weight', 'blocks.0.moe.experts.0.down_proj.weight',
                     'blocks.0.moe.experts.0.mem_proj.weight', 'blocks.0.shared.up_proj.weight', 'blocks.1.moe.experts.0.weight', 'blocks.1.shared.weight',
                     'text_layers.0.mlp.gate_proj.weight', 'text_layers.0.attn.q_proj.weight'):
        assert included in muon_names, included
    for excluded in ('embedding.weight', 'blocks.0.moe.router_weight', 'blocks.1.moe.experts.0.mask_logits', 'bank.rows', 'modulator.up.weight',
                     'blocks.0.reader.key_proj.weight', 'proj_out.weight', 'stat_proj.weight'):
        assert excluded in adam_names, excluded
    assert all(p.ndim == 2 for g in muon.param_groups for p in g['params'])


def test_adamw_decays_matrices_not_norms_and_lr_factor_scales_every_group():
    model = toy()
    optimizer = build_optimizer(model, 'adamw', torch.device('cpu'), 1e-3, weight_decay=.1)
    decays = {n: g['weight_decay'] for g in optimizer.param_groups for n in named(g, model)}
    assert decays['blocks.0.attn.q_proj.weight'] == .1 and decays['text_norm.weight'] == 0
    optimizer.set_lr_factor(.5)
    assert {g['lr'] for g in optimizer.param_groups} == {5e-4}


@pytest.mark.parametrize('name', ['adamw', 'muon'])
def test_a_step_changes_the_weights_and_keeps_them_finite(name):
    model = toy().train()
    optimizer = build_optimizer(model, name, torch.device('cpu'), 1e-3, muon_lr=.02)
    before = model.blocks[0].attn.q_proj.weight.clone()
    from .test_img_model import make_batch, run
    batch = make_batch(model.cfg)
    run(model, batch).velocities[-1][1].pow(2).mean().backward()
    optimizer.step()
    assert not torch.equal(before, model.blocks[0].attn.q_proj.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_adamwqat_needs_converted_layers():
    with pytest.raises(Exception):
        build_optimizer(toy(), 'adamwqat', torch.device('cpu'), 1e-3)
