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


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='NVFP4 QAT needs CUDA')


def toy_on_the_card(qat, grad_dtype=None):
    """The toy model on the card, its experts, shared experts and attention NVFP4 (QATLinear) when ``qat``, plus a fixed batch and a fixed target of the velocity."""
    from training.imgrun import qat_include
    from training.qat import convert_to_qat
    from .test_img_model import make_batch, run
    cuda = torch.device('cuda')
    model = toy()
    if qat:
        convert_to_qat(model, cuda, include=qat_include, grad_dtype=grad_dtype)
    model = model.to(cuda).train()
    batch = {k: v.to(cuda) for k, v in make_batch(model.cfg).items()}
    torch.manual_seed(1)
    target = torch.randn_like(run(model, batch).velocities[-1][1].detach()) * 0.5
    return model, batch, target


def fit(model, batch, target, name, lr, steps):
    from .test_img_model import run
    optimizer = build_optimizer(model, name, torch.device('cuda'), lr)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (run(model, batch).velocities[-1][1].float() - target).pow(2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    return optimizer, losses


@needs_cuda
def test_adamwqat_moves_the_nvfp4_codes_and_the_dense_rest_and_keeps_everything_finite():
    model, batch, target = toy_on_the_card(qat=True)
    codes = {k: v.clone() for k, v in model.state_dict().items() if k.endswith('.nvfp4_data')}
    dense = model.modulator.up.weight.detach().clone()
    assert codes and all(v.dtype == torch.uint8 for v in codes.values())                       # the experts and the attention hold codes, not float weights
    fit(model, batch, target, 'adamwqat', 3e-3, 5)
    after = model.state_dict()
    assert all(float((after[k] != v).float().mean()) > 0.05 for k, v in codes.items())         # every NVFP4 tensor moved (the codes are updated in place, no master copy)
    assert not torch.equal(dense, model.modulator.up.weight)                                    # the dense rest (the modulator, the routers, the banks) by AdamW
    assert all(torch.isfinite(v).all() for v in after.values() if v.is_floating_point())


@needs_cuda
@pytest.mark.parametrize('lr', [1e-3, 3e-3])
def test_adamwqat_fits_a_batch_about_as_fast_as_adamw_in_float32(lr):
    float_model, batch, target = toy_on_the_card(qat=False)
    _, reference = fit(float_model, batch, target, 'adamw', lr, 20)
    qat_model, batch, target = toy_on_the_card(qat=True)
    _, losses = fit(qat_model, batch, target, 'adamwqat', lr, 20)
    assert losses[0] > 0.1 and reference[-1] < 0.02                                             # there is something to learn, and AdamW learns it
    assert losses[-1] < 0.02 and losses[-1] < 3 * reference[-1] + 0.005, (losses[-1], reference[-1])      # 4-bit weights with no master copy learn it too


@needs_cuda
@pytest.mark.parametrize('grad', [torch.float8_e5m2, torch.float8_e4m3fn])
def test_adamwqat_learns_with_the_gradients_of_the_nvfp4_weights_in_fp8(grad):
    """A byte per value and a scale instead of float32 until the step (train.qat_grad): the weights hold no float32 gradient, and the fit is about as fast."""
    float_model, batch, target = toy_on_the_card(qat=False)
    _, reference = fit(float_model, batch, target, 'adamw', 3e-3, 20)
    model, batch, target = toy_on_the_card(qat=True, grad_dtype=grad)
    _, losses = fit(model, batch, target, 'adamwqat', 3e-3, 20)
    assert losses[-1] < 0.02 and losses[-1] < 3 * reference[-1] + 0.01, (losses[-1], reference[-1])
    from mlops.optim import QATLinear
    layers = [m for m in model.modules() if isinstance(m, QATLinear)]
    assert layers and all(m.grad_dtype == grad for m in layers)


@needs_cuda
def test_adamwqat_state_goes_through_a_checkpoint():
    model, batch, target = toy_on_the_card(qat=True)
    optimizer, _ = fit(model, batch, target, 'adamwqat', 3e-3, 3)
    state = optimizer.state_dict()
    assert len(state) == 2                                                                      # AdamW for the dense rest, AdamWQAT for the NVFP4 layers
    other, batch, target = toy_on_the_card(qat=True)
    other.load_state_dict(model.state_dict())
    restored = build_optimizer(other, 'adamwqat', torch.device('cuda'), 3e-3)
    restored.load_state_dict(state)
    def leaves(x, path=''):
        if isinstance(x, dict):
            for key, value in x.items():
                yield from leaves(value, f'{path}/{key}')
        elif isinstance(x, (list, tuple)):
            for i, value in enumerate(x):
                yield from leaves(value, f'{path}/{i}')
        else:
            yield path, x
    original, after = dict(leaves(state)), dict(leaves(restored.state_dict()))
    assert original.keys() == after.keys() and len(original) > 20
    for path, value in original.items():                                                        # the moments, the step counters and the groups come back as they were saved
        if torch.is_tensor(value):
            assert torch.equal(value.cpu(), after[path].cpu()), path
        else:
            assert value == after[path], path
    from .test_img_model import run
    restored.zero_grad()                                                                        # and the restored optimizer steps without trouble
    ((run(other, batch).velocities[-1][1].float() - target).pow(2).mean()).backward()
    restored.step()
    assert all(torch.isfinite(v).all() for v in other.state_dict().values() if v.is_floating_point())
