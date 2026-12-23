"""The model works in time: the noise level sigma and the number of the iteration reach the router, the modulation and the SSM of every block, on the three paths
(PyTorch, the training kernels, the inference kernels)."""
import pytest
import torch

from model.moe import IterMoE
from .test_img_model import make_batch
from .test_img_variants import CUDA, build, forward, grads, needs_cuda


def with_time_in_the_router(model, scale=0.6):
    """The weights of the router that read the time are weak noise at the start: make them matter, so that a wrong time shows."""
    d = model.cfg.dim
    with torch.no_grad():
        for block in model.blocks:
            block.moe.router_weight[:, 2 * d:].normal_(0.0, scale)


def test_the_router_of_every_iteration_gets_the_time_of_that_iteration(monkeypatch):
    model, cfg = build('static', seed=1)
    model.eval()
    batch = make_batch(cfg)
    seen, real = [], IterMoE.logits
    monkeypatch.setattr(IterMoE, 'logits', lambda self, u, read, temb, r: (seen.append((r, temb.detach().clone())), real(self, u, read, temb, r))[1])
    with torch.no_grad():
        forward(model, batch, outer=1, inner=4)
    base = model.time_embedding(batch['sigma']) + model.e_out[0]                      # the time of the pass, then the embedding of the iteration
    assert {r for r, _ in seen} == {1, 2, 3, 4}
    for r, temb in seen:
        torch.testing.assert_close(temb, base + model.e_in[min(r, model.e_in.shape[0]) - 1])        # beyond the trained iterations the last embedding is used
    by_r = dict(seen)
    assert not torch.allclose(by_r[1], by_r[2]) and not torch.allclose(by_r[2], by_r[3])


def test_the_output_depends_on_sigma_and_on_the_time_slice_of_the_router():
    model, cfg = build('static', seed=2)
    model.eval()
    batch = make_batch(cfg)
    with torch.no_grad():
        a = forward(model, batch).velocities[-1][1]
        late = forward(model, dict(batch, sigma=1.0 - batch['sigma'])).velocities[-1][1]
        assert not torch.allclose(a, late)
        with_time_in_the_router(model)
        loud = forward(model, batch).velocities[-1][1]
        for block in model.blocks:
            block.moe.router_weight[:, 2 * cfg.dim:].zero_()
        silent = forward(model, batch).velocities[-1][1]
    assert not torch.allclose(loud, silent)                                           # the router reads the time


@needs_cuda
@pytest.mark.parametrize('name', ['static', 'mhc'])
def test_every_path_gives_the_router_the_same_time(name):
    model, cfg = build(name, seed=6)
    with_time_in_the_router(model)
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    for sigma in (0.15, 0.85):
        batch['sigma'] = torch.full_like(batch['sigma'], sigma)
        with torch.no_grad():
            model.disable_kernels()
            reference = forward(model, batch, outer=2, inner=4).velocities[-1][1]            # more iterations than trained: the router and the embedding of the last one
            model.enable_kernels()
            fast = forward(model, batch, outer=2, inner=4).velocities[-1][1]
        torch.testing.assert_close(fast, reference, atol=1e-3, rtol=3e-3)
        model.disable_kernels()


@needs_cuda
def test_the_training_kernels_give_the_router_the_same_time():
    model, cfg = build('static', seed=7)
    with_time_in_the_router(model)
    model.to(CUDA)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    ref_loss, ref = grads(model, batch, False)
    loss, got = grads(model, batch, True)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-4)
    for n in (n for n in ref if n.endswith('moe.router_weight')):
        d = cfg.dim
        want, have = ref[n][:, 2 * d:], got[n][:, 2 * d:]                                  # the gradient of the weights that read the time
        assert want.abs().max() > 0 and (have - want).abs().max() / want.abs().max() < 6e-3, n
