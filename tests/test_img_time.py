"""The model works in time: the noise level sigma, the round of the outer loop and the number of the iteration reach the router as a rotation (ToPE) and the modulation, the SSM and
the memory readers as the time embedding, on the three paths (PyTorch, the training kernels, the inference kernels)."""
import pytest
import torch

from model import build_model
from model.moe import IterMoE
from .test_img_model import make_batch
from .test_img_variants import CUDA, VARIANTS, build, forward, grads, needs_cuda, variant


def test_the_router_of_every_iteration_gets_the_rotation_of_that_iteration(monkeypatch):
    model, cfg = build('static', seed=1)
    model.eval()
    batch = make_batch(cfg)
    seen, real = [], IterMoE.logits
    monkeypatch.setattr(IterMoE, 'logits', lambda self, u, read, rot, r: (seen.append((r, rot[0].detach().clone(), rot[1].detach().clone())), real(self, u, read, rot, r))[1])
    with torch.no_grad():
        forward(model, batch, outer=1, inner=4)
    assert {r for r, _, _ in seen} == {1, 2, 3, 4}
    for r, cos, sin in seen:
        want_cos, want_sin = model.rotation(batch['sigma'], 1, r)                           # beyond the trained iterations the last phase is used
        torch.testing.assert_close(cos, want_cos), torch.testing.assert_close(sin, want_sin)
    by_r = {r: c for r, c, _ in seen}
    assert not torch.allclose(by_r[1], by_r[2]) and not torch.allclose(by_r[2], by_r[3])


def test_the_rotation_is_the_sum_of_the_angles_of_the_noise_the_round_and_the_iteration():
    model, cfg = build('static', seed=3)
    sigma = torch.tensor([0.1, 0.7])
    cos, sin = model.rotation(sigma, 2, 3)
    angles = sigma[:, None] * model.rot_freq[None] + model.rot_out[min(2, len(model.rot_out)) - 1] + model.rot_in[min(3, len(model.rot_in)) - 1]
    torch.testing.assert_close(cos, angles.cos()), torch.testing.assert_close(sin, angles.sin())
    assert model.rot_freq.min() > 0 and float(model.rot_freq[0]) < float(model.rot_freq[-1])    # the frequencies run from slow to fast, as in RoPE


def test_the_output_depends_on_sigma_and_on_the_rotation_of_the_router():
    model, cfg = build('static', seed=2)
    model.eval()
    batch = make_batch(cfg)
    with torch.no_grad():
        a = forward(model, batch).velocities[-1][1]
        late = forward(model, dict(batch, sigma=1.0 - batch['sigma'])).velocities[-1][1]
        assert not torch.allclose(a, late)
        model.rot_freq.zero_(), model.rot_out.zero_(), model.rot_in.zero_()                 # no rotation at all
        still = forward(model, batch).velocities[-1][1]
    assert not torch.allclose(a, still)                                                       # the router reads the time


@needs_cuda
@pytest.mark.parametrize('name', ['static', 'mhc'])
def test_every_path_gives_the_router_the_same_rotation(name):
    model, cfg = build(name, seed=6)
    model.to(CUDA).eval()
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    for sigma in (0.15, 0.85):
        batch['sigma'] = torch.full_like(batch['sigma'], sigma)
        with torch.no_grad():
            model.disable_kernels()
            reference = forward(model, batch, outer=2, inner=4).velocities[-1][1]            # more iterations than trained: the router and the phase of the last one
            model.enable_kernels()
            fast = forward(model, batch, outer=2, inner=4).velocities[-1][1]
        torch.testing.assert_close(fast, reference, atol=1e-3, rtol=3e-3)
        model.disable_kernels()


@needs_cuda
def test_the_training_kernels_give_the_phases_of_the_rotation_the_same_gradient():
    model, cfg = build('static', seed=7)
    model.to(CUDA)
    batch = {k: v.to(CUDA) for k, v in make_batch(cfg).items()}
    ref_loss, ref = grads(model, batch, False)
    loss, got = grads(model, batch, True)
    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-4)
    for n in ('rot_in', 'rot_out'):
        assert ref[n].abs().max() > 0 and (got[n] - ref[n]).abs().max() / ref[n].abs().max() < 6e-3, n


def test_the_number_of_the_round_and_of_the_iteration_is_as_visible_as_the_noise_level():
    torch.manual_seed(1)
    model = build_model(variant(**VARIANTS['static']))                                               # as initialised (build() of the other tests scales the weights)
    for table in (model.e_out, model.e_in):
        rms = table.detach().pow(2).mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=0)                     # at the scale of the time embedding, not a weak noise
    sums = torch.stack([model.e_out[i] + model.e_in[j] for i in range(model.e_out.shape[0]) for j in range(model.e_in.shape[0])])
    apart = (sums[:, None] - sums[None]).pow(2).mean(-1).sqrt() + torch.eye(len(sums)) * 10
    assert float(apart.min()) > 0.5                                                                   # every (round, iteration) is another vector, at the scale of the time: round 2 of iteration 1 is not round 1 of iteration 2
