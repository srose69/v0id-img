"""The colour term of the loss (training/imgloss.py): it decodes only the samples that count, and the number and the gradients are those of decoding all of them; and the decoder
of the FLUX.2 VAE runs backward one block at a time with the same gradients."""
from types import SimpleNamespace

import pytest
import torch

from training import imgloss as L
from training.imgcodec import ToyCodec

GRID = (4, 4)
COLOR = {'lab': 0.5, 'de': 0.5, 'stats': 0.25, 'sigma_cut': 0.5, 'crop_tokens': 2}
LOSS = {'fm': 1.0, 'color': COLOR, 'stat_head': 0.0, 'align': 0.0}


def setup(sigma, seed=0):
    g = torch.Generator().manual_seed(seed)
    codec = ToyCodec()
    channels = codec.latent_channels * codec.patch ** 2
    velocity = torch.randn(len(sigma), GRID[0] * GRID[1], channels, generator=g).requires_grad_()
    x_t, target = torch.randn(velocity.shape, generator=g), torch.randn(velocity.shape, generator=g)
    y_image = torch.rand(len(sigma), 3, GRID[0] * codec.pixels_per_token, GRID[1] * codec.pixels_per_token, generator=g)
    return codec, velocity, x_t, target, torch.tensor(sigma), y_image


def reference(codec, velocity, x_t, target, sigma, y_image, generator):
    """The colour term as it was written: every sample decoded, the weights of the samples multiplied in, the mean over the batch."""
    omega = L.sigma_weight(sigma, COLOR['sigma_cut'])
    r0, c0, rows, cols = L.crop_window(GRID, COLOR['crop_tokens'], generator)
    z_hat = L.one_step_estimate_tokens(x_t, sigma, velocity)
    window = z_hat.view(len(sigma), GRID[0], GRID[1], -1)[:, r0:r0 + rows, c0:c0 + cols].reshape(len(sigma), rows * cols, -1)
    image = (codec.decode(window, (rows, cols)).float() * 0.5 + 0.5).clamp(0.0, 1.0)
    step = codec.pixels_per_token
    lab, de, stats = L.color_terms(image, y_image[:, :, r0 * step:(r0 + rows) * step, c0 * step:(c0 + cols) * step], None)
    return (omega * (COLOR['lab'] * lab + COLOR['de'] * de + COLOR['stats'] * stats)).mean()


def run(codec, velocity, x_t, target, sigma, y_image, checkpoint_decode=False):
    out = SimpleNamespace(velocities=[(1, velocity)], signature=None)
    model = SimpleNamespace(stat_head=None)
    return L.compute_losses(model, codec, out, x_t, sigma, target, GRID, None, None, y_image, None, LOSS, torch.Generator().manual_seed(5), checkpoint_decode)


@pytest.mark.parametrize('sigma', [[0.1, 0.9, 0.3], [0.1, 0.2], [0.9, 0.7, 0.99, 0.1], [0.05]])
@pytest.mark.parametrize('checkpoint_decode', [False, True])
def test_only_the_samples_with_a_weight_are_decoded_and_the_loss_and_its_gradient_are_the_same(sigma, checkpoint_decode):
    codec, velocity, x_t, target, sigma, y_image = setup(sigma)
    total, parts = run(codec, velocity, x_t, target, sigma, y_image, checkpoint_decode)
    total.backward()
    new_grad = velocity.grad.clone()
    velocity.grad = None
    expected = L.flow_loss([(1, velocity)], target) + reference(codec, velocity, x_t, target, sigma, y_image, torch.Generator().manual_seed(5))
    expected.backward()
    torch.testing.assert_close(total, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(new_grad, velocity.grad, rtol=1e-4, atol=1e-7)


def test_a_sample_without_a_weight_is_not_decoded_and_a_batch_without_any_has_no_colour_term():
    codec, velocity, x_t, target, sigma, y_image = setup([0.1, 0.9, 0.8, 0.2])
    seen = []
    real = codec.decode
    codec.decode = lambda tokens, grid: (seen.append(len(tokens)), real(tokens, grid))[1]
    run(codec, velocity, x_t, target, sigma, y_image)
    assert seen == [2]                                                                # the two samples under sigma_cut, not four
    seen.clear()
    _, parts = run(codec, velocity, x_t, target, torch.tensor([0.9, 0.8, 0.7, 0.6]), y_image)
    assert seen == [] and 'color' not in parts


def test_the_decoder_of_the_flux2_vae_runs_backward_block_by_block_with_the_same_gradients(tmp_path):
    diffusers = pytest.importorskip('diffusers')
    from training.imgcodec import Flux2Codec
    config = dict(in_channels=3, out_channels=3, down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4, block_out_channels=(8, 8, 8, 8),
                  layers_per_block=1, latent_channels=8, norm_num_groups=4, sample_size=64, patch_size=(2, 2))
    try:
        diffusers.AutoencoderKLFlux2(**config).save_pretrained(tmp_path)
    except TypeError as error:
        pytest.skip(f'this diffusers builds AutoencoderKLFlux2 differently: {error}')
    codec = Flux2Codec(str(tmp_path), subfolder=None)
    tokens = torch.randn(2, 4, 8 * 4, generator=torch.Generator().manual_seed(0))
    grads = []
    for checkpointing in (False, True):
        if checkpointing:
            codec.enable_checkpointing()
            assert codec.checkpoints_itself and codec.vae.decoder.gradient_checkpointing
        t = tokens.clone().requires_grad_()
        image = codec.decode(t, (2, 2))
        image.square().mean().backward()
        grads.append(t.grad)
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-4, atol=1e-8)
