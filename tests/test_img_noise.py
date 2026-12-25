"""The start noise of the flow (training/imgflow.py make_noise, ``flow.noise.beta``): white at 0, otherwise Gaussian with the amplitude spectrum f^-beta over the latent grid, unit variance, a field per channel."""
import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from model import config_to_dict, load_config, stored_config
from training import imgflow as FL
from training import imgrun
from training import imgtrain
from training import imgprompt as P
from training.imgcodec import make_codec, make_radio, unpack, unpatchify
from .conftest import ROOT
from .test_img_train import CONFIG, run  # noqa: F401  (the fixture)

GRID = (18, 32)                                                 # the tokens of a crop of 512 x 288


def config(beta):
    data = yaml.safe_load(open(ROOT / 'configs/v0id-img-test.yaml'))
    data.setdefault('flow', {})['noise'] = {'beta': beta}
    return load_config(data)


def draw(beta, batch=64, grid=GRID, seed=0):
    cfg = config(beta)
    channels = cfg.vae.latent_channels * cfg.vae.patch ** 2
    generator = torch.Generator().manual_seed(seed)
    return cfg, FL.make_noise((batch, grid[0] * grid[1], channels), grid, cfg, generator=generator)


def latent_field(cfg, tokens, grid):
    """[B, C, 2h, 2w]: the noise as the grid of the latents of the VAE."""
    return unpatchify(unpack(tokens, grid), cfg.vae.patch)


def neighbour_correlation(field):
    a, b = field[..., :, :-1].reshape(-1), field[..., :, 1:].reshape(-1)
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def test_beta_zero_is_the_white_noise_of_before_bit_for_bit():
    cfg, noise = draw(0.0, batch=3)
    generator = torch.Generator().manual_seed(0)
    torch.testing.assert_close(noise, torch.randn(noise.shape, generator=generator), rtol=0, atol=0)


@pytest.mark.parametrize('beta', [0.5, 0.75, 1.0, 1.5])
def test_the_noise_has_unit_variance_and_is_gaussian(beta):
    _, noise = draw(beta, batch=96)
    means = noise.mean(1)                                                            # the mean of a field is its own (the zero frequency has the amplitude of the lowest): it is zero on average
    assert abs(float(means.mean())) < 4 * float(means.std()) / means.numel() ** 0.5
    assert abs(float(noise.var()) - 1.0) < 0.04                                    # the filter is scaled to the variance of the white noise it filters
    kurtosis = float(((noise - noise.mean()) ** 4).mean() / noise.var() ** 2)
    assert abs(kurtosis - 3.0) < 0.15                                                # a linear filter of a Gaussian is Gaussian


def test_neighbours_in_the_latent_grid_are_correlated_in_proportion_to_beta():
    correlations = []
    for beta in (0.0, 0.75, 1.0):
        cfg, noise = draw(beta)
        correlations.append(neighbour_correlation(latent_field(cfg, noise, GRID)))
    assert abs(correlations[0]) < 0.01
    assert 0.2 < correlations[1] < correlations[2]
    assert correlations[2] > 0.4


def test_the_power_spectrum_falls_as_f_to_the_minus_two_beta():
    grid = (32, 32)
    for beta in (0.75, 1.0):
        cfg, noise = draw(beta, batch=64, grid=grid)
        field = latent_field(cfg, noise, grid)
        power = torch.fft.fft2(field, norm='ortho').abs().square().mean((0, 1))
        h, w = power.shape
        f = (torch.fft.fftfreq(h)[:, None] ** 2 + torch.fft.fftfreq(w)[None, :] ** 2).sqrt()
        keep = (f > 0.03) & (f < 0.3)
        slope = np.polyfit(np.log(f[keep].numpy()), np.log(power[keep].numpy()), 1)[0]
        assert abs(slope + 2 * beta) < 0.15


def test_the_channels_and_the_items_of_a_batch_are_independent():
    cfg, noise = draw(1.0, batch=64)
    field = latent_field(cfg, noise, GRID)
    a, b = field[:, 0].reshape(-1), field[:, 1].reshape(-1)
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.03
    a, b = field[:32].reshape(-1), field[32:].reshape(-1)
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.03


def test_a_generator_fixes_the_noise_and_the_seed_changes_it():
    _, a = draw(1.0, batch=2, seed=5)
    _, b = draw(1.0, batch=2, seed=5)
    _, c = draw(1.0, batch=2, seed=6)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.allclose(a, c)


def test_a_shape_that_does_not_fit_the_grid_is_named():
    cfg = config(1.0)
    with pytest.raises(ValueError, match='does not fit the grid'):
        FL.make_noise((1, 10, 16), (4, 4), cfg)


def test_the_target_of_the_flow_uses_the_same_realisation_of_the_noise():
    cfg, eps = draw(1.0, batch=2)
    z_y = torch.randn_like(eps)
    sigma = torch.tensor([0.3, 0.8])
    noisy, target = FL.make_noisy(z_y, sigma, eps)
    torch.testing.assert_close(target, eps - z_y)
    torch.testing.assert_close((noisy - (1 - sigma.view(-1, 1, 1)) * z_y) / sigma.view(-1, 1, 1), eps)


def test_beta_is_a_key_of_the_config_that_goes_through_the_stored_form_and_is_checked():
    cfg = config(0.75)
    assert load_config(config_to_dict(cfg)).flow.noise.beta == 0.75
    assert load_config(yaml.safe_load(open(ROOT / 'configs/v0id-img-test.yaml'))).flow.noise.beta == 1.0              # a YAML that does not name it gets the coloured noise
    for bad in (-0.1, 3.5, 'pink', True):
        with pytest.raises(ValueError, match='flow.noise.beta'):
            config(bad)


def test_a_stored_config_from_before_the_noise_key_is_white_and_one_with_it_keeps_it():
    stored = config_to_dict(config(0.75))
    assert stored_config(stored).flow.noise.beta == 0.75
    del stored['flow']['noise']
    assert stored_config(stored).flow.noise.beta == 0.0                                      # the model was trained and is sampled with white noise
    del stored['flow']
    assert stored_config(stored).flow.noise.beta == 0.0 and load_config(stored).flow.noise.beta == 1.0


def test_the_shipped_configs_name_the_noise_they_have():
    for path in sorted((ROOT / 'configs').glob('*.yaml')):
        data = yaml.safe_load(open(path))
        beta = (data.get('flow') or {}).get('noise', {}).get('beta')
        assert beta in (None, 1.0), path.name                                                # a config that names it names the default
        assert load_config(path).flow.noise.beta == 1.0


def test_the_flag_sets_the_noise_of_the_run_and_the_checkpoint_carries_it(run, tmp_path, monkeypatch):  # noqa: F811
    with pytest.raises(SystemExit):
        imgtrain.parse_args(['--config', CONFIG, '--dataset', 'd', '--tokenizer', 't', '--noise-beta', '4'])
    drawn, real = [], FL.make_noise
    monkeypatch.setattr(FL, 'make_noise', lambda shape, grid, cfg, **kw: (drawn.append(cfg.flow.noise.beta), real(shape, grid, cfg, **kw))[1])
    imgtrain.main(['--config', CONFIG, '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'run'), '--device', 'cpu', '--steps', '2',
                   '--warmup', '1', '--eval-every', '2', '--log-every', '1', '--batch-size', '2', '--seed', '3', '--noise-beta', '0.75'])
    assert drawn and set(drawn) == {0.75}
    assert json.loads((tmp_path / 'run' / 'config.json').read_text())['flow']['noise']['beta'] == 0.75
    assert imgrun.load_checkpoint(tmp_path / 'run' / 'last.pt')[1].flow.noise.beta == 0.75


def test_training_and_the_sampler_both_draw_the_coloured_noise(run, tmp_path, monkeypatch):  # noqa: F811
    data = yaml.safe_load(open(CONFIG))
    data.setdefault('flow', {})['noise'] = {'beta': 1.0}
    path = tmp_path / 'pink.yaml'
    path.write_text(yaml.safe_dump(data))
    drawn = []
    real = FL.make_noise

    def spy(shape, grid, cfg, **kwargs):
        drawn.append(cfg.flow.noise.beta)
        return real(shape, grid, cfg, **kwargs)
    monkeypatch.setattr(FL, 'make_noise', spy)
    imgtrain.main(['--config', str(path), '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'run'), '--device', 'cpu',
                   '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2', '--seed', '3'])
    lines = [json.loads(l) for l in (tmp_path / 'run' / 'history.jsonl').read_text().splitlines()]
    assert lines[-1]['event'] == 'finished' and all(np.isfinite(l['loss']) for l in lines if l['event'] == 'train')
    assert drawn and set(drawn) == {1.0}                                                       # the steps and the validation drew it
    model, cfg, tokenizer, payload = imgrun.load_checkpoint(tmp_path / 'run' / 'last.pt')
    assert cfg.flow.noise.beta == 1.0                                                          # the checkpoint carries the law of its noise to the sampler
    drawn.clear()
    x = np.asarray(Image.open(sorted(run['photos'].glob('*.png'))[0]).convert('RGB').crop((0, 0, 64, 64))).astype(np.float64) / 255
    args = (model, cfg, make_codec(cfg), make_radio(cfg), tokenizer, P.BankHasher(tokenizer, cfg.bank), x, {'edit': 'apply vivid'})
    pink = imgrun.edit(*args, steps=2, seed=1)
    assert drawn == [1.0]
    cfg.flow.noise.beta = 0.0
    white = imgrun.edit(*args[:1], cfg, *args[2:], steps=2, seed=1)
    assert np.isfinite(pink).all() and not np.allclose(pink, white, atol=1e-4)                 # the same model and seed, another noise
