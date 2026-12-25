"""Flow matching of v0id-img: X_t = (1 - sigma) z_y + sigma eps, the target v* = eps - z_y, the sampler of FLUX.2
(FlowMatchEulerDiscreteScheduler with the shift mu of ``compute_empirical_mu``) and Euler steps X <- X + (sigma' - sigma) v."""
import math

import torch


def sample_sigma(batch, sigma, device=None, generator=None):
    """sigma ~ logit-normal(mean, std): sigmoid of a normal sample."""
    z = torch.randn(batch, device=device, generator=generator) * sigma.std + sigma.mean
    return torch.sigmoid(z)


def noise_amplitude(height, width, beta, device=None):
    """The filter f^-beta of the noise over a height x width grid (cycles per latent pixel, the rfft layout [height, width // 2 + 1]), scaled so that the output of the
    filter on unit white noise has unit variance. The zero frequency takes the amplitude of the lowest one, so the field keeps a mean of its own."""
    fy, fx = torch.fft.fftfreq(height, device=device)[:, None], torch.fft.fftfreq(width, device=device)[None, :]
    f = (fy ** 2 + fx ** 2).sqrt()
    lowest = f[f > 0].min() if height * width > 1 else torch.ones((), device=device)
    amplitude = f.clamp_min(lowest) ** -beta
    amplitude = amplitude / amplitude.square().mean().sqrt()
    return amplitude[:, :width // 2 + 1]


def make_noise(shape, grid, cfg, device=None, generator=None):
    """The start noise eps [B, N, C] of the flow, N = grid[0] grid[1] tokens: unit variance everywhere, Gaussian. With ``flow.noise.beta`` 0 it is white (torch.randn). Otherwise it
    is white noise filtered to the amplitude spectrum f^-beta over the grid of the latents of the VAE, a field for every channel on its own (the channels are independent), and
    then cut into tokens as the latents are, so neighbouring pixels of the latent, those of one token too, are correlated."""
    beta = cfg.flow.noise.beta
    if not beta:
        return torch.randn(shape, device=device, generator=generator)
    from .imgcodec import pack, patchify
    batch, tokens, channels = shape
    patch, latent_channels = cfg.vae.patch, cfg.vae.latent_channels
    if channels != latent_channels * patch ** 2 or tokens != grid[0] * grid[1]:
        raise ValueError(f'noise of shape {tuple(shape)} does not fit the grid {tuple(grid)} of tokens of {latent_channels} x {patch} x {patch} channels')
    height, width = grid[0] * patch, grid[1] * patch
    white = torch.randn(batch, latent_channels, height, width, device=device, generator=generator)
    field = torch.fft.irfft2(torch.fft.rfft2(white, norm='ortho') * noise_amplitude(height, width, beta, device), s=(height, width), norm='ortho')
    return pack(patchify(field, patch))


def make_noisy(z_y, sigma, eps):
    """-> X_t, v*: z_y, eps [B, N, C], sigma [B]."""
    s = sigma.view(-1, 1, 1).to(z_y.dtype)
    return (1 - s) * z_y + s * eps, eps - z_y


def one_step_estimate(x_t, sigma, velocity):
    """z_hat = X_t - sigma v_hat: the one-step estimate of z_y (the colour losses are computed on its decoding)."""
    return x_t - sigma.view(-1, 1, 1).to(x_t.dtype) * velocity


def compute_empirical_mu(image_seq_len, num_steps):
    """pipeline_flux2.py of diffusers."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def sigma_schedule(steps, image_seq_len):
    """linspace(1, 1/steps, steps) shifted exponentially by mu, and a final 0: [steps + 1], decreasing."""
    sigmas = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    mu = compute_empirical_mu(image_seq_len, steps)
    shifted = math.exp(mu) / (math.exp(mu) + (1.0 / sigmas - 1.0))
    return torch.cat([shifted, torch.zeros(1, dtype=torch.float64)]).float()


@torch.no_grad()
def euler_sample(velocity_fn, noise, sigmas, callback=None):
    """velocity_fn(X, sigma [B]) -> v_hat; X <- X + (sigma' - sigma) v_hat over the schedule. -> X_0 (the normalised tokens).
    callback(step, steps, x, v, sigma) runs after the velocity of every step (step from 1); ``x - sigma v`` is the estimate of the finished picture at that
    point (the one-step estimate z_y = X_t - sigma v of the training), and an exception raised in the callback stops the sampling."""
    x = noise
    steps = len(sigmas) - 1
    for step, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:]), 1):
        sigma_b = sigma.expand(x.shape[0]).to(x.device)
        v = velocity_fn(x, sigma_b)
        if callback is not None:
            callback(step, steps, x, v, sigma.to(x.device))
        x = x + (sigma_next - sigma).to(x.device) * v
    return x
