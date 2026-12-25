"""The losses of v0id-img: flow matching with deep supervision, colour in Lab and Delta E on the decoded one-step estimate,
the global statistics S(.), the auxiliary head on the block of statistics and the alignment of the routes with the command.

Normalisation (the document writes ||.||_1): means over the elements; Lab is divided by 100 so that L, a and b are of the order of 1.
"""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.config import SOFT_STATS_DIM
from . import imgprompt as P

_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
LAB_SCALE = 100.0


def srgb_to_lab(rgb):
    """[B, 3, H, W] sRGB in [0, 1] -> Lab (D65), differentiable (sRGB -> linear -> XYZ -> Lab)."""
    rgb = rgb.float().clamp(0.0, 1.0)
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum('xc,bchw->bxhw', _M.to(rgb), linear) / _WHITE.to(rgb).view(1, 3, 1, 1)
    delta = 6.0 / 29.0
    f = torch.where(xyz > delta ** 3, xyz.clamp_min(delta ** 3).pow(1.0 / 3.0), xyz / (3 * delta ** 2) + 4.0 / 29.0)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def delta_e76(lab_a, lab_b):
    """CIE76 per pixel: [B, 1, H, W] -> mean over the pixels [B]."""
    return torch.sqrt((lab_a - lab_b).square().sum(1) + 1e-6).mean((1, 2)) / LAB_SCALE


def _soft_histogram(values, lo, hi, bins):
    """Triangular (linear) soft binning, mass per bin [B, bins]; differentiable."""
    width = (hi - lo) / bins
    centers = lo + (torch.arange(bins, device=values.device, dtype=values.dtype) + 0.5) * width
    weights = (1 - (values[:, :, None].clamp(lo, hi) - centers) .abs() / width).clamp_min(0)
    return weights.sum(1) / weights.sum((1, 2)).unsqueeze(-1).clamp_min(1e-9)


def soft_stats(rgb, max_pixels=16384):
    """S(image) [B, 82] in the same scales as the tokens of the prompt (training/imgprompt.py): 28 percentiles of L, R, G, B, the Lab means and
    standard deviations, and the 16-bin Lab histograms (soft, as masses mapped by ln(1 + 255 m) / ln 256). Differentiable: the percentiles are
    quantiles of a regular subsample of the pixels, the histograms are soft."""
    rgb = rgb.float().clamp(0.0, 1.0)
    lab = srgb_to_lab(rgb)
    b = rgb.shape[0]
    flat_rgb, flat_lab = rgb.reshape(b, 3, -1), lab.reshape(b, 3, -1)
    step = max(1, flat_rgb.shape[-1] // max_pixels)
    sample_rgb, sample_lab = flat_rgb[..., ::step], flat_lab[..., ::step]
    q = torch.tensor(P.PERCENTILES, dtype=torch.float32, device=rgb.device) / 100.0
    channels = [sample_lab[:, 0] / 100.0, sample_rgb[:, 0], sample_rgb[:, 1], sample_rgb[:, 2]]
    percentiles = torch.cat([torch.quantile(c, q, dim=1).T for c in channels], 1)                 # [B, 28]
    mean = torch.stack([flat_lab[:, 0].mean(-1) / 100.0, (flat_lab[:, 1].mean(-1) + 128) / 255.0, (flat_lab[:, 2].mean(-1) + 128) / 255.0], 1)
    std = (flat_lab.std(-1) / 64.0).clamp(max=1.0)
    hists = [_soft_histogram(sample_lab[:, c], *P.LAB_RANGES[c], P.COARSE_BINS) for c in range(3)]
    levels = torch.cat([torch.log1p(255.0 * h) / math.log(256.0) for h in hists], 1)
    out = torch.cat([percentiles, mean, std, levels], 1)
    assert out.shape[1] == SOFT_STATS_DIM
    return out


def flow_losses(velocities, target, weight=None):
    """sum_ro w_ro ||v_hat_ro - v*||^2 with w_ro = ro / sum ro over the outer iterations that have a head (mean over the elements), and the same with the error of a token multiplied by
    ``weight`` [B, N] (the weight of its anchors, training/imganchor.py). -> (the plain loss, the weighted one); both come from one error per token [B, N], so the weight costs a [B, N] map and
    nothing the size of the latents. Without ``weight`` the two are one."""
    total = sum(ro for ro, _ in velocities)
    plain = weighted = 0.0
    for ro, v in velocities:
        error = (v.float() - target.float()).square().mean(-1)
        plain = plain + ro / total * error.mean()
        if weight is not None:
            weighted = weighted + ro / total * (error * weight).mean()
    return plain, plain if weight is None else weighted


def flow_loss(velocities, target):
    return flow_losses(velocities, target)[0]


def sigma_weight(sigma, cut):
    """omega(sigma) = clamp(1 - sigma / cut, 0, 1): the colour is measured at small noise."""
    return (1 - sigma / cut).clamp(0.0, 1.0)


def color_terms(image, target, weights, labs=None):
    """image, target [B, 3, H, W] in [0, 1] -> per-sample (lab L1, delta E, stats L1), already mean over the elements. labs: their Lab, when the caller has made it."""
    lab_a, lab_b = labs if labs is not None else (srgb_to_lab(image), srgb_to_lab(target))
    lab = (lab_a - lab_b).abs().mean((1, 2, 3)) / LAB_SCALE
    de = delta_e76(lab_a, lab_b)
    with torch.no_grad():
        stats_target = soft_stats(target)
    stats = (soft_stats(image) - stats_target).abs().mean(1)
    return lab, de, stats


def crop_window(grid, tokens, generator=None):
    """A random window of at most tokens x tokens of the token grid: (row0, col0, rows, cols)."""
    rows, cols = min(tokens, grid[0]), min(tokens, grid[1])
    r0 = int(torch.randint(0, grid[0] - rows + 1, (1,), generator=generator))
    c0 = int(torch.randint(0, grid[1] - cols + 1, (1,), generator=generator))
    return r0, c0, rows, cols


def anchor_weight(targets, grid, step, anchor):
    """The weight of the flow loss on the tokens, 1 + lambda W [B, N], W the density of the anchors of the target picture on the token grid (training/imganchor.py); None when lambda is 0."""
    if not anchor['weight']:
        return None
    from . import imganchor
    return 1.0 + anchor['weight'] * imganchor.token_weights(targets, grid, step, anchor['per_token'])


def compute_losses(model, codec, out, x_t, sigma, target, grid, prefix, pooled_command, y_image, y_stats, loss_cfg, generator=None,
                   checkpoint_decode=False):
    """All terms of the loss. y_image [B, 3, H, W] in [0, 1] (the target picture, the crop of the sample), y_stats [B, 82] = S(y).
    -> total and a dict of floats for the log. ``fm`` in the log is the plain flow loss, what the validation and the best checkpoint follow; with ``loss.anchor.weight`` the loss that is
    trained is the one with the weight of the anchors on the tokens, and ``anchor`` is what that weight adds to it. ``loss.anchor.color`` and ``position`` are the terms that hold the anchors
    of the target to the decoded window of the colour loss (training/imganchor.py ``window_terms``): ``anchor_color``, ``anchor_pos`` (the displacement) and ``anchor_level``."""
    color, anchor = loss_cfg['color'], loss_cfg.get('anchor') or {}
    on_window = bool(anchor.get('color') or anchor.get('position'))
    targets = None
    if anchor.get('weight') or on_window:
        from . import imganchor
        targets = imganchor.analyse(y_image, anchor['radius'], anchor['coverage'])
    weight = anchor_weight(targets, grid, codec.pixels_per_token, anchor) if anchor.get('weight') else None
    plain, weighted = flow_losses(out.velocities, target, weight)
    parts = {'fm': plain}
    total = loss_cfg['fm'] * weighted
    if weight is not None:
        parts['anchor'] = weighted.detach() - plain.detach()
    last = out.velocities[-1][1]
    omega = sigma_weight(sigma, color['sigma_cut'])
    colour_on = bool(color['lab'] or color['de'] or color['stats'])
    if (colour_on or on_window) and omega.max() > 0:
        active = (omega > 0).nonzero().flatten()                    # a sample whose weight is 0 adds nothing to the loss or to the gradients: it is not decoded
        r0, c0, rows, cols = crop_window(grid, color['crop_tokens'], generator)
        z_hat = one_step_estimate_tokens(x_t[active], sigma[active], last[active])
        window = z_hat.view(len(active), grid[0], grid[1], -1)[:, r0:r0 + rows, c0:c0 + cols].reshape(len(active), rows * cols, -1)
        decode = lambda t: codec.decode(t, (rows, cols))
        image = checkpoint(decode, window, use_reentrant=False) if checkpoint_decode and not codec.checkpoints_itself else decode(window)
        image = (image.float() * 0.5 + 0.5).clamp(0.0, 1.0)
        step = codec.pixels_per_token
        target_image = y_image[active][:, :, r0 * step:(r0 + rows) * step, c0 * step:(c0 + cols) * step]
        labs = (srgb_to_lab(image), srgb_to_lab(target_image)) if on_window else None
        if colour_on:
            lab, de, stats = color_terms(image, target_image, None, labs)
            per_sample = color['lab'] * lab + color['de'] * de + color['stats'] * stats
            parts['color'] = (omega[active] * per_sample).sum() / len(omega)           # the mean over the whole batch, as if the others were decoded and weighed 0
            total = total + parts['color']
        if on_window:
            held, displaced, level = imganchor.window_terms(image, labs[0], labs[1], targets.of(active), (r0 * step, c0 * step), step, anchor['per_token'], anchor['tolerance'], LAB_SCALE,
                                                           bool(anchor['color']), bool(anchor['position']), target_window=target_image)
            for name, value, coefficient in (('anchor_color', held, anchor['color']), ('anchor_pos', displaced, anchor['position']), ('anchor_level', level, anchor['position'])):
                parts[name] = (omega[active] * value).sum() / len(omega)
                total = total + coefficient * parts[name]
    if loss_cfg['stat_head'] and model.stat_head is not None:
        parts['stat'] = (model.predict_stats(prefix).float() - y_stats.float()).abs().mean()
        total = total + loss_cfg['stat_head'] * parts['stat']
    if loss_cfg['align'] and out.signature is not None:
        mapped = model.align(out.signature)
        parts['align'] = (1 - F.cosine_similarity(mapped.float(), pooled_command.detach().float(), dim=-1)).mean()
        total = total + loss_cfg['align'] * parts['align']
    return total, {k: float(v) for k, v in parts.items()}


def one_step_estimate_tokens(x_t, sigma, velocity):
    return x_t - sigma.view(-1, 1, 1).to(x_t.dtype) * velocity
