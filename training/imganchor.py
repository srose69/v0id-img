"""The anchors of a picture: the points that hold its detail (the corners of letters, the eyes, the turns of a contour), and the weight they put on the cells of the token grid.

``A(I)`` is a matrix [K, 6] of ``x, y, R, G, B, alpha`` (pixels, colours in [0, 1]); K follows what the picture has. An anchor is where a window of the picture differs from all of its shifted
copies: the minimum over eight shifts of the mean squared RGB difference (the Moravec measure; along a plain edge one shift is the same, so an edge alone scores low and its ends and turns high),
at three scales, each divided by the 99th percentile of the picture (and not below the contrast of 4 levels of 8 bits: a flat picture with noise has no anchors) and the sum clipped. The score is
cut into cells of 4 x 4 pixels, the best pixel of a cell is a candidate, and anchors are chosen until 98% of the weight of the candidates (the score squared) lies within ``radius`` pixels of one.
The measure takes noise of a few levels for a fine texture (it is not told apart at one scale), and a photograph is what it is meant for.

The weight of the loss on the tokens is the density of the anchors on the token grid: every anchor gives its mass to the four nearest token centres, bilinearly, and the density saturates at
``per_token`` anchors. It is made from the picture of the target, without gradient, in a few kernels over the whole batch on the device of the step (a few MB at 512 x 288), so nothing is stored
with the data and nothing is kept for the backward but a [B, N] map.
"""
import argparse
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

SCALES = ((1, 1), (3, 2), (7, 4))                  # (radius of the window, step of the shifts) in pixels
SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))            # (dy, dx) in steps
CELL = 4                                           # a cell of the candidates is CELL x CELL pixels
CLIP = 4.0                                         # the score of a scale is at most this many times the 99th percentile
FLAT = 3 * (4 / 255) ** 2                          # the mean squared RGB difference of 4 levels of 8 bits in every channel: under it the picture is flat
CANDIDATE = 0.1                                    # a cell is a candidate over this share of the 99th percentile of the score (of a photograph about 2.7: 0.27) ...
MINIMUM = 0.25                                     # ... and over this, so that a picture without detail has none (the ripple of one level of 8 bits scores 0.15)
LEVEL = 0.5                                        # a round takes the candidates over this share of the heaviest one that is left
ROUNDS = 96


def _percentile99(x):
    """x [B, n] -> [B]: the value at 99% of every row."""
    return x.kthvalue(max(1, math.ceil(0.99 * x.shape[1])), dim=1).values


MARGIN = max(radius + 2 * step for radius, step in SCALES)           # the pixels at the border of a picture that a shift reaches over: the score is 0 there (the smooth score continues the picture instead)
SOFTMIN = 0.2                                                        # the temperature of the soft minimum of the smooth score, in the divisors of the scales (the 99th percentile of the target)


def _inside(h, w, margin, device):
    """[h, w] 1 inside the margin of the border, 0 in it."""
    mask = torch.zeros(h, w, device=device)
    mask[margin:h - margin, margin:w - margin] = 1
    return mask


def _score(image, norms=None, smooth=False):
    """image [B, 3, H, W] in [0, 1] -> (the score [B, H, W], the divisors of the scales [B, len(SCALES)]). The score is the sum over the scales of the least change of the window under a
    shift, over the 99th percentile of the picture (``norms``: given, the divisors of another picture, so that a picture is scored on the scale of the one it is compared with), clipped;
    0 at the margins. Differentiable in the picture (the divisors are constants when given).
    ``smooth``: the score that a picture is learned through. The least change is a soft minimum over the eight shifts (the gradient reaches all of them, not the one that is the least), the
    clip is a ``tanh`` (it does not cut the gradient at 4), and the picture is continued by its border pixels before the shifts, so that the score is there up to the border and not 0 in the margin
    of 15 pixels. The same function must be used for the two pictures that are compared."""
    b, _, h, w = image.shape
    if smooth:
        image = F.pad(image, (MARGIN,) * 4, mode='replicate')
        h, w = h + 2 * MARGIN, w + 2 * MARGIN
    score = torch.zeros(b, h, w, device=image.device)
    found = []
    for k, (radius, step) in enumerate(SCALES):
        windows = []
        for sy, sx in SHIFTS:
            dy, dx = sy * step, sx * step
            y0, y1, x0, x1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
            if y1 <= y0 or x1 <= x0:
                return score, torch.ones(b, len(SCALES), device=image.device)
            diff = (image[:, :, y0:y1, x0:x1] - image[:, :, y0 + dy:y1 + dy, x0 + dx:x1 + dx]).square().sum(1, keepdim=True)
            windows.append(F.avg_pool2d(F.pad(diff, (x0, w - x1, y0, h - y1)), 2 * radius + 1, 1, radius)[:, 0])
        if smooth:
            divisor = norms[:, k] if norms is not None else _percentile99(torch.stack(windows).amin(0).detach().flatten(1)).clamp_min(FLAT)
            changes = torch.stack(windows) / divisor[None, :, None, None]
            least = -SOFTMIN * (torch.logsumexp(-changes / SOFTMIN, 0) - math.log(len(SHIFTS)))          # between the least and the mean, never under the least
            found.append(divisor)
            score = score + CLIP * torch.tanh(least.clamp_min(0) / CLIP)
            continue
        least = torch.stack(windows).amin(0) * _inside(h, w, radius + 2 * step, image.device)
        divisor = _percentile99(least.detach().flatten(1)).clamp_min(FLAT) if norms is None else norms[:, k]
        found.append(divisor)
        score = score + (least / divisor[:, None, None]).clamp(0, CLIP)
    if smooth:
        score = score[:, MARGIN:h - MARGIN, MARGIN:w - MARGIN]
    return score, torch.stack(found, 1)


@torch.no_grad()
def score_map(image):
    """image [B, 3, H, W] in [0, 1] -> [B, H, W]: the score of ``_score``."""
    return _score(image)[0]


def smooth_score(image, norms):
    """The score a picture is learned through (``_score`` with ``smooth``), on the scale ``norms`` of the target (``Targets.norms``). For a picture without gradient (the target) it is made without a graph."""
    with torch.set_grad_enabled(torch.is_grad_enabled() and image.requires_grad):
        return _score(image, norms, smooth=True)[0]


def prediction_score(image, norms):
    """``smooth_score`` of a picture that is being learned: differentiable, and the backward runs the score again from the picture instead of keeping the eight shifts of three scales."""
    if torch.is_grad_enabled() and image.requires_grad:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(lambda x: _score(x, norms, smooth=True)[0], image, use_reentrant=False)
    return _score(image, norms, smooth=True)[0]


def _shift(t, dy, dx):
    """t [B, h, w] moved by (dy, dx) cells, zeros come in: out[y, x] = t[y + dy, x + dx]."""
    h, w = t.shape[1:]
    out = torch.zeros_like(t)
    out[:, max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)] = t[:, max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)]
    return out


@torch.no_grad()
def select(score, radius=4, coverage=0.98):
    """score [B, H, W] (H and W multiples of CELL) -> (picked [B, H / CELL, W / CELL] bool, x, y [B, H / CELL, W / CELL] the pixel of the candidate of every cell).
    Every round takes the uncovered candidates that are the best of their neighbourhood of 3 x 3 cells and covers what lies within ``radius`` pixels of them; a picture stops when the covered
    candidates have ``coverage`` of the total weight (the score squared)."""
    b, h, w = score.shape
    best, index = F.max_pool2d(score[:, None], CELL, CELL, return_indices=True)
    best, index = best[:, 0], index[:, 0]
    y, x = index // w, index % w
    cutoff = (_percentile99(score.flatten(1)) * CANDIDATE).clamp_min(MINIMUM)[:, None, None]
    valid = best > cutoff
    weight = best.square() * valid
    total = weight.sum((1, 2))
    rank = torch.arange(weight[0].numel(), device=score.device, dtype=torch.float32).view_as(weight[0]) / weight[0].numel()
    left, picked = valid.clone(), torch.zeros_like(valid)
    reach = -(-radius // CELL)
    for _ in range(ROUNDS):
        active = (total > 0) & ((weight * left).sum((1, 2)) > (1 - coverage) * total)
        if not active.any():
            break
        current = weight * left * active[:, None, None] * (1 + 1e-6 * rank)                 # the rank breaks ties, so that two equal neighbours do not both win
        current = current * (current >= LEVEL * current.amax((1, 2), keepdim=True))          # the heaviest first, a level at a time: the set does not overshoot the coverage by a whole round
        pick = (current > 0) & (current >= F.max_pool2d(current[:, None], 3, 1, 1)[:, 0])
        picked |= pick
        near = torch.zeros_like(valid)
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                other = _shift(pick, dy, dx)
                distance = (x - _shift(x, dy, dx)).square() + (y - _shift(y, dy, dx)).square()
                near |= other & (distance <= radius * radius)
        left &= ~near
    return picked, x, y


class Targets(NamedTuple):
    """What the target pictures of a batch have: the cells of the anchors (``select``), their pixels, the score map and the divisors of its scales (the scale a prediction is scored on)."""
    picked: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    score: torch.Tensor
    norms: torch.Tensor

    def of(self, index):
        """The same for the pictures ``index`` of the batch."""
        return Targets(*(t[index] for t in self))


@torch.no_grad()
def analyse(image, radius=4, coverage=0.98):
    """image [B, 3, H, W] in [0, 1] -> Targets."""
    score, norms = _score(image.float())
    return Targets(*select(score, radius, coverage), score, norms)


@torch.no_grad()
def extract(image, radius=4, coverage=0.98):
    """image [B, 3, H, W] in [0, 1] -> (picked, x, y) of ``select`` and the score map."""
    return analyse(image, radius, coverage)[:4]


@torch.no_grad()
def matrix(image, radius=4, coverage=0.98):
    """image [3, H, W] in [0, 1] -> the anchors A(I) [K, 6] = (x, y, R, G, B, alpha), in raster order of their cells."""
    picked, x, y, _ = extract(image[None].float(), radius, coverage)
    picked, x, y = picked[0], x[0][picked[0]], y[0][picked[0]]
    colour = image[:, y, x].t().float()
    return torch.cat([x[:, None].float(), y[:, None].float(), colour, torch.ones(len(x), 1, device=image.device)], 1)


@torch.no_grad()
def density(picked, x, y, grid, step):
    """The anchors as a mass on the token grid: [B, rows * cols], the sum of a row is the number of its anchors. An anchor at pixel (x, y) gives its mass to the four tokens whose centres
    are nearest, bilinearly (a token is ``step`` pixels wide)."""
    rows, cols = grid
    b = picked.shape[0]
    fy, fx = ((y.float() + 0.5) / step - 0.5).flatten(1), ((x.float() + 0.5) / step - 0.5).flatten(1)
    y0, x0 = fy.floor(), fx.floor()
    ty, tx = fy - y0, fx - x0
    mass = picked.flatten(1).float()
    out = torch.zeros(b, rows * cols, device=picked.device)
    for oy, wy in ((0, 1 - ty), (1, ty)):
        for ox, wx in ((0, 1 - tx), (1, tx)):
            cell = (y0 + oy).clamp(0, rows - 1) * cols + (x0 + ox).clamp(0, cols - 1)
            out.scatter_add_(1, cell.long(), mass * wy * wx)
    return out


@torch.no_grad()
def token_weights(targets, grid, step, per_token=6.0):
    """Targets -> [B, rows * cols] in [0, 1]: the density of the anchors on the tokens over ``per_token``, at most 1. H = grid[0] step, W = grid[1] step."""
    if targets.score.shape[1:] != (grid[0] * step, grid[1] * step):
        raise ValueError(f'a picture of {tuple(targets.score.shape[1:])} pixels is not the grid {tuple(grid)} of tokens of {step} pixels')
    return (density(targets.picked, targets.x, targets.y, grid, step) / per_token).clamp(max=1.0)


@torch.no_grad()
def weights(image, grid, step, per_token=6.0, radius=4, coverage=0.98):
    """image [B, 3, H, W] in [0, 1], the target of the batch, H = grid[0] step, W = grid[1] step -> [B, rows * cols] in [0, 1]: the density of the anchors on the tokens over ``per_token``, at most 1."""
    if image.shape[2] != grid[0] * step or image.shape[3] != grid[1] * step:
        raise ValueError(f'a picture of {tuple(image.shape[2:])} pixels is not the grid {tuple(grid)} of tokens of {step} pixels')
    return token_weights(analyse(image, radius, coverage), grid, step, per_token)


# ------------------------------------------------------------------------------------------------------------------ the terms of the loss on a decoded window
SOFT = 0.5                                         # the temperature of the soft argmax of the score (the score is 0 to 12)
SEARCH_STRIDE = 2                                  # pixels between the points of the window of the search
MAX_ANCHORS = 512                                  # the anchors of a window that get the position term: the highest scores (the work and the memory of it are K x window)


def _argmax(patch, offsets):
    """patch [K, n, n] (the score round K points, the offsets of its rows and columns from the point ``offsets`` [n]) -> where its soft argmax is (dy, dx, in pixels from the point) and the
    score expected there, each [K]: the softmax of the score over the window at the temperature SOFT, so that it is smooth in the picture."""
    chance = (patch / SOFT).flatten(1).softmax(-1).view_as(patch)
    return (chance.sum(2) * offsets).sum(1), (chance.sum(1) * offsets).sum(1), (chance * patch).flatten(1).sum(1)


def window_terms(pred, lab_pred, lab_target, targets, origin, step, per_token=6.0, tolerance=16.0, lab_scale=100.0, colour_on=True, position_on=True, target_window=None):
    """The terms that hold the anchors of the target to the picture that is decoded. pred [A, 3, h, w] in [0, 1] (the decoded window, with its graph), lab_pred and lab_target [A, 3, h, w]
    their Lab (L from 0 to 100, divided by ``lab_scale`` in the error), targets the ``Targets`` of the A pictures, origin (y0, x0): the pixel of the picture where the window
    starts, target_window [A, 3, h, w] the target cut to the window (for the position). A sum over the anchors of the window divided by the capacity of the window (its tokens times
    ``per_token``), not by the number of anchors: a window with more detail weighs more. -> per picture (colour [A], displacement [A], level [A]):
      colour       the Lab error of the prediction at the pixel of an anchor (the mean of its 3 x 3 neighbours), the colour of the anchor being that of the target;
      displacement where the detail is: the smooth score (``_score`` with ``smooth``; the prediction on the scale of the target) of the decoded window and of the target window is searched in a
                   window of +-2 ``tolerance`` pixels round the anchor, its soft argmax is where the picture puts the detail there, and the distance between that of the prediction and that
                   of the target, in tolerances, is a Huber loss (quadratic inside one tolerance, linear outside): zero for the target itself, whatever else is near the anchor;
      level        the score expected at that point in the prediction against that in the target (over 4: a score is at most 12). Without it a flat prediction would have no displacement.
    The position term needs the search window inside the decoded window, so only anchors farther than 2 ``tolerance`` from its border have it (the score itself is there up to the border)."""
    a, _, h, w = pred.shape
    y0, x0 = origin
    capacity = (h // step) * (w // step) * per_token
    search = int(round(2 * tolerance))
    pad = search
    offsets = torch.arange(-search, search + 1, SEARCH_STRIDE, device=pred.device)
    predicted = prediction_score(pred, targets.norms) if position_on else None
    wanted = smooth_score(target_window.detach(), targets.norms) if position_on else None
    near = F.avg_pool2d((lab_pred - lab_target).abs().mean(1, keepdim=True) / lab_scale, 3, 1, 1)[:, 0] if colour_on else None
    colour, displacement, level = [], [], []
    zero = pred.new_zeros(())
    for i in range(a):
        chosen = targets.picked[i]
        ax, ay = targets.x[i][chosen], targets.y[i][chosen]
        inside = (ax >= x0) & (ax < x0 + w) & (ay >= y0) & (ay < y0 + h)
        ax, ay = ax[inside], ay[inside]
        wx, wy = ax - x0, ay - y0
        colour.append(near[i, wy, wx].sum() / capacity if colour_on and len(ax) else zero)
        far = (wx >= pad) & (wx < w - pad) & (wy >= pad) & (wy < h - pad)
        ax, ay, wx, wy = ax[far], ay[far], wx[far], wy[far]
        if not position_on or not len(ax):
            displacement.append(zero)
            level.append(zero)
            continue
        if len(ax) > MAX_ANCHORS:
            keep = targets.score[i][ay, ax].topk(MAX_ANCHORS).indices
            ax, ay, wx, wy = ax[keep], ay[keep], wx[keep], wy[keep]
        with torch.no_grad():
            there = wanted[i][(wy[:, None] + offsets)[:, :, None], (wx[:, None] + offsets)[:, None, :]]                       # the score of the target round every anchor [K, n, n]
            goal_y, goal_x, goal_level = _argmax(there, offsets)
        here = predicted[i][(wy[:, None] + offsets)[:, :, None], (wx[:, None] + offsets)[:, None, :]]                           # and that of the prediction
        moved_y, moved_x, reached = _argmax(here, offsets)
        distance = torch.sqrt((moved_y - goal_y).square() + (moved_x - goal_x).square() + 1e-4) / tolerance
        displacement.append(torch.where(distance < 1, 0.5 * distance.square(), distance - 0.5).sum() / capacity)
        level.append((reached - goal_level).abs().sum() / (CLIP * capacity))
    return torch.stack(colour), torch.stack(displacement), torch.stack(level)


def main(argv=None):
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description='the anchors of a picture: python -m training.imganchor PICTURE [--out DIR]')
    p.add_argument('picture', type=Path)
    p.add_argument('--out', type=Path, help='writes overlay.png (the anchors on the picture) and weights.png (the weight of the loss on the tokens) there')
    p.add_argument('--radius', type=int, default=4)
    p.add_argument('--coverage', type=float, default=0.98)
    p.add_argument('--per-token', type=float, default=6.0)
    p.add_argument('--step', type=int, default=16, help='pixels of a token')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args(argv)
    with Image.open(args.picture) as opened:
        picture = opened.convert('RGB')
    width, height = picture.size[0] // args.step * args.step, picture.size[1] // args.step * args.step
    picture = picture.crop((0, 0, width, height))
    image = torch.from_numpy(np.asarray(picture).copy()).permute(2, 0, 1).float().div(255).to(args.device)
    grid = (height // args.step, width // args.step)
    weights(image[None], grid, args.step, args.per_token, args.radius, args.coverage)                       # warm up
    started = time.perf_counter()
    cell, x, y, _ = extract(image[None], args.radius, args.coverage)
    weight = (density(cell, x, y, grid, args.step) / args.per_token).clamp(max=1.0)
    if image.is_cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    anchors = matrix(image, args.radius, args.coverage)
    print(f'{args.picture.name}: {width}x{height}, {len(anchors)} anchors ({len(anchors) / (grid[0] * grid[1]):.2f} per token), mean weight {float(weight.mean()):.3f}, '
          f'tokens at the cap {float((weight >= 1).float().mean()):.0%}, {seconds * 1000:.1f} ms')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        overlay = picture.copy()
        draw = ImageDraw.Draw(overlay)
        for px, py in anchors[:, :2].cpu().numpy():
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), outline='#00ffff')
        overlay.save(args.out / 'overlay.png')
        tiles = (weight[0].view(grid).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(tiles).resize((width, height), Image.NEAREST).save(args.out / 'weights.png')


if __name__ == '__main__':
    main()
