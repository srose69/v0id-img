"""The anchors of a picture (training/imganchor.py) and the weight they put on the flow loss (training/imgloss.py)."""
import json

import numpy as np
import pytest
import torch
import yaml

from model import train_section
from training import imganchor as A
from training import imgloss as L
from training import imgtrain
from training.imgloss import srgb_to_lab
from .conftest import ROOT
from .test_img_loss import GRID, LOSS, setup
from .test_img_train import CONFIG, run  # noqa: F401  (the fixture)

STEP = 16


def squares(h=288, w=512, seed=0, count=6):
    """A dark picture with a bright rectangle in each of ``count`` cells of a grid of 3 columns: [3, h, w] in [0, 1] and their corners (x, y)."""
    g = np.random.default_rng(seed)
    image = np.full((3, h, w), 0.08, np.float32)
    corners, rows, cell_w = [], -(-count // 3), w // 3
    for i in range(count):
        cx, cy = (i % 3) * cell_w, (i // 3) * (h // rows)
        x0, y0 = cx + int(g.integers(24, 40)), cy + int(g.integers(24, 36))
        x1, y1 = x0 + int(g.integers(50, cell_w - 80)), y0 + int(g.integers(40, h // rows - 70))
        image[:, y0:y1, x0:x1] = g.uniform(0.5, 0.95, 3)[:, None, None]
        corners += [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    return torch.from_numpy(image), np.array(corners)


def anchors_of(image, **kwargs):
    picked, x, y, score = A.extract(image[None], **kwargs)
    return torch.stack([x[0][picked[0]], y[0][picked[0]]], 1).numpy(), score


def test_a_flat_picture_and_a_flat_one_with_noise_have_no_anchors():
    flat = torch.full((3, 144, 256), 0.4)
    assert len(A.matrix(flat)) == 0
    g = torch.Generator().manual_seed(0)
    ripple = flat + (torch.rand(3, 144, 256, generator=g) - 0.5) * (2 / 255)            # the noise of one level of 8 bits
    assert len(A.matrix(ripple)) == 0


def test_anchors_sit_at_the_corners_and_not_along_a_plain_edge():
    image, corners = squares()
    points, _ = anchors_of(image)
    distance = np.sqrt(((corners[:, None, :] - points[None]) ** 2).sum(-1))
    assert (distance.min(1) <= 4).mean() > 0.95                                         # a corner has an anchor within 4 pixels
    assert len(points) < 6 * 4 * 6                                                       # a compact set: a few for a corner, nothing for the length of a side
    assert (distance.min(0) <= 12).mean() > 0.95                                         # and an anchor is at a corner, not in the middle of a side


def test_the_anchors_cover_98_percent_of_the_weight_of_the_candidates_within_the_radius():
    image, _ = squares(seed=3, count=6)
    image = image + 0.03 * torch.rand(3, 288, 512, generator=torch.Generator().manual_seed(1))
    for radius in (3, 4, 6):
        picked, x, y, score = A.extract(image[None].clamp(0, 1), radius, 0.98)
        best, index = torch.nn.functional.max_pool2d(score[:, None], A.CELL, A.CELL, return_indices=True)
        cutoff = max(float(score.flatten().kthvalue(max(1, int(np.ceil(0.99 * score.numel())))).values) * A.CANDIDATE, A.MINIMUM)
        wy, wx = (index[0, 0] // score.shape[2]).flatten(), (index[0, 0] % score.shape[2]).flatten()
        weight = best[0, 0].flatten().square() * (best[0, 0].flatten() > cutoff)
        points = torch.stack([x[0][picked[0]], y[0][picked[0]]], 1).float()
        distance = torch.cdist(torch.stack([wx, wy], 1).float(), points).min(1).values
        covered = float(weight[distance <= radius].sum() / weight.sum())
        assert covered >= 0.98 - 1e-6


def test_a_batch_gives_what_every_picture_gives_alone():
    images = torch.stack([squares(seed=s)[0] for s in range(3)])
    picked, x, y, score = A.extract(images)
    for i in range(3):
        alone = A.extract(images[i:i + 1])
        assert torch.equal(picked[i], alone[0][0]) and torch.equal(x[i][picked[i]], alone[1][0][alone[0][0]])
        torch.testing.assert_close(score[i], alone[3][0])


def test_the_extraction_is_deterministic():
    image, _ = squares(seed=2)
    assert torch.equal(A.matrix(image), A.matrix(image.clone()))


def test_the_matrix_holds_the_position_and_the_colour_of_the_pixel_of_the_picture():
    image, _ = squares()
    anchors = A.matrix(image)
    assert anchors.shape[1] == 6 and len(anchors) > 0
    x, y = anchors[:, 0].long(), anchors[:, 1].long()
    assert (0 <= x).all() and (x < 512).all() and (0 <= y).all() and (y < 288).all()
    torch.testing.assert_close(anchors[:, 2:5], image[:, y, x].t(), rtol=0, atol=0)
    assert (anchors[:, 5] == 1).all()


def test_the_mass_of_an_anchor_goes_to_the_four_nearest_tokens_by_bilinear_weights():
    rows, cols = 3, 4
    picked = torch.zeros(1, 2, 2, dtype=torch.bool)
    x, y = torch.zeros(1, 2, 2, dtype=torch.long), torch.zeros(1, 2, 2, dtype=torch.long)
    picked[0, 0, 0], x[0, 0, 0], y[0, 0, 0] = True, 23, 23                                  # the pixel whose centre is the centre of token (1, 1): (23.5, 23.5) = (1.5, 1.5) tokens... of 16 px
    picked[0, 1, 1], x[0, 1, 1], y[0, 1, 1] = True, 15, 15                                  # the pixel at the corner of four tokens
    out = A.density(picked, x, y, (rows, cols), STEP).view(rows, cols)
    assert abs(float(out.sum()) - 2) < 1e-5
    assert abs(float(out[0, 0] + out[0, 1] + out[1, 0] + out[1, 1]) - 2) < 1e-5
    centre = A.density(picked[:, :1, :1], torch.full((1, 1, 1), 8), torch.full((1, 1, 1), 8), (rows, cols), STEP).view(rows, cols)      # the pixel 8 is the middle of token 0 (7.5 + 0.5 = 8)
    assert abs(float(centre[0, 0]) - 1) < 1e-5 or float(centre[0, 0]) > 0.9


def test_the_mass_is_kept_at_the_border_of_the_grid():
    picked = torch.ones(1, 1, 1, dtype=torch.bool)
    for (px, py) in ((0, 0), (63, 47), (0, 47), (63, 0)):
        out = A.density(picked, torch.full((1, 1, 1), px), torch.full((1, 1, 1), py), (3, 4), STEP)
        assert abs(float(out.sum()) - 1) < 1e-5


def test_the_weights_follow_the_detail_and_are_at_most_one():
    image, _ = squares(seed=1)
    image[:, :, :200] = 0.3                                                                  # the left of the picture is flat
    weight = A.weights(image[None], (18, 32), STEP)
    assert weight.shape == (1, 18 * 32) and float(weight.max()) <= 1.0 and float(weight.min()) >= 0
    grid = weight.view(18, 32)
    assert float(grid[:, :11].sum()) == 0 and float(grid[:, 13:].sum()) > 0
    dense = A.weights(image[None], (18, 32), STEP, per_token=0.5)
    assert float(dense.sum()) > float(weight.sum()) and float(dense.max()) == 1.0            # the fewer anchors saturate a token, the heavier it is


def test_a_picture_that_is_not_the_grid_is_named():
    with pytest.raises(ValueError, match='is not the grid'):
        A.weights(torch.zeros(1, 3, 64, 64), (3, 4), STEP)


# ------------------------------------------------------------------------------------------------------------------ the loss
def test_the_weighted_loss_is_the_plain_one_with_the_error_of_every_token_multiplied_and_its_gradient_too():
    g = torch.Generator().manual_seed(0)
    v = torch.randn(2, 12, 8, generator=g, requires_grad=True)
    target = torch.randn(2, 12, 8, generator=g)
    weight = 1 + 3 * torch.rand(2, 12, generator=g)
    plain, weighted = L.flow_losses([(1, v), (2, v * 0.5)], target, weight)
    expected = sum(ro / 3 * ((x - target).square().mean(-1) * weight).mean() for ro, x in ((1, v), (2, v * 0.5)))
    torch.testing.assert_close(weighted, expected)
    torch.testing.assert_close(plain, L.flow_loss([(1, v), (2, v * 0.5)], target))
    gradient, = torch.autograd.grad(L.flow_losses([(1, v)], target, weight)[1], v)
    reference, = torch.autograd.grad(L.flow_losses([(1, v)], target)[0], v)
    torch.testing.assert_close(gradient, reference * weight[..., None])                      # the weight of a token scales its gradient: nothing else changes
    same = L.flow_losses([(1, v)], target)
    assert same[0] is same[1]


def anchor_loss(weight, **kw):
    sigma = [0.3, 0.7]
    codec, velocity, x_t, target, sigma, y_image = setup(sigma)
    cfg = dict(LOSS, anchor={'weight': weight, 'per_token': 4.0, 'radius': 4, 'coverage': 0.98})
    out = type('Out', (), {'velocities': [(1, velocity)], 'signature': None})()
    total, terms = L.compute_losses(None, codec, out, x_t, sigma, target, GRID, None, None, y_image, None, cfg, torch.Generator().manual_seed(5))
    return total, terms, velocity


def test_the_log_keeps_the_plain_flow_loss_and_adds_what_the_weight_adds():
    total0, terms0, _ = anchor_loss(0.0)
    total, terms, _ = anchor_loss(3.0)
    assert 'anchor' not in terms0 and terms['anchor'] > 0
    assert abs(terms['fm'] - terms0['fm']) < 1e-7                                            # what the validation and the best checkpoint follow does not move
    assert abs(float(total) - (float(total0) + terms['anchor'])) < 1e-5


def test_the_weight_of_the_anchors_makes_no_map_the_size_of_the_latents():
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    b, n, c = 4, 2304, 128
    v = torch.randn(b, n, c, device='cuda', requires_grad=True)
    target, weight = torch.randn(b, n, c, device='cuda'), 1 + torch.rand(b, n, device='cuda')
    peaks = []
    for w in (None, weight):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        loss = L.flow_losses([(1, v)], target, w)[1]
        loss.backward()
        peaks.append(torch.cuda.max_memory_allocated() - base)
        v.grad = None
    assert peaks[1] - peaks[0] < 4 * b * n * 4 * 4                                           # a few [B, N] maps and not a [B, N, C] one (4.5 MB here)


# ------------------------------------------------------------------------------------------------------------------ the terms on a decoded window
def window_case(shift=0, cast=0.0, flat=False, grad=False):
    """The terms of a window of 256 x 256 pixels of a target with squares: the prediction is the target itself, moved ``shift`` pixels to the right, with a colour ``cast``, or flat grey."""
    image, _ = squares(seed=4, count=6)
    target = image[None]
    targets = A.analyse(target)
    y0, x0, h, w = 16, 128, 256, 256
    pred = torch.full((1, 3, h, w), 0.5) if flat else target[:, :, y0:y0 + h, x0 - shift:x0 - shift + w].clone()
    pred = (pred + cast).clamp(0, 1).requires_grad_(grad)
    window = target[:, :, y0:y0 + h, x0:x0 + w]
    terms = A.window_terms(pred, srgb_to_lab(pred), srgb_to_lab(window), targets, (y0, x0), 16, target_window=window)
    return pred, [float(t) for t in terms] if not grad else terms


def test_the_prediction_that_is_the_target_has_no_colour_displacement_or_level_error():
    _, terms = window_case()
    assert terms == [0.0, 0.0, 0.0] or max(abs(t) for t in terms) < 1e-6


def test_the_displacement_grows_with_how_far_the_detail_is_moved_and_the_colour_does_not_see_it_as_much():
    shifted = {s: window_case(shift=s)[1] for s in (4, 12, 24)}
    assert 0 < shifted[4][1] < shifted[12][1] < shifted[24][1]
    assert all(shifted[s][2] < 0.02 for s in shifted)                                       # the same detail, moved: the level of the score is about the same
    assert shifted[24][0] > shifted[4][0] > 0                                               # the colour at the anchors is wrong where the detail has moved off them


def test_a_colour_cast_is_in_the_colour_term_in_proportion_and_a_flat_prediction_is_in_the_level():
    weak, strong = window_case(cast=0.05)[1], window_case(cast=0.15)[1]
    assert 0 < weak[0] < strong[0] and strong[0] / weak[0] > 2
    assert weak[1] < 1e-3 and weak[2] < 1e-3                                                # the score does not see a cast of the whole picture
    flat = window_case(flat=True)[1]
    assert flat[0] > strong[0] and flat[2] > 0.005 and flat[2] > 5 * window_case(shift=12)[1][2]                # a picture without detail where the target has it: the level says so


def test_the_gradient_of_the_terms_reaches_the_prediction_and_a_step_against_it_brings_the_detail_back():
    pred, terms = window_case(shift=12, grad=True)
    total = sum(terms)
    total.backward()
    assert torch.isfinite(pred.grad).all() and float(pred.grad.abs().sum()) > 0
    stepped = (pred.detach() - 0.05 * pred.grad / pred.grad.abs().max()).clamp(0, 1)
    image, _ = squares(seed=4, count=6)
    window = image[None][:, :, 16:272, 128:384]
    after = A.window_terms(stepped, srgb_to_lab(stepped), srgb_to_lab(window), A.analyse(image[None]), (16, 128), 16, target_window=window)
    assert float(sum(after)) < float(total)


def test_the_smooth_score_is_there_up_to_the_border_and_its_gradient_is_not_cut_by_the_clip_or_sent_to_one_shift():
    noise = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    hard, norms = A._score(noise)
    smooth = A._score(noise, norms, smooth=True)[0]
    assert smooth.shape == hard.shape
    assert float(hard[:, :3].abs().max()) == 0 and float(smooth[:, :3].mean()) > 0 and float(smooth[:, :, -3:].mean()) > 0         # the hard score is 0 at the border, the smooth one is there
    strong = torch.full((1, 3, 96, 96), 0.25)
    strong[:, :, ::2, ::2] = 0.75                                                                      # a score far over the clip on the scale of a target with a fifth of the contrast
    weak = torch.full((1, 3, 96, 96), 0.45)
    weak[:, :, ::2, ::2] = 0.55
    scale = A.analyse(F_pad(weak)).norms
    grads = {}
    for name, smoothly in (('hard', False), ('smooth', True)):
        x = strong.clone().requires_grad_()
        A._score(x, scale, smooth=smoothly)[0][:, 30:66, 30:66].sum().backward()
        grads[name] = float(x.grad.abs().sum())
    assert grads['hard'] == 0 and grads['smooth'] > 0                                                  # the clip cuts the gradient of the hard one, the tanh does not
    base = torch.zeros(1, 3, 64, 64)
    base[:, :, 20:40, 20:40] = 0.8
    x = base.clone().requires_grad_()
    A._score(x, A.analyse(F_pad(base)).norms, smooth=True)[0][:, 28:36, 28:36].sum().backward()
    y = base.clone().requires_grad_()
    A._score(y, A.analyse(F_pad(base)).norms)[0][:, 28:36, 28:36].sum().backward()
    assert int((x.grad != 0).sum()) >= int((y.grad != 0).sum())                                        # the soft minimum sends gradient to more pixels than the one shift that is the least


def F_pad(image):
    """A picture of at least 64 x 64 for ``analyse`` (it needs a margin): the picture on a flat frame."""
    b, c, h, w = image.shape
    frame = torch.full((b, c, max(h, 64) + 64, max(w, 64) + 64), float(image.mean()))
    frame[:, :, 32:32 + h, 32:32 + w] = image
    return frame


def test_the_position_term_has_anchors_up_to_twice_the_tolerance_from_the_border_of_the_window():
    image = torch.full((3, 288, 512), 0.1)
    image[:, 80:140, 170:230] = 0.9                                                                    # a square whose left side is 42 pixels from the left border of the window below
    target = image[None]
    targets = A.analyse(target)
    window = target[:, :, 16:272, 128:384]
    pred = target[:, :, 16:272, 116:372].clone()                                                       # the same, 12 pixels to the right
    near = A.window_terms(pred, srgb_to_lab(pred), srgb_to_lab(window), targets, (16, 128), 16, target_window=window)
    assert float(near[1]) > 0 and float(near[2]) >= 0                                                 # the corners of the square are 42 > 32 pixels from the border: they have a position term


def test_the_score_of_a_prediction_has_the_same_gradient_with_and_without_the_checkpoint():
    image, _ = squares(seed=5, count=6)
    norms = A.analyse(image[None]).norms
    base = (image[None, :, 16:272, 128:384] * 0.9 + 0.03).clone()
    a, b = base.clone().requires_grad_(), base.clone().requires_grad_()
    (A.prediction_score(a, norms) ** 2).sum().backward()
    (A._score(b, norms, smooth=True)[0] ** 2).sum().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-8)
    assert float(a.grad.abs().sum()) > 0


def test_the_loss_takes_the_two_terms_with_their_coefficients_and_costs_nothing_when_they_are_off():
    sigma = [0.3, 0.7]
    codec, velocity, x_t, target, sigma, y_image = setup(sigma)
    out = type('Out', (), {'velocities': [(1, velocity)], 'signature': None})()

    def run(**coefficients):
        cfg = dict(LOSS, anchor={'weight': 0.0, 'color': 0.0, 'position': 0.0, 'per_token': 6.0, 'radius': 4, 'coverage': 0.98, 'tolerance': 16.0, **coefficients})
        return L.compute_losses(None, codec, out, x_t, sigma, target, GRID, None, None, y_image, None, cfg, torch.Generator().manual_seed(5))
    base_total, base_terms = run()
    assert not any(k.startswith('anchor') for k in base_terms)
    total, terms = run(color=2.0)
    assert terms['anchor_color'] > 0 and terms['anchor_pos'] == 0 == terms['anchor_level']
    assert abs(float(total) - (float(base_total) + 2.0 * terms['anchor_color'])) < 1e-5
    assert abs(terms['fm'] - base_terms['fm']) < 1e-7 and abs(terms['color'] - base_terms['color']) < 1e-7        # the other terms are what they were


def test_the_window_terms_hold_a_few_megabytes_and_not_the_shifts_of_the_score():
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    image, _ = squares(seed=4, count=6)
    targets = A.analyse(image[None].repeat(2, 1, 1, 1).cuda())
    window = image[None, :, 16:272, 128:384].repeat(2, 1, 1, 1).cuda()
    pred = (window * 0.9).requires_grad_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    sum(A.window_terms(pred, srgb_to_lab(pred), srgb_to_lab(window), targets, (16, 128), 16, target_window=window)).sum().backward()
    assert (torch.cuda.max_memory_allocated() - base) < 120 * 2 ** 20


# ------------------------------------------------------------------------------------------------------------------ the config and a run
def test_the_anchor_loss_is_off_by_default_and_its_keys_are_checked():
    assert train_section(str(ROOT / 'configs/v0id-img-test.yaml'))['loss']['anchor']['weight'] == 0.0
    for key, value in (('weight', -1.0), ('per_token', 0.0), ('radius', 0), ('radius', 2.5), ('coverage', 0.0), ('coverage', 1.5)):
        data = yaml.safe_load(open(CONFIG))
        data['train'].setdefault('loss', {})['anchor'] = {key: value}
        with pytest.raises(ValueError, match='train.loss.anchor'):
            train_section(data)
    with pytest.raises(ValueError, match='unknown keys'):
        train_section({'train': {'loss': {'anchor': {'strength': 1.0}}}})


def test_the_flag_sets_the_weight_over_the_yaml_and_leaves_the_rest_of_the_loss():
    base = ['--config', CONFIG, '--dataset', 'd', '--tokenizer', 't']
    off = imgtrain.settings(imgtrain.parse_args(base))['loss']
    on = imgtrain.settings(imgtrain.parse_args(base + ['--anchor-weight', '1.5', '--anchor-color', '0.5', '--anchor-position', '0.25']))['loss']
    assert off['anchor']['weight'] == 0.0 and on['anchor'] == dict(off['anchor'], weight=1.5, color=0.5, position=0.25)
    assert {k: v for k, v in on.items() if k != 'anchor'} == {k: v for k, v in off.items() if k != 'anchor'}
    with pytest.raises(SystemExit):
        imgtrain.parse_args(base + ['--anchor-weight', '-1'])


def test_training_with_the_anchor_weight_runs_and_logs_its_term(run, tmp_path):  # noqa: F811
    data = yaml.safe_load(open(CONFIG))
    data['train'].setdefault('loss', {})['anchor'] = {'weight': 2.0, 'color': 1.0, 'position': 1.0}
    path = tmp_path / 'anchor.yaml'
    path.write_text(yaml.safe_dump(data))
    imgtrain.main(['--config', str(path), '--dataset', str(run['dataset']), '--tokenizer', str(run['tok']), '--out', str(tmp_path / 'run'), '--device', 'cpu',
                   '--steps', '4', '--warmup', '1', '--eval-every', '4', '--log-every', '2', '--batch-size', '2', '--seed', '3'])
    lines = [json.loads(l) for l in (tmp_path / 'run' / 'history.jsonl').read_text().splitlines()]
    trains = [l for l in lines if l['event'] == 'train']
    assert lines[-1]['event'] == 'finished' and trains and all(np.isfinite(l['loss']) and l['terms']['anchor'] >= 0 for l in trains)
    assert {'anchor', 'anchor_color', 'anchor_pos', 'anchor_level'} <= set([l for l in lines if l['event'] == 'validation'][-1]['validation'])
    assert any('anchor_color' in l['terms'] for l in trains) and all(l['terms'].get('anchor_color', 0) >= 0 for l in trains)         # a step with no sample at a small noise has no colour terms
