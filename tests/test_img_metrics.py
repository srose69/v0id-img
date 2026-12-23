"""The measurements of a checkpoint: CIEDE2000 on the test data of Sharma et al., SSIM and PSNR, the probe of the routes."""
import numpy as np
import pytest

from model import build_model, load_config
from training import imgmetrics as M
from .conftest import ROOT
from .test_img_model import GRID, make_batch

# (Lab1, Lab2, dE00) from "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations"
SHARMA = [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425), ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
          ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412), ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
          ((50.0, -1.1848, -84.8006), (50.0, 0.0, -82.7485), 1.0000), ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
          ((50.0, 2.5, 0.0), (61.0, -5.0, 29.0), 22.8977), ((50.0, 2.5, 0.0), (56.0, -27.0, -3.0), 31.9030), ((50.0, 2.5, 0.0), (58.0, 24.0, 15.0), 19.4535)]


@pytest.mark.parametrize('first,second,expected', SHARMA)
def test_ciede2000_matches_the_published_pairs(first, second, expected):
    assert M.delta_e00(np.array(first), np.array(second)) == pytest.approx(expected, abs=1e-3)
    assert M.delta_e00(np.array(second), np.array(first)) == pytest.approx(expected, abs=1e-3)           # symmetric


def test_ciede2000_of_equal_colours_is_zero_and_works_on_pictures():
    lab = np.random.default_rng(0).uniform([0, -50, -50], [100, 50, 50], (6, 7, 3))
    assert np.allclose(M.delta_e00(lab, lab), 0)
    assert M.delta_e00(lab, lab + 1).shape == (6, 7)


def test_ssim_and_psnr():
    rng = np.random.default_rng(1)
    image = rng.random((40, 48, 3))
    assert M.ssim(image, image) == pytest.approx(1.0, abs=1e-6) and M.psnr(image, image) == float('inf')
    noisy = np.clip(image + rng.normal(0, 0.1, image.shape), 0, 1)
    assert 0.0 < M.ssim(image, noisy) < 0.99 and M.ssim(image, noisy) > M.ssim(image, rng.random(image.shape)) + 0.5
    assert M.psnr(image, image + 0.1) == pytest.approx(20.0, abs=1e-6)


def test_color_error_counts_what_doing_nothing_scores():
    x = np.full((16, 16, 3), 0.5)
    assert M.color_error(x, x) == (0.0, 0.0)
    assert M.color_error(x, np.clip(x + 0.2, 0, 1))[0] > 5


def test_route_probe_reports_overlap_entropy_and_bank_use():
    cfg = load_config(ROOT / 'configs/v0id-img-test.yaml')
    model = build_model(cfg).eval()
    batch = make_batch(cfg)
    with M.RouteProbe(model) as probe:
        prefix = model.encode_prompt(batch['ids'], batch['stat'])
        model(batch['noisy'], batch['source'], batch['radio'], batch['sigma'], prefix, GRID, slots=batch['slots'])
    report = probe.report()
    # k = 2, min_new = 1: an iteration may keep at most one of the two experts of the previous one
    assert report['mean_overlap'] <= 0.5 + 1e-9
    assert {'block1/iteration1', 'block1/iteration3', 'block2/iteration4'} <= set(report['routes'])             # block 2 runs 4 iterations at inference
    assert all(0 < r['entropy'] <= 1 and 0 < r['max_share'] <= 1 for r in report['routes'].values())
    assert 'overlap_with_previous' not in report['routes']['block1/iteration1'] and 'overlap_with_previous' in report['routes']['block1/iteration2']
    assert 0 < report['bank_use'] <= 1
    assert 'choose' not in vars(model.blocks[0].moe) and 'note' not in vars(model.bank)                       # the probe leaves the model as it was
