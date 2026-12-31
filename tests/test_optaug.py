"""Checks of the augmentation that need no dataset. Run from the repository root: python -m pytest -q tests"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'ablations'))
from utils import optaug as O  # noqa: E402

BOXES = np.array([[60, 60, 120, 130], [100, 100, 180, 170], [300, 200, 330, 228], [400, 400, 404, 404], [0, 500, 40, 540]], float)


def image(seed=0):
    g = np.random.default_rng(seed).normal(170, 4, (640, 640))
    for x1, y1, x2, y2 in BOXES.astype(int):
        g[y1:y2, x1:x2] -= 60
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, 2)


@pytest.mark.parametrize('profile', ['optics', 'ring', 'fill'])
def test_full_blend_returns_the_input(profile):
    im = image()
    assert np.array_equal(O.bubble(im, BOXES, np.random.default_rng(1), alpha=1.0, profile=profile), im)


def test_pixels_far_from_boxes_do_not_change():
    im = image(); out = O.bubble(im, BOXES, np.random.default_rng(1), profile='fill')
    far = np.ones((640, 640), bool)
    for x1, y1, x2, y2 in BOXES.astype(int):
        far[max(y1 - 4, 0):y2 + 5, max(x1 - 4, 0):x2 + 5] = False
    assert np.array_equal(out[far], im[far]) and not np.array_equal(out, im)


def test_small_and_border_boxes_are_not_rendered():
    im = image()
    assert np.array_equal(O.bubble(im, BOXES[3:], np.random.default_rng(1), profile='fill'), im)


def test_flat_profile_is_dark():
    im = image(); out = O.bubble(im, BOXES[2:3], np.random.default_rng(1), alpha=0.0, profile='fill')
    assert out[214, 315, 0] < 0.55 * 170  # rim level is sampled from U(0.03, 0.5) times the backlight


@pytest.mark.parametrize('mode', ['', 'generic', 'bubble', 'ring', 'fill', 'mix', 'physaug', 'pasta', 'fillonly', 'oamix', 'fill_notrace', 'fill_black', 'fill_rect', 'fill_wide', 'fill_all'])
def test_modes_keep_shape_and_boxes(mode, monkeypatch):
    monkeypatch.setenv('OPTAUG', mode); monkeypatch.setattr(O, '_RNG', None)
    b = BOXES.copy()
    for _ in range(4):
        out = O.apply(image(), b)
        assert out.shape == (640, 640, 3) and out.dtype == np.uint8
    assert np.array_equal(b, BOXES)


@pytest.mark.parametrize('name', ['optaug_pilot', 'optaug_2a109ab5e81b1d88', 'optaug_b903b21077989e02', 'optaug_0b70f42b9a0d8c96', 'optaug_e95fc32afe369ce2', 'optaug_1c3bbc6c29561d95'])
def test_same_output_as_the_frozen_versions(name):
    """The core profile and the generic stage must equal those of the pilot and of every later study."""
    s = importlib.util.spec_from_file_location(name, ROOT / f'ablations/frozen/{name}.py'); old = importlib.util.module_from_spec(s); s.loader.exec_module(old)
    for i in range(5):
        for m in ('bubble', 'generic'):
            a, b = [getattr(M, m) for M in (old, O)]; x = (image(i), BOXES) if m == 'bubble' else (image(i),)
            assert np.array_equal(a(*x, np.random.default_rng(i)), b(*x, np.random.default_rng(i)))


def test_versions_of_the_flat_profile():
    im = image(); f = lambda **k: O.bubble(im, BOXES[2:3], np.random.default_rng(1), profile='fill', **k)
    assert np.array_equal(f(), f(keep=1.0, rim=(0.03, 0.5)))
    assert f(**O.VARIANTS['fill_black'])[214, 315, 0] == 0
    assert f(**O.VARIANTS['fill_rect'])[203, 303, 0] < 0.8 * f()[203, 303, 0]  # near a corner of the box


def test_ap_of_perfect_and_half_recall():
    import evalcore as E
    assert E.compute_ap_coco(np.array([.5, 1.]), np.array([1., 1.]))[0] == 1.0
    assert abs(E.compute_ap_coco(np.array([.5]), np.array([1.]))[0] - 51 / 101) < 1e-12


def test_setup_c_rule_and_ignore_mask():
    cv2 = pytest.importorskip('cv2'); import bubblebench_eval as C
    c = lambda m, t, b: C.label({'mean': m, 'ci95_t': t, 'ci95_boot_seed_x_block': b})
    assert c(2, [1, 3], [.1, 4]) == 'supported' and c(.5, [.1, .9], [.1, .9]) == 'positive, below 1.0'
    assert c(2, [1, 3], [-.1, 4]) == 'inconclusive' and c(-2, [-3, -1], [-4, -.1]) == 'reversed'
    mask = np.zeros((20, 20), np.uint8); mask[:10, :10] = 1
    assert np.allclose(C.cover(np.array([[0, 0, 10, 10], [5, 5, 15, 15], [10, 10, 20, 20.]]), cv2.integral(mask)), [1, .25, 0])
