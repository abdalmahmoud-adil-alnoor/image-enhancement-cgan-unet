import numpy as np

from src.data import degrade, make_dataset, make_scene
from src.metrics import psnr


def test_scene_shape_and_range():
    scene = make_scene(42)
    assert scene.shape == (64, 64, 3)
    assert scene.min() >= 0.0
    assert scene.max() <= 1.0


def test_scene_is_deterministic_per_seed():
    assert np.array_equal(make_scene(7), make_scene(7))
    assert not np.array_equal(make_scene(7), make_scene(8))


def test_degradation_darkens_and_hurts_psnr():
    clean = make_scene(123)
    degraded = degrade(clean, np.random.default_rng(0))
    assert degraded.shape == clean.shape
    assert degraded.mean() < clean.mean()
    assert psnr(degraded, clean) < 25.0


def test_dataset_pairs_match():
    clean, degraded = make_dataset(5, seed_start=2000)
    assert clean.shape == degraded.shape == (5, 64, 64, 3)
