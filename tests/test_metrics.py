import numpy as np
import pytest

from src.data import make_scene
from src.metrics import evaluate_batch, mae, psnr, ssim


def test_identical_images_score_perfectly():
    scene = make_scene(11)
    assert psnr(scene, scene) == float("inf")
    assert mae(scene, scene) == 0.0
    assert ssim(scene, scene) == pytest.approx(1.0, abs=1e-6)


def test_metrics_worsen_with_noise():
    scene = make_scene(11)
    rng = np.random.default_rng(3)
    noisy = np.clip(scene + rng.normal(0, 0.1, scene.shape), 0, 1)
    assert psnr(noisy, scene) < 30.0
    assert ssim(noisy, scene) < 1.0
    assert mae(noisy, scene) > 0.0


def test_evaluate_batch_averages():
    batch = np.stack([make_scene(1), make_scene(2)])
    scores = evaluate_batch(batch, batch)
    assert scores["count"] == 2
    assert scores["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert scores["mae"] == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        ssim(np.zeros((8, 8, 3)), np.zeros((9, 9, 3)))
