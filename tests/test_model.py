import numpy as np
import pytest

from src.architecture import describe_architecture, torch_available
from src.data import make_dataset
from src.metrics import evaluate_batch, psnr
from src.model import PatchEnhancer, classical_enhance, patch_features


@pytest.fixture(scope="module")
def small_data():
    train_clean, train_degraded = make_dataset(40, seed_start=1000, noise_seed=7)
    test_clean, test_degraded = make_dataset(12, seed_start=5000, noise_seed=99)
    return train_clean, train_degraded, test_clean, test_degraded


def test_patch_features_shape():
    features = patch_features(np.zeros((10, 12, 3)), patch_size=5)
    assert features.shape == (120, 5 * 5 * 3 + 7)


def test_patch_size_must_be_odd():
    with pytest.raises(ValueError):
        patch_features(np.zeros((8, 8, 3)), patch_size=4)


def test_learned_model_improves_psnr(small_data):
    train_clean, train_degraded, test_clean, test_degraded = small_data
    model = PatchEnhancer(patch_size=5).fit(train_degraded, train_clean)
    before = evaluate_batch(test_degraded, test_clean)["psnr"]
    after = evaluate_batch(model.predict(test_degraded), test_clean)["psnr"]
    assert after > before + 3.0


def test_prediction_shape_and_range(small_data):
    train_clean, train_degraded, _, test_degraded = small_data
    model = PatchEnhancer(patch_size=5).fit(train_degraded, train_clean)
    single = model.predict(test_degraded[0])
    assert single.shape == test_degraded[0].shape
    assert single.min() >= 0.0 and single.max() <= 1.0


def test_untrained_model_raises():
    with pytest.raises(RuntimeError):
        PatchEnhancer().predict(np.zeros((8, 8, 3)))


def test_save_and_load_round_trip(small_data, tmp_path):
    train_clean, train_degraded, _, test_degraded = small_data
    model = PatchEnhancer(patch_size=5).fit(train_degraded, train_clean)
    path = tmp_path / "weights.npz"
    model.save(str(path))
    loaded = PatchEnhancer.load(str(path))
    assert np.allclose(model.predict(test_degraded[0]), loaded.predict(test_degraded[0]))


def test_classical_baseline_brightens(small_data):
    _, _, test_clean, test_degraded = small_data
    enhanced = classical_enhance(test_degraded)
    assert enhanced.shape == test_degraded.shape
    assert enhanced.mean() > test_degraded.mean()
    assert psnr(enhanced[0], test_clean[0]) > 0.0


def test_architecture_spec_is_complete():
    spec = describe_architecture()
    assert spec["generator"]["kind"].startswith("U-Net")
    assert spec["discriminator"]["input_channels"] == 6
    assert isinstance(torch_available(), bool)
