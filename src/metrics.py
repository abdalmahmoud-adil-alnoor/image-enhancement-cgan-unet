"""Image quality metrics implemented in plain NumPy.

PSNR and MAE are exact. SSIM follows the standard structural similarity
definition with a uniform 7 by 7 window, computed per channel and then
averaged. Images are float arrays in [0, 1] with shape H by W by 3, or
batches with a leading image axis.
"""

from __future__ import annotations

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal to noise ratio in decibels for images in [0, 1]."""
    value = mse(a, b)
    if value == 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / value))


def _box_filter(channel: np.ndarray, window: int = 7) -> np.ndarray:
    radius = window // 2
    padded = np.pad(channel, radius, mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")
    h, w = channel.shape
    total = (
        integral[window : window + h, window : window + w]
        - integral[0:h, window : window + w]
        - integral[window : window + h, 0:w]
        + integral[0:h, 0:w]
    )
    return total / float(window * window)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over channels for one pair of H by W by 3 images."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    c1 = 0.01**2
    c2 = 0.03**2
    scores = []
    for channel in range(a.shape[2]):
        x = a[..., channel]
        y = b[..., channel]
        mu_x = _box_filter(x)
        mu_y = _box_filter(y)
        var_x = np.maximum(_box_filter(x * x) - mu_x**2, 0.0)
        var_y = np.maximum(_box_filter(y * y) - mu_y**2, 0.0)
        cov = _box_filter(x * y) - mu_x * mu_y
        numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
        denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        scores.append(float(np.mean(numerator / denominator)))
    return float(np.mean(scores))


def evaluate_batch(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Average PSNR, SSIM and MAE over a batch of paired images."""
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {target.shape}")
    psnrs = [psnr(p, t) for p, t in zip(prediction, target)]
    ssims = [ssim(p, t) for p, t in zip(prediction, target)]
    maes = [mae(p, t) for p, t in zip(prediction, target)]
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "mae": float(np.mean(maes)),
        "count": int(len(psnrs)),
    }
