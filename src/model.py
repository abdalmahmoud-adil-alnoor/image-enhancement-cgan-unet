"""Enhancement models that run in plain NumPy.

Two enhancers are provided:

1. ``PatchEnhancer`` is the learned model used for the reported results.
   It learns, by ridge regression on paired synthetic images, how to map
   a local patch of a degraded image to the clean center pixel. The patch
   gives it spatial context, so one linear model can brighten, remove the
   color cast, denoise and partly undo blur at the same time. This is a
   deliberately small and honest stand in for the conditional generator:
   it is trained on the same paired data a CGAN would consume, but it is
   not a neural network and its numbers must not be read as CGAN results.

2. ``classical_enhance`` is a hand tuned baseline with a light denoise,
   gray world white balance, gamma correction, percentile contrast
   stretch and mild unsharp masking. It needs no training and shows
   what classical processing alone can recover.
"""

from __future__ import annotations

import numpy as np

from .data import box_blur


def patch_features(img: np.ndarray, patch_size: int = 7) -> np.ndarray:
    """Feature matrix with one row per pixel of an H by W by 3 image.

    Each row holds the flattened RGB patch around the pixel, the square
    root and square of the center pixel (which help invert the gamma
    darkening), and a constant bias term.
    """
    if patch_size % 2 == 0:
        raise ValueError("patch_size must be odd")
    radius = patch_size // 2
    h, w = img.shape[:2]
    padded = np.pad(img, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    columns = [
        padded[i : i + h, j : j + w].reshape(-1, 3)
        for i in range(patch_size)
        for j in range(patch_size)
    ]
    center = img.reshape(-1, 3)
    extra = np.hstack(
        [np.sqrt(np.clip(center, 0.0, 1.0)), center**2, np.ones((len(center), 1))]
    )
    return np.hstack(columns + [extra])


class PatchEnhancer:
    """Ridge regression from degraded patches to clean pixels."""

    def __init__(self, patch_size: int = 7, ridge: float = 10.0):
        self.patch_size = patch_size
        self.ridge = ridge
        self.weights: np.ndarray | None = None

    @property
    def feature_count(self) -> int:
        return self.patch_size * self.patch_size * 3 + 7

    def fit(self, degraded: np.ndarray, clean: np.ndarray) -> "PatchEnhancer":
        """Train on paired batches by accumulating the normal equations."""
        if degraded.shape != clean.shape:
            raise ValueError(f"shape mismatch: {degraded.shape} vs {clean.shape}")
        dim = self.feature_count
        xtx = np.zeros((dim, dim))
        xty = np.zeros((dim, 3))
        for deg, target in zip(degraded, clean):
            features = patch_features(deg, self.patch_size)
            xtx += features.T @ features
            xty += features.T @ target.reshape(-1, 3)
        self.weights = np.linalg.solve(xtx + self.ridge * np.eye(dim), xty)
        return self

    def predict_one(self, img: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("model is not trained yet; call fit or load first")
        features = patch_features(img, self.patch_size)
        restored = features @ self.weights
        return np.clip(restored.reshape(img.shape), 0.0, 1.0)

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Enhance a batch of images, or a single H by W by 3 image."""
        images = np.asarray(images, dtype=float)
        if images.ndim == 3:
            return self.predict_one(images)
        return np.stack([self.predict_one(img) for img in images])

    def save(self, path: str) -> None:
        if self.weights is None:
            raise RuntimeError("nothing to save; train the model first")
        np.savez(path, weights=self.weights, patch_size=self.patch_size, ridge=self.ridge)

    @classmethod
    def load(cls, path: str) -> "PatchEnhancer":
        data = np.load(path)
        model = cls(patch_size=int(data["patch_size"]), ridge=float(data["ridge"]))
        model.weights = data["weights"]
        return model


def classical_enhance_one(img: np.ndarray) -> np.ndarray:
    """Hand tuned enhancement of one image: denoise, balance, gamma, stretch."""
    # Light denoise first so later steps do not amplify sensor noise.
    out = box_blur(np.clip(np.asarray(img, dtype=float), 0.0, 1.0))
    # Gray world white balance.
    means = out.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = np.clip(gray / np.maximum(means, 1e-6), 0.7, 1.5)
    out = np.clip(out * gains, 0.0, 1.0)
    # Gamma lift for the low light darkening.
    out = np.power(out, 0.62)
    # Percentile contrast stretch per channel.
    for channel in range(3):
        low, high = np.percentile(out[..., channel], [2.0, 98.0])
        if high > low:
            out[..., channel] = np.clip((out[..., channel] - low) / (high - low), 0.0, 1.0)
    # Mild unsharp masking to counter the blur.
    out = np.clip(out + 0.3 * (out - box_blur(out)), 0.0, 1.0)
    return out


def classical_enhance(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images, dtype=float)
    if images.ndim == 3:
        return classical_enhance_one(images)
    return np.stack([classical_enhance_one(img) for img in images])
