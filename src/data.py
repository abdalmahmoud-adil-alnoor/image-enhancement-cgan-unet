"""Synthetic paired image data for the enhancement demo.

The clean images are procedurally drawn outdoor scenes. They are synthetic
by design: this repository does not ship photographs and does not claim
results on any real photo dataset. Each clean scene is paired with a
degraded copy that simulates a poor capture: blur, low light, a cool color
cast, compressed contrast and sensor noise. That pairing mirrors the
conditional image to image setup a CGAN with a U-Net generator is trained
on, where the degraded image is the condition and the clean image is the
target.
"""

from __future__ import annotations

import numpy as np


def make_scene(seed: int, size: int = 64) -> np.ndarray:
    """Draw one clean synthetic outdoor scene as float RGB in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    x = xx / size
    y = yy / size

    top = np.array([rng.uniform(0.15, 0.45), rng.uniform(0.45, 0.75), rng.uniform(0.75, 1.0)])
    bottom = np.array([rng.uniform(0.60, 0.90), rng.uniform(0.75, 0.95), rng.uniform(0.85, 1.0)])
    img = top[None, None, :] * (1.0 - y[..., None]) + bottom[None, None, :] * y[..., None]
    img = np.array(img, dtype=float)

    # Sun or moon disc.
    cx, cy, r = rng.uniform(0.15, 0.85), rng.uniform(0.12, 0.35), rng.uniform(0.07, 0.13)
    disc = (x - cx) ** 2 + (y - cy) ** 2 < r * r
    img[disc] = [1.0, rng.uniform(0.75, 0.90), rng.uniform(0.25, 0.45)]

    # Mountain triangles above the horizon.
    horizon = rng.uniform(0.50, 0.65)
    for _ in range(3):
        peak_x = rng.uniform(0.0, 1.0)
        peak_y = rng.uniform(0.30, 0.50)
        half = rng.uniform(0.25, 0.45)
        tri = (
            (y > peak_y)
            & (y < horizon)
            & (np.abs(x - peak_x) < half * (y - peak_y) / max(horizon - peak_y, 1e-6))
        )
        shade = rng.uniform(0.25, 0.55)
        img[tri] = [
            shade * rng.uniform(0.70, 1.00),
            shade * rng.uniform(0.85, 1.15),
            shade * rng.uniform(1.00, 1.30),
        ]

    # Ground with a gentle brightness ramp.
    ground = np.array([rng.uniform(0.15, 0.35), rng.uniform(0.45, 0.70), rng.uniform(0.15, 0.35)])
    ground_mask = y >= horizon
    img[ground_mask] = ground * (0.85 + 0.30 * (y[ground_mask] - horizon))[..., None]

    # Buildings with lit windows.
    for _ in range(int(rng.integers(2, 6))):
        bx, by = rng.uniform(0.0, 0.90), rng.uniform(0.45, 0.70)
        bw, bh = rng.uniform(0.08, 0.18), rng.uniform(0.15, 0.35)
        block = (x >= bx) & (x < bx + bw) & (y >= by) & (y < by + bh)
        img[block] = [rng.uniform(0.35, 0.85) for _ in range(3)]
        windows = block & ((xx % 6) < 3) & ((yy % 7) < 3)
        img[windows] = [1.0, 0.90, 0.55]

    # Trees: canopy circles with short trunks.
    for _ in range(int(rng.integers(3, 9))):
        cx, cy, r = rng.uniform(0.0, 1.0), rng.uniform(0.62, 0.95), rng.uniform(0.03, 0.07)
        canopy = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        img[canopy] = [rng.uniform(0.05, 0.20), rng.uniform(0.35, 0.60), rng.uniform(0.10, 0.25)]
        trunk = (np.abs(x - cx) < 0.008) & (y > cy) & (y < cy + r * 1.6)
        img[trunk] = [0.35, 0.22, 0.12]

    # Road with a dashed center line.
    road = (y > 0.85) & (np.abs(x - 0.5) < 0.06 + 0.25 * (y - 0.85))
    img[road] = [0.32, 0.32, 0.35]
    dash = (y > 0.85) & (np.abs(x - 0.5) < 0.008) & ((yy % 10) < 5)
    img[dash] = [1.0, 1.0, 1.0]

    return np.clip(img, 0.0, 1.0)


def box_blur(img: np.ndarray) -> np.ndarray:
    """One pass of a 3 by 3 box blur on an H by W by 3 image."""
    padded = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = img.shape[:2]
    total = np.zeros_like(img, dtype=float)
    for i in range(3):
        for j in range(3):
            total += padded[i : i + h, j : j + w]
    return total / 9.0


def degrade(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a poor capture of a clean scene.

    Steps, in order: two blur passes, low light through a gamma curve,
    a cool color cast, contrast compression toward mid gray, then
    Gaussian sensor noise.
    """
    img = box_blur(box_blur(clean))
    img = np.power(np.clip(img, 0.0, 1.0), 1.55) * 0.62
    img = img * np.array([0.82, 0.95, 1.18])
    img = 0.18 + 0.72 * img
    img = img + rng.normal(0.0, 0.035, img.shape)
    return np.clip(img, 0.0, 1.0)


def make_dataset(count: int, seed_start: int, size: int = 64, noise_seed: int = 7):
    """Return paired (clean, degraded) arrays of shape (count, size, size, 3)."""
    clean = np.stack([make_scene(seed_start + i, size=size) for i in range(count)])
    rng = np.random.default_rng(noise_seed)
    degraded = np.stack([degrade(scene, rng) for scene in clean])
    return clean, degraded
