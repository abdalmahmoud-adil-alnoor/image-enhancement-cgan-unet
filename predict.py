"""Enhance one image file with the trained patch model.

Usage:
    python predict.py input.png output.png

If the trained weights are missing, a small model is trained first on
synthetic scenes so the script still works on a fresh checkout. Note the
model was trained on synthetic degraded scenes, so treat results on real
photographs as a demonstration rather than a production enhancer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import make_dataset
from src.model import PatchEnhancer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "patch-model.npz"


def load_or_train() -> PatchEnhancer:
    if WEIGHTS.exists():
        return PatchEnhancer.load(str(WEIGHTS))
    print("No trained weights found, training a small model on synthetic scenes...")
    clean, degraded = make_dataset(80, seed_start=1000, noise_seed=7)
    model = PatchEnhancer(patch_size=7, ridge=10.0).fit(degraded, clean)
    WEIGHTS.parent.mkdir(exist_ok=True)
    model.save(str(WEIGHTS))
    return model


def enhance_file(input_path: str, output_path: str) -> str:
    model = load_or_train()
    image = Image.open(input_path).convert("RGB")
    array = np.asarray(image, dtype=float) / 255.0
    enhanced = model.predict(array)
    result = Image.fromarray((np.clip(enhanced, 0.0, 1.0) * 255).astype(np.uint8))
    result.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="path to the degraded image")
    parser.add_argument("output", help="path for the enhanced image")
    args = parser.parse_args()
    saved = enhance_file(args.input, args.output)
    print(f"Enhanced image saved to {saved}")
