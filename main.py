"""Train the NumPy enhancement model and produce results and figures.

Usage:
    python main.py
    python main.py --train-count 60 --test-count 20

The run builds synthetic paired scenes, trains the learned patch model,
scores the degraded input, a classical baseline and the learned model on
held out scenes, then writes figures to the assets folder, the trained
weights to the models folder and the numbers to results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.data import make_dataset
from src.metrics import evaluate_batch
from src.model import PatchEnhancer, classical_enhance
from src.visualize import (
    save_architecture_diagram,
    save_before_after_grid,
    save_metrics_chart,
    save_sample_enhancements,
)

ROOT = Path(__file__).resolve().parent


def run(train_count: int = 140, test_count: int = 40, patch_size: int = 7) -> dict:
    assets = ROOT / "assets"
    models = ROOT / "models"
    assets.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)

    print(f"Building {train_count} training and {test_count} test synthetic scenes...")
    train_clean, train_degraded = make_dataset(train_count, seed_start=1000, noise_seed=7)
    test_clean, test_degraded = make_dataset(test_count, seed_start=5000, noise_seed=99)

    print(f"Training learned patch model (patch size {patch_size})...")
    start = time.time()
    model = PatchEnhancer(patch_size=patch_size, ridge=10.0)
    model.fit(train_degraded, train_clean)
    train_seconds = time.time() - start
    print(f"Training finished in {train_seconds:.1f} seconds.")

    classical = classical_enhance(test_degraded)
    learned = model.predict(test_degraded)

    results = {
        "data": "synthetic procedural scenes, 64 by 64 RGB, degraded with blur, low light, color cast, contrast compression and noise",
        "train_count": train_count,
        "test_count": test_count,
        "patch_size": patch_size,
        "train_seconds": round(train_seconds, 2),
        "degraded": evaluate_batch(test_degraded, test_clean),
        "classical": evaluate_batch(classical, test_clean),
        "learned": evaluate_batch(learned, test_clean),
    }

    for name in ["degraded", "classical", "learned"]:
        scores = results[name]
        print(
            f"{name:>10}: PSNR {scores['psnr']:.2f} dB | "
            f"SSIM {scores['ssim']:.4f} | MAE {scores['mae']:.4f}"
        )

    save_before_after_grid(
        test_clean, test_degraded, classical, learned, assets / "before-after-grid.png"
    )
    save_sample_enhancements(
        test_clean, test_degraded, learned, assets / "sample-enhancements.png"
    )
    save_metrics_chart(results, assets / "metrics-chart.png")
    save_architecture_diagram(assets / "architecture-diagram.png")
    model.save(str(models / "patch-model.npz"))

    with open(ROOT / "results.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("Wrote assets/before-after-grid.png")
    print("Wrote assets/sample-enhancements.png")
    print("Wrote assets/metrics-chart.png")
    print("Wrote assets/architecture-diagram.png")
    print("Wrote models/patch-model.npz and results.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-count", type=int, default=140)
    parser.add_argument("--test-count", type=int, default=40)
    parser.add_argument("--patch-size", type=int, default=7)
    args = parser.parse_args()
    run(train_count=args.train_count, test_count=args.test_count, patch_size=args.patch_size)
