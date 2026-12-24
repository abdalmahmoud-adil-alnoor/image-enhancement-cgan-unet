"""Figures for the enhancement demo, saved as PNG files."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .metrics import psnr


def save_before_after_grid(clean, degraded, classical, learned, path, rows=4):
    """Grid with one scene per row: clean, degraded, classical, learned."""
    fig, axes = plt.subplots(rows, 4, figsize=(10, 2.6 * rows))
    titles = ["Clean (synthetic)", "Degraded input", "Classical baseline", "Learned patch model"]
    for row in range(rows):
        panels = [clean[row], degraded[row], classical[row], learned[row]]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(np.clip(panel, 0.0, 1.0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
            if col > 0:
                ax.set_xlabel(f"PSNR {psnr(panel, clean[row]):.1f} dB", fontsize=9)
    fig.suptitle("Image enhancement on synthetic paired scenes", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_sample_enhancements(clean, degraded, learned, path, rows=3):
    """Larger side by side views: degraded input against enhanced output."""
    fig, axes = plt.subplots(rows, 3, figsize=(10, 3.4 * rows))
    for row in range(rows):
        for col, (panel, title) in enumerate(
            [
                (degraded[row], "Degraded input"),
                (learned[row], "Enhanced output"),
                (clean[row], "Clean target"),
            ]
        ):
            ax = axes[row, col]
            ax.imshow(np.clip(panel, 0.0, 1.0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=12)
            if col < 2:
                ax.set_xlabel(f"PSNR {psnr(panel, clean[row]):.1f} dB", fontsize=10)
    fig.suptitle("Sample enhancements from the learned patch model", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_metrics_chart(results: dict, path):
    """Grouped bars for PSNR, SSIM and MAE across the three conditions."""
    labels = ["Degraded input", "Classical baseline", "Learned patch model"]
    keys = ["degraded", "classical", "learned"]
    colors = ["#8a8d93", "#e0a458", "#2e7d6b"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panels = [
        ("psnr", "PSNR (dB, higher is better)", "{:.2f}"),
        ("ssim", "SSIM (higher is better)", "{:.3f}"),
        ("mae", "MAE (lower is better)", "{:.3f}"),
    ]
    for ax, (metric, title, fmt) in zip(axes, panels):
        values = [results[key][metric] for key in keys]
        bars = ax.bar(labels, values, color=colors)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelrotation=18, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        top = max(values) * 1.18 if max(values) > 0 else 1.0
        ax.set_ylim(0, top)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + top * 0.02,
                fmt.format(value),
                ha="center",
                fontsize=9,
            )
    fig.suptitle("Held out test results on synthetic scenes", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_architecture_diagram(path):
    """Simple diagram of the conditional GAN design defined in code."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, face):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08", facecolor=face, edgecolor="#333333"
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=14, color="#333333")
        )

    box(0.2, 2.4, 1.9, 1.1, "Degraded\nimage\n(condition)", "#dbe7f3")
    box(2.7, 2.4, 2.3, 1.1, "U-Net generator\nencoder, decoder,\nskip connections", "#cfe8dd")
    box(5.6, 2.4, 1.9, 1.1, "Enhanced\nimage", "#dbe7f3")
    box(5.6, 0.5, 1.9, 1.1, "Clean image\n(target)", "#f6e3c5")
    box(8.1, 1.45, 2.5, 1.1, "PatchGAN discriminator\njudges image pairs\npatch by patch", "#f3d9d9")
    arrow(2.1, 2.95, 2.7, 2.95)
    arrow(5.0, 2.95, 5.6, 2.95)
    arrow(7.5, 2.8, 8.1, 2.3)
    arrow(7.5, 1.0, 8.1, 1.7)
    arrow(1.15, 2.4, 1.15, 1.78)
    ax.text(1.3, 1.95, "condition also\nfeeds discriminator", fontsize=8, va="center")
    ax.plot([1.15, 8.1], [1.78, 1.78], color="#333333", linewidth=1)
    ax.set_title(
        "Conditional GAN design defined in src/architecture.py (not trained in this demo)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
