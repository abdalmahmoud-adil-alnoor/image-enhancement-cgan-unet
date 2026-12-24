"""Image enhancement demo: synthetic pairs, NumPy model, CGAN design."""

from .data import degrade, make_dataset, make_scene
from .metrics import evaluate_batch, mae, psnr, ssim
from .model import PatchEnhancer, classical_enhance

__all__ = [
    "PatchEnhancer",
    "classical_enhance",
    "degrade",
    "evaluate_batch",
    "mae",
    "make_dataset",
    "make_scene",
    "psnr",
    "ssim",
]
