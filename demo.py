"""Quick small run of the full pipeline, handy for a first look.

Usage:
    python demo.py
"""

from main import run

if __name__ == "__main__":
    run(train_count=60, test_count=20, patch_size=7)
