import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# keep test log messages out of the real reports/stegdetect.log
os.environ.setdefault("STEGDETECT_LOG_FILE", str(ROOT / "reports" / "test_run.log"))


def make_synthetic_image(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Smooth 'natural-looking' grayscale image with a little sensor-like noise."""
    base = rng.normal(0, 1, (max(size // 8, 2), max(size // 8, 2)))
    img = cv2.resize(base, (size, size), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (np.ptp(img) + 1e-9) * 180 + 30
    img = img + rng.normal(0, 0.8, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def gray_image(rng):
    return make_synthetic_image(rng, 128)


@pytest.fixture
def color_image(rng):
    return np.dstack([make_synthetic_image(rng, 128) for _ in range(3)])
