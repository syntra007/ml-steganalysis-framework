"""Shared helpers: logging, hashing, safe image loading/saving, seeding."""
import hashlib
import logging
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from . import config

# OpenCV prints its own low-level messages for broken files; our code already
# reports those errors clearly, so OpenCV's internal log output is silenced.
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass


class ImageLoadError(Exception):
    """Raised when a file cannot be used as an input image."""


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(verbose: bool = False) -> logging.Logger:
    """Log everything to reports/stegdetect.log; warnings also go to the console."""
    logger = logging.getLogger("stegdetect")
    if getattr(logger, "_configured", False):
        return logger

    log_file = Path(os.environ.get("STEGDETECT_LOG_FILE", config.LOG_FILE))
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    # messages logged with extra={"console": False} go to the file only
    console.addFilter(lambda record: getattr(record, "console", True))
    logger.addHandler(console)

    logger._configured = True
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("stegdetect")


# --------------------------------------------------------------------------- #
# Reproducibility and hashing
# --------------------------------------------------------------------------- #
def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def seed_from_text(text: str) -> int:
    """Turn any string (file name, password) into a stable 64-bit seed."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def sha256_file(path) -> str:
    """SHA-256 of a file, used as evidence-integrity record in logs/reports."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Image input / output
# --------------------------------------------------------------------------- #
def load_image(path, grayscale: bool = False) -> np.ndarray:
    """Load an image safely and return a uint8 array (H, W) or (H, W, 3).

    np.fromfile + cv2.imdecode is used instead of cv2.imread so that paths with
    spaces or non-English characters work on Windows.
    Raises ImageLoadError with a clear message for every invalid input.
    """
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Not a file: {path}")
    if path.suffix.lower() not in config.IMAGE_EXTS:
        raise ImageLoadError(
            f"Unsupported file type '{path.suffix}' for {path.name}. "
            f"Supported: {', '.join(sorted(config.IMAGE_EXTS))}")

    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise ImageLoadError(f"File is empty: {path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_UNCHANGED
    img = cv2.imdecode(raw, flag)
    if img is None:
        raise ImageLoadError(f"File is corrupt or not a valid image: {path}")
    if img.dtype != np.uint8:
        raise ImageLoadError(
            f"Only 8-bit images are supported ({path.name} is {img.dtype}).")

    if img.ndim == 3:
        if img.shape[2] == 4:          # drop alpha channel
            img = img[:, :, :3]
        elif img.shape[2] == 1:
            img = img[:, :, 0]
    if min(img.shape[:2]) < config.MIN_IMAGE_SIDE:
        raise ImageLoadError(
            f"Image too small ({img.shape[1]}x{img.shape[0]}); minimum side is "
            f"{config.MIN_IMAGE_SIDE} pixels: {path}")
    return np.ascontiguousarray(img)


def save_image(path, img: np.ndarray) -> Path:
    """Save an image losslessly (format chosen from the file extension)."""
    path = Path(path)
    ext = path.suffix.lower() or ".png"
    if ext in config.LOSSY_EXTS:
        raise ValueError("Refusing to save as JPEG: lossy compression destroys "
                         "hidden data. Use .png or .bmp instead.")
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Could not encode image as {ext}")
    buf.tofile(str(path))
    return path


def list_images(folder, recursive: bool = False):
    """Sorted list of image files in a folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in folder.glob(pattern)
                  if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS)


def get_device(choice: str = "auto"):
    """Pick the PyTorch device: GPU (CUDA) when available, otherwise CPU."""
    import torch
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA GPU is available. "
                               "Check that the CUDA build of PyTorch is installed.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
