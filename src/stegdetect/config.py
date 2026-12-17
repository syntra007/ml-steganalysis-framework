"""Central configuration: folder locations and experiment defaults.

All paths are relative to the project root so the whole project can be
moved or zipped without editing any code.
"""
from pathlib import Path

# Project root = two levels above this file (src/stegdetect/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
COVER_DIR = DATA_DIR / "cover"          # clean (cover) images, 256x256 grayscale PNG
STEGO_DIR = DATA_DIR / "stego"          # one sub-folder per stego set, e.g. stego/lsb_0.4
FEATURE_DIR = DATA_DIR / "features"     # cached hand-crafted feature matrices
SPLIT_FILE = DATA_DIR / "splits.json"   # train / val / test split (by cover name)

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
LOG_FILE = REPORT_DIR / "stegdetect.log"

# Dataset defaults (see Definitive Brief, section 4.7: limited hardware)
IMAGE_SIZE = 256              # BOSSbase 512x512 images are resized to 256x256
DEFAULT_NUM_IMAGES = 4000     # subset of BOSSbase used for experiments
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# Steganography settings used to build the stego datasets
METHODS = ("lsb", "lsbm")     # LSB replacement, LSB matching (+/-1)
PAYLOADS = (0.1, 0.2, 0.4)    # bits per pixel (bpp)

SEED = 42                     # fixed seed -> repeatable results (NFR: repeatability)
MIN_IMAGE_SIDE = 32           # smaller images cannot be analysed reliably

IMAGE_EXTS = {".png", ".pgm", ".ppm", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}
LOSSY_EXTS = {".jpg", ".jpeg"}
LOSSLESS_OUTPUT_EXTS = {".png", ".bmp", ".pgm", ".ppm", ".tif", ".tiff"}

MODEL_KINDS = ("svm", "rf", "cnn")
