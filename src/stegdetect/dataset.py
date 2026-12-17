"""Dataset preparation: cover images, stego sets and leakage-free splits.

Workflow
1. prepare_covers()   BOSSbase (or any folder) -> data/cover/*.png  (256x256 gray)
2. create_splits()    70/15/15 split *by cover name* -> data/splits.json
3. generate_stego_set() one folder per (method, payload), e.g. data/stego/lsbm_0.2

Every stego image has the same file name as its cover and the split is made on
the cover name, so a cover and its stego version are always in the same split.
This prevents data leakage, which would make results look better than they are.
"""
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import config
from .stego import embed_random
from .utils import get_logger, list_images, load_image, save_image, seed_from_text


# --------------------------------------------------------------------------- #
# Naming helpers
# --------------------------------------------------------------------------- #
def stego_set_name(method: str, payload: float) -> str:
    return f"{method}_{format(float(payload), 'g')}"


def parse_set_name(name: str):
    method, payload = name.rsplit("_", 1)
    return method, float(payload)


def available_sets():
    """List (method, payload) of stego sets that exist on disk."""
    if not config.STEGO_DIR.is_dir():
        return []
    sets = []
    for d in sorted(config.STEGO_DIR.iterdir()):
        if d.is_dir() and "_" in d.name:
            try:
                sets.append(parse_set_name(d.name))
            except ValueError:
                continue
    return sets


# --------------------------------------------------------------------------- #
# Step 1 + 2: covers and splits
# --------------------------------------------------------------------------- #
def clear_generated_data() -> None:
    """Delete generated data (covers, stego sets, feature cache, splits)."""
    for d in (config.COVER_DIR, config.STEGO_DIR, config.FEATURE_DIR):
        if d.is_dir():
            shutil.rmtree(d)
    if config.SPLIT_FILE.exists():
        config.SPLIT_FILE.unlink()


def prepare_covers(source, num: int = config.DEFAULT_NUM_IMAGES,
                   size: int = config.IMAGE_SIZE, seed: int = config.SEED) -> int:
    """Convert source images to `size` x `size` grayscale PNG covers."""
    log = get_logger()
    files = list_images(source, recursive=True)
    if not files:
        raise FileNotFoundError(f"No images found in {source}")
    if num and num < len(files):
        files = sorted(random.Random(seed).sample(files, num))

    config.COVER_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for f in tqdm(files, desc="Preparing covers", unit="img"):
        try:
            img = load_image(f, grayscale=True)
        except Exception as exc:              # skip broken source files
            log.warning("Skipping %s: %s", f, exc)
            continue
        if img.shape != (size, size):
            # INTER_AREA resizing is done BEFORE embedding, so it never
            # interferes with the hidden data.
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        save_image(config.COVER_DIR / f"{f.stem}.png", img)
        written += 1
    log.info("Prepared %d cover images from %s (size %d)", written, source, size)
    return written


def create_splits(ratios=config.SPLIT_RATIOS, seed: int = config.SEED) -> dict:
    names = sorted(p.name for p in list_images(config.COVER_DIR))
    if not names:
        raise FileNotFoundError("No cover images found. Run the 'prepare' command first.")
    random.Random(seed).shuffle(names)
    n = len(names)
    a = int(n * ratios[0])
    b = a + int(n * ratios[1])
    splits = {"train": sorted(names[:a]), "val": sorted(names[a:b]),
              "test": sorted(names[b:])}
    config.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SPLIT_FILE.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    get_logger().info("Created splits: train=%d val=%d test=%d",
                      len(splits["train"]), len(splits["val"]), len(splits["test"]))
    return splits


def load_splits() -> dict:
    if not config.SPLIT_FILE.exists():
        raise FileNotFoundError("data/splits.json not found. Run the 'prepare' command first.")
    return json.loads(config.SPLIT_FILE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Step 3: stego sets
# --------------------------------------------------------------------------- #
def image_seed(name: str, method: str, payload: float, seed: int = config.SEED) -> int:
    return seed_from_text(f"{seed}:{method}:{payload}:{name}")


def stego_set_complete(method: str, payload: float) -> bool:
    out = config.STEGO_DIR / stego_set_name(method, payload)
    if not out.is_dir() or not config.COVER_DIR.is_dir():
        return False
    return len(list_images(out)) == len(list_images(config.COVER_DIR))


def generate_stego_set(method: str, payload: float, seed: int = config.SEED) -> Path:
    covers = list_images(config.COVER_DIR) if config.COVER_DIR.is_dir() else []
    if not covers:
        raise FileNotFoundError("No cover images found. Run the 'prepare' command first.")
    out = config.STEGO_DIR / stego_set_name(method, payload)
    out.mkdir(parents=True, exist_ok=True)
    for f in tqdm(covers, desc=f"Embedding {out.name}", unit="img"):
        cover = load_image(f, grayscale=True)
        stego = embed_random(cover, payload, method,
                             seed=image_seed(f.name, method, payload, seed))
        save_image(out / f.name, stego)
    get_logger().info("Generated stego set %s (%d images)", out.name, len(covers))
    return out


# --------------------------------------------------------------------------- #
# Pairs for training / evaluation
# --------------------------------------------------------------------------- #
def get_pairs(split: str, sets, seed: int = config.SEED):
    """Return a list of (cover_path, stego_path) for one split.

    `sets` is a list of (method, payload). With one set every cover is paired
    with its stego version. With several sets ("mixed" model) each cover is
    paired with the stego version from one randomly chosen set, which keeps the
    data balanced (50% clean, 50% stego).
    """
    sets = list(sets)
    if not sets:
        raise ValueError("No stego sets given.")
    for method, payload in sets:
        d = config.STEGO_DIR / stego_set_name(method, payload)
        if not d.is_dir():
            raise FileNotFoundError(
                f"Stego set '{d.name}' not found. Run: python main.py make-stego "
                f"--method {method} --payload {payload}")
    names = load_splits()[split]
    rng = random.Random(f"{seed}:{split}")
    pairs = []
    for n in names:
        method, payload = sets[0] if len(sets) == 1 else rng.choice(sets)
        cover = config.COVER_DIR / n
        stego = config.STEGO_DIR / stego_set_name(method, payload) / n
        if cover.exists() and stego.exists():
            pairs.append((cover, stego))
    if not pairs:
        raise FileNotFoundError(f"No image pairs found for split '{split}'.")
    return pairs


def load_pair_arrays(pairs, desc: str = "Loading images"):
    """Load all pairs into memory as two uint8 arrays (N, H, W)."""
    covers, stegos = [], []
    for c, s in tqdm(pairs, desc=desc, unit="pair"):
        covers.append(load_image(c, grayscale=True))
        stegos.append(load_image(s, grayscale=True))
    return np.stack(covers), np.stack(stegos)
