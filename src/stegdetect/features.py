"""Hand-crafted steganalysis features for the SVM and Random Forest models.

Feature vector (701 values per grayscale image):

1. SPAM features, 686 values (Pevny, Bas and Fridrich, 2010).
   Differences between neighbouring pixels are truncated to [-3, 3] and modelled
   as a second-order Markov chain in 8 directions. Embedding adds noise that
   changes these transition probabilities. Effective against LSB matching.
2. Histogram / pairs-of-values features, 3 values (Westfeld and Pfitzmann, 2000).
   LSB replacement makes the counts of values 2k and 2k+1 equal.
   Values: chi-square attack p-value, normalised chi-square, mean pair difference.
3. Sample-pair style payload estimate, 1 value (after Dumitrescu, Wu and Wang,
   2003, in the simplified form used by open-source steganalysis tools).
4. Noise-residual moments, 8 values. The image is high-pass filtered (KV kernel
   and a first-order difference kernel, as used in SRM, Fridrich and Kodovsky,
   2012) and the mean absolute value, variance, skewness and kurtosis of each
   residual are recorded.
5. LSB-plane statistics, 3 values: proportion of ones, and how often
   neighbouring LSBs agree horizontally / vertically.
"""
import numpy as np
import cv2
from scipy import stats
from tqdm import tqdm

from . import config
from .utils import get_logger, list_images, load_image

FEATURE_VERSION = 1
T = 3                         # SPAM truncation threshold
SPAM_DIM = 2 * (2 * T + 1) ** 3   # 686

KV_KERNEL = np.array([[-1, 2, -2, 2, -1],
                      [2, -6, 8, -6, 2],
                      [-2, 8, -12, 8, -2],
                      [2, -6, 8, -6, 2],
                      [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0
FIRST_ORDER_KERNEL = np.array([[0, 0, 0],
                               [0, -1, 1],
                               [0, 0, 0]], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 1. SPAM
# --------------------------------------------------------------------------- #
def _markov(d1, d2, d3) -> np.ndarray:
    """Second-order transition probabilities P(d3 | d2, d1), flattened (343)."""
    k = 2 * T + 1
    a = np.clip(d1, -T, T) + T
    b = np.clip(d2, -T, T) + T
    c = np.clip(d3, -T, T) + T
    idx = (a * k * k + b * k + c).ravel()
    counts = np.bincount(idx, minlength=k ** 3).astype(np.float64).reshape(k, k, k)
    denom = counts.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = np.where(denom > 0, counts / denom, 0.0)
    return probs.ravel()


def _spam_straight(y):
    d = y[:, :-1] - y[:, 1:]
    return _markov(d[:, :-2], d[:, 1:-1], d[:, 2:])


def _spam_diagonal(y):
    d = y[:-1, :-1] - y[1:, 1:]
    return _markov(d[:-2, :-2], d[1:-1, 1:-1], d[2:, 2:])


def spam_features(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.int32)
    # flips / transposes turn every direction into "left-to-right" or "down-right"
    straight = [x, x[:, ::-1], x.T, x[::-1, :].T]          # ->, <-, down, up
    diagonal = [x, x[::-1, ::-1], x[::-1, :], x[:, ::-1]]  # four diagonal directions
    f1 = np.mean([_spam_straight(y) for y in straight], axis=0)
    f2 = np.mean([_spam_diagonal(y) for y in diagonal], axis=0)
    return np.concatenate([f1, f2])


# --------------------------------------------------------------------------- #
# 2. Histogram / pairs of values
# --------------------------------------------------------------------------- #
def histogram_features(img: np.ndarray) -> list:
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    total = even + odd
    mask = total > 4
    if mask.sum() < 2:
        return [0.0, 0.0, 0.0]
    expected = total[mask] / 2.0
    chi2 = float(np.sum((even[mask] - expected) ** 2 / expected))
    p_value = float(stats.chi2.sf(chi2, int(mask.sum()) - 1))   # ~1 => stego-like
    pair_diff = float(np.sum(np.abs(even - odd)) / max(total.sum(), 1.0))
    return [p_value, chi2 / img.size, pair_diff]


# --------------------------------------------------------------------------- #
# 3. Sample-pair style estimate
# --------------------------------------------------------------------------- #
def spa_estimate(img: np.ndarray) -> float:
    x = img.astype(np.int64)
    r = x[:-1, :].ravel()
    s = x[1:, :].ravel()
    s_even = (s % 2) == 0
    cx = int(np.count_nonzero((s_even & (r < s)) | (~s_even & (r > s))))
    cy = int(np.count_nonzero((s_even & (r > s)) | (~s_even & (r < s))))
    ck = int(np.count_nonzero(np.round(s / 2) == np.round(r / 2)))
    n_pairs = int(r.size)
    if ck == 0:
        return 0.0
    a = 2 * ck
    b = 2 * (2 * cx - n_pairs)
    c = cy - cx
    disc = b * b - 4 * a * c
    if disc < 0:
        return 0.0
    root = disc ** 0.5
    beta = min((-b + root) / (2 * a), (-b - root) / (2 * a))
    return float(np.clip(beta, -1.0, 1.0))


# --------------------------------------------------------------------------- #
# 4. Residual moments and 5. LSB plane
# --------------------------------------------------------------------------- #
def residual_features(img: np.ndarray) -> list:
    x = img.astype(np.float32)
    feats = []
    for kernel in (KV_KERNEL, FIRST_ORDER_KERNEL):
        r = cv2.filter2D(x, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
        r = r[2:-2, 2:-2].ravel().astype(np.float64)
        feats += [float(np.mean(np.abs(r))), float(np.var(r)),
                  float(stats.skew(r)), float(stats.kurtosis(r))]
    return feats


def lsb_plane_features(img: np.ndarray) -> list:
    lsb = img & 1
    return [float(lsb.mean()),
            float(np.mean(lsb[:, :-1] == lsb[:, 1:])),
            float(np.mean(lsb[:-1, :] == lsb[1:, :]))]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
NUM_FEATURES = SPAM_DIM + 3 + 1 + 8 + 3   # 701


def extract_features(img: np.ndarray) -> np.ndarray:
    """701-dimensional feature vector for one grayscale uint8 image."""
    if img.ndim != 2:
        raise ValueError("extract_features expects a single-channel (grayscale) image")
    if min(img.shape) < config.MIN_IMAGE_SIDE:
        raise ValueError("Image too small for feature extraction")
    vec = np.concatenate([
        spam_features(img),
        histogram_features(img),
        [spa_estimate(img)],
        residual_features(img),
        lsb_plane_features(img),
    ]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _features_from_path(path) -> np.ndarray:
    return extract_features(load_image(path, grayscale=True))


def features_for_paths(paths, n_jobs: int = -1, desc: str = "Extracting features"):
    """Extract features for many files, in parallel when possible."""
    paths = list(paths)
    if not paths:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32)
    try:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, batch_size=32)(
            delayed(_features_from_path)(p) for p in tqdm(paths, desc=desc, unit="img"))
    except Exception as exc:   # fall back to a simple loop (e.g. restricted systems)
        get_logger().warning("Parallel extraction failed (%s); using one core.", exc)
        rows = [_features_from_path(p) for p in tqdm(paths, desc=desc, unit="img")]
    return np.vstack(rows).astype(np.float32)


def cached_folder_features(folder, cache_name: str) -> dict:
    """Features for every image in a folder, cached in data/features/*.npz."""
    files = list_images(folder)
    names = [f.name for f in files]
    cache = config.FEATURE_DIR / f"{cache_name}_v{FEATURE_VERSION}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if [str(n) for n in data["names"]] == names:
                return dict(zip(names, np.array(data["X"])))
    X = features_for_paths(files, desc=f"Features {cache_name}")
    config.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, names=np.array(names), X=X)
    return dict(zip(names, X))


def build_xy(pairs):
    """Feature matrix X and labels y (0 = clean, 1 = stego) for image pairs."""
    cache = {}

    def feats(path):
        folder = path.parent
        key = "cover" if folder.name == config.COVER_DIR.name else folder.name
        if key not in cache:
            cache[key] = cached_folder_features(folder, key)
        return cache[key][path.name]

    X_cover = [feats(c) for c, _ in pairs]
    X_stego = [feats(s) for _, s in pairs]
    X = np.vstack(X_cover + X_stego).astype(np.float32)
    y = np.array([0] * len(pairs) + [1] * len(pairs), dtype=np.int64)
    return X, y
