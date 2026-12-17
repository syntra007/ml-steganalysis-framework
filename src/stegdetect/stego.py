"""Spatial-domain steganography used to create stego test data.

Two embedding methods are implemented (Definitive Brief, section 3.1 / Appendix F):

* LSB replacement ("lsb"): the least significant bit of a pixel is overwritten
  with the message bit (Westfeld and Pfitzmann, 2000).
* LSB matching ("lsbm", also called +/-1 embedding): when the LSB does not
  match the message bit the pixel value is randomly increased or decreased
  by one. This avoids the "pairs of values" artefact of LSB replacement and is
  therefore harder to detect.

Payload is measured in bits per pixel (bpp): 0.4 bpp means 40% of the pixels
carry one message bit. Pixel positions are chosen pseudo-randomly from a seed
(or from a password for real messages), so the changes are spread over the
whole image.
"""
import numpy as np

from .utils import seed_from_text

METHODS = ("lsb", "lsbm")
MAGIC = b"SDv1"          # marks the start of a real hidden message
HEADER_BYTES = 8         # 4 bytes MAGIC + 4 bytes message length


def _apply_bits(flat: np.ndarray, idx: np.ndarray, bits: np.ndarray,
                method: str, rng: np.random.Generator) -> None:
    """Write `bits` into the LSBs of flat[idx] in place (flat is int16)."""
    vals = flat[idx]
    if method == "lsb":
        flat[idx] = (vals & ~1) | bits
    elif method == "lsbm":
        mismatch = (vals & 1) != bits
        delta = rng.choice(np.array([-1, 1], dtype=np.int16), size=idx.size)
        delta[vals == 0] = 1        # stay inside 0..255
        delta[vals == 255] = -1
        new_vals = vals.copy()
        new_vals[mismatch] = vals[mismatch] + delta[mismatch]
        flat[idx] = new_vals
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")


def embed_random(cover: np.ndarray, payload_bpp: float, method: str = "lsb",
                 seed: int = 0) -> np.ndarray:
    """Embed a random message of `payload_bpp` bits per pixel (dataset creation)."""
    if not 0.0 < payload_bpp <= 1.0:
        raise ValueError("payload_bpp must be in (0, 1].")
    if cover.dtype != np.uint8:
        raise ValueError("cover must be a uint8 image")
    flat = cover.reshape(-1).astype(np.int16)
    n_bits = int(round(payload_bpp * flat.size))
    rng = np.random.default_rng(seed)
    idx = rng.choice(flat.size, size=n_bits, replace=False)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.int16)
    _apply_bits(flat, idx, bits, method, rng)
    return flat.reshape(cover.shape).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Real message hiding / extraction (used for the live demo)
# --------------------------------------------------------------------------- #
def capacity_bytes(img: np.ndarray) -> int:
    """Maximum message length (bytes) that fits into an image."""
    return max(img.size // 8 - HEADER_BYTES, 0)


def embed_message(cover: np.ndarray, message: str, key: str,
                  method: str = "lsb") -> np.ndarray:
    """Hide a UTF-8 text message. The key (password) decides pixel positions."""
    if cover.dtype != np.uint8:
        raise ValueError("cover must be a uint8 image")
    if not key:
        raise ValueError("A non-empty key (password) is required.")
    data = message.encode("utf-8")
    payload = MAGIC + len(data).to_bytes(4, "big") + data
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).astype(np.int16)

    flat = cover.reshape(-1).astype(np.int16)
    if bits.size > flat.size:
        raise ValueError(f"Message too long: {len(data)} bytes, but this image can "
                         f"hold at most {capacity_bytes(cover)} bytes.")
    rng = np.random.default_rng(seed_from_text(key))
    idx = rng.permutation(flat.size)[:bits.size]
    _apply_bits(flat, idx, bits, method, rng)
    return flat.reshape(cover.shape).astype(np.uint8)


def extract_message(stego: np.ndarray, key: str) -> str:
    """Recover a message hidden with embed_message (works for lsb and lsbm)."""
    flat = stego.reshape(-1)
    rng = np.random.default_rng(seed_from_text(key))
    order = rng.permutation(flat.size)

    header_bits = (flat[order[:HEADER_BYTES * 8]] & 1).astype(np.uint8)
    header = np.packbits(header_bits).tobytes()
    if header[:4] != MAGIC:
        raise ValueError("No hidden message found (wrong key, or the image is clean).")
    length = int.from_bytes(header[4:8], "big")
    total_bits = (HEADER_BYTES + length) * 8
    if total_bits > flat.size:
        raise ValueError("Corrupt header: message length exceeds image capacity.")
    bits = (flat[order[:total_bits]] & 1).astype(np.uint8)
    data = np.packbits(bits).tobytes()[HEADER_BYTES:]
    return data.decode("utf-8", errors="replace")
