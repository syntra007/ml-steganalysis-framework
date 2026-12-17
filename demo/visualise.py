"""Compare a cover and a stego image: statistics + side-by-side figure.

Usage: python demo/visualise.py COVER STEGO OUTPUT.png [title]
Shows: original, stego, map of changed pixels, LSB plane of both images.
Useful for the dissertation, the poster and the screencast.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stegdetect.utils import load_image


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def main():
    cover_p, stego_p, out_p = sys.argv[1:4]
    title = sys.argv[4] if len(sys.argv) > 4 else "Cover vs stego"
    c = load_image(cover_p, grayscale=True)
    s = load_image(stego_p, grayscale=True)
    if c.shape != s.shape:
        sys.exit("Images must have the same size")
    diff = s.astype(int) - c.astype(int)
    changed = int(np.count_nonzero(diff))
    print(f"Image size        : {c.shape[1]}x{c.shape[0]} ({c.size} pixels)")
    print(f"Pixels changed    : {changed} ({100 * changed / c.size:.2f}%)")
    print(f"Max pixel change  : {int(np.abs(diff).max())}")
    print(f"Changes +1 / -1   : {int((diff == 1).sum())} / {int((diff == -1).sum())}")
    print(f"PSNR              : {psnr(c, s):.2f} dB  (above ~40 dB is invisible to the eye)")

    fig, ax = plt.subplots(1, 5, figsize=(20, 4.6))
    ax[0].imshow(c, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Original (cover)")
    ax[1].imshow(s, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Stego (message hidden)")
    ax[2].imshow(diff != 0, cmap="gray"); ax[2].set_title(f"Changed pixels (white): {changed}")
    ax[3].imshow(c & 1, cmap="gray"); ax[3].set_title("LSB plane - cover")
    ax[4].imshow(s & 1, cmap="gray"); ax[4].set_title("LSB plane - stego")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{title}   |   PSNR {psnr(c, s):.1f} dB", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_p, dpi=110)
    print(f"Figure saved      : {out_p}")


if __name__ == "__main__":
    main()
