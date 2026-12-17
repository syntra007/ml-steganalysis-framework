"""Tests for hand-crafted features (features.py)."""
import numpy as np
import pytest

from stegdetect.features import (NUM_FEATURES, SPAM_DIM, extract_features,
                                 histogram_features, spam_features)
from stegdetect.stego import embed_random


def test_feature_shape_and_values(gray_image):
    f = extract_features(gray_image)
    assert f.shape == (NUM_FEATURES,) == (701,)
    assert f.dtype == np.float32
    assert np.all(np.isfinite(f))


def test_spam_rows_are_probabilities(gray_image):
    f = spam_features(gray_image)
    assert f.shape == (SPAM_DIM,)
    rows = f.reshape(-1, 7)            # each conditional distribution has 7 values
    sums = rows.sum(axis=1)
    # averaged over directions, so each row sums to a value between 0 and 1
    assert np.all((sums >= -1e-9) & (sums <= 1 + 1e-6))
    assert np.isclose(sums.max(), 1.0, atol=1e-6)


def test_flat_image_does_not_crash():
    f = extract_features(np.full((64, 64), 128, np.uint8))
    assert np.all(np.isfinite(f))


def test_chi_square_reacts_to_lsb_replacement(gray_image):
    # an image with only even values has a very unbalanced pairs-of-values
    # histogram; full LSB replacement equalises the pairs (Westfeld & Pfitzmann)
    clean = gray_image & 0xFE
    clean_f = histogram_features(clean)
    stego_f = histogram_features(embed_random(clean, 1.0, "lsb", seed=3))
    assert clean_f[0] < 0.01                 # p-value: clearly "not stego"
    assert stego_f[0] > clean_f[0]
    assert stego_f[1] < clean_f[1] / 10      # chi-square statistic collapses


def test_features_change_after_embedding(gray_image):
    a = extract_features(gray_image)
    b = extract_features(embed_random(gray_image, 0.4, "lsbm", seed=3))
    assert not np.allclose(a, b)


def test_rejects_colour_and_tiny_images(color_image):
    with pytest.raises(ValueError):
        extract_features(color_image)
    with pytest.raises(ValueError):
        extract_features(np.zeros((10, 10), np.uint8))
