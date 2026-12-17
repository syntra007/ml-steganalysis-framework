"""Tests for embedding and extraction (stego.py)."""
import numpy as np
import pytest

from stegdetect.stego import capacity_bytes, embed_message, embed_random, extract_message


@pytest.mark.parametrize("method", ["lsb", "lsbm"])
def test_message_roundtrip(gray_image, method):
    stego = embed_message(gray_image, "Secret meeting at 10pm", "pass123", method)
    assert stego.shape == gray_image.shape and stego.dtype == np.uint8
    assert extract_message(stego, "pass123") == "Secret meeting at 10pm"


def test_unicode_message_and_colour_image(color_image):
    msg = "नमस्ते – hidden ✓"
    stego = embed_message(color_image, msg, "k", "lsbm")
    assert extract_message(stego, "k") == msg


def test_wrong_key_fails(gray_image):
    stego = embed_message(gray_image, "hello", "right-key")
    with pytest.raises(ValueError):
        extract_message(stego, "wrong-key")


def test_clean_image_has_no_message(gray_image):
    with pytest.raises(ValueError):
        extract_message(gray_image, "any")


def test_message_too_long(gray_image):
    too_long = "x" * (capacity_bytes(gray_image) + 1)
    with pytest.raises(ValueError):
        embed_message(gray_image, too_long, "k")


def test_empty_key_rejected(gray_image):
    with pytest.raises(ValueError):
        embed_message(gray_image, "hi", "")


def test_stego_looks_identical(gray_image):
    stego = embed_message(gray_image, "a" * 500, "k", "lsb")
    diff = np.abs(stego.astype(int) - gray_image.astype(int))
    assert diff.max() <= 1            # changes are invisible (at most +/-1)


@pytest.mark.parametrize("payload", [0.1, 0.4, 1.0])
def test_lsb_change_rate(gray_image, payload):
    stego = embed_random(gray_image, payload, "lsb", seed=7)
    changed = np.mean(stego != gray_image)
    # about half of the embedding positions already have the right bit
    assert abs(changed - payload / 2) < 0.03


def test_lsbm_stays_in_range():
    img = np.zeros((64, 64), np.uint8)
    img[:, 32:] = 255
    stego = embed_random(img, 1.0, "lsbm", seed=1)
    assert stego.dtype == np.uint8
    # 0 can only go up to 1, 255 can only go down to 254
    assert set(np.unique(stego[:, :32])) <= {0, 1}
    assert set(np.unique(stego[:, 32:])) <= {254, 255}


def test_embed_random_is_reproducible(gray_image):
    a = embed_random(gray_image, 0.4, "lsbm", seed=99)
    b = embed_random(gray_image, 0.4, "lsbm", seed=99)
    assert np.array_equal(a, b)


def test_invalid_payload_and_method(gray_image):
    with pytest.raises(ValueError):
        embed_random(gray_image, 0.0)
    with pytest.raises(ValueError):
        embed_random(gray_image, 1.5)
    with pytest.raises(ValueError):
        embed_random(gray_image, 0.4, "unknown")
