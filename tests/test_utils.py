"""Tests for safe image loading / invalid input handling (utils.py)."""
import hashlib

import numpy as np
import pytest

from stegdetect.utils import ImageLoadError, list_images, load_image, save_image, sha256_file


def test_save_and_load_roundtrip(tmp_path, gray_image):
    p = save_image(tmp_path / "img.png", gray_image)
    assert np.array_equal(load_image(p), gray_image)


def test_colour_roundtrip(tmp_path, color_image):
    p = save_image(tmp_path / "c.png", color_image)
    assert np.array_equal(load_image(p), color_image)


def test_path_with_spaces_and_unicode(tmp_path, gray_image):
    folder = tmp_path / "my folder ñ"
    p = save_image(folder / "image test.png", gray_image)
    assert load_image(p).shape == gray_image.shape


def test_missing_file():
    with pytest.raises(ImageLoadError, match="not found"):
        load_image("does_not_exist.png")


def test_text_file_rejected(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    with pytest.raises(ImageLoadError, match="Unsupported"):
        load_image(p)


def test_corrupt_png_rejected(tmp_path):
    p = tmp_path / "broken.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 20)
    with pytest.raises(ImageLoadError, match="corrupt"):
        load_image(p)


def test_empty_file_rejected(tmp_path):
    p = tmp_path / "empty.png"
    p.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty"):
        load_image(p)


def test_too_small_image_rejected(tmp_path):
    p = save_image(tmp_path / "tiny.png", np.zeros((8, 8), np.uint8))
    with pytest.raises(ImageLoadError, match="too small"):
        load_image(p)


def test_folder_is_not_a_file(tmp_path):
    d = tmp_path / "folder.png"
    d.mkdir()
    with pytest.raises(ImageLoadError):
        load_image(d)


def test_refuse_jpeg_output(tmp_path, gray_image):
    with pytest.raises(ValueError):
        save_image(tmp_path / "out.jpg", gray_image)


def test_sha256(tmp_path):
    p = tmp_path / "abc.bin"
    p.write_bytes(b"abc")
    assert sha256_file(p) == hashlib.sha256(b"abc").hexdigest()


def test_list_images_filters_types(tmp_path, gray_image):
    save_image(tmp_path / "a.png", gray_image)
    (tmp_path / "b.txt").write_text("x")
    assert [p.name for p in list_images(tmp_path)] == ["a.png"]
