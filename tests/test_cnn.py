"""Tests for the CNN (skipped automatically if PyTorch is not installed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from stegdetect.cnn import SRMNet, hpf_kernels, predict_arrays, prob_stego_image  # noqa: E402


def test_hpf_kernels_are_high_pass():
    k = hpf_kernels()
    assert k.shape == (20, 5, 5)
    # a high-pass filter removes flat areas: every kernel sums to zero
    assert np.allclose(k.sum(axis=(1, 2)), 0, atol=1e-6)


def test_forward_shape():
    model = SRMNet().eval()
    with torch.no_grad():
        out = model(torch.rand(4, 1, 256, 256) * 255)
    assert out.shape == (4, 2)


def test_any_image_size():
    model = SRMNet().eval()
    with torch.no_grad():
        out = model(torch.rand(1, 1, 100, 77) * 255)
    assert out.shape == (1, 2)


def test_probabilities_and_tiling(gray_image):
    model = SRMNet()
    device = torch.device("cpu")
    p = predict_arrays(model, np.stack([gray_image, gray_image]), device)
    assert p.shape == (2,) and np.all((p >= 0) & (p <= 1))
    big = np.tile(gray_image, (5, 5))                     # 640x640 image
    prob = prob_stego_image(model, big, device, max_pixels=256 * 256)   # force tiling
    assert 0.0 <= prob <= 1.0


def test_hpf_is_not_trainable():
    names = [n for n, _ in SRMNet().named_parameters()]
    assert not any("hpf" in n for n in names)
