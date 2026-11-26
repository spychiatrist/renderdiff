"""Synthetic test images only: nothing here reads an image from disk that the tests did not generate."""
import numpy as np
import pytest
from PIL import Image
from scipy import ndimage


def make_scene(width=192, height=128, seed=0):
    """Gradient plus smooth structure plus fine texture, float RGB in 0..1."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([x / width, y / height, 0.5 + 0.5 * np.sin(x / 9.0) * np.cos(y / 7.0)], axis=2)
    smooth = ndimage.gaussian_filter(rng.random((height, width)).astype(np.float32), 4)[..., None]
    fine = rng.random((height, width, 1)).astype(np.float32)
    return np.clip(0.55 * base + 0.8 * (smooth - 0.5) + 0.25 * fine, 0, 1).astype(np.float32)


def quantize(img):
    """Round to 8-bit steps, like an image that went through a file."""
    return (np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8) / 255.0).astype(np.float32)


def save_image(img, path, **kwargs):
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save(str(path), **kwargs)
    return str(path)


@pytest.fixture
def scene():
    return quantize(make_scene())


@pytest.fixture
def blurred(scene):
    return quantize(ndimage.gaussian_filter(scene, (1.5, 1.5, 0)))


@pytest.fixture
def noisy(scene):
    rng = np.random.default_rng(1)
    return quantize(scene + rng.normal(0, 0.04, scene.shape).astype(np.float32))


@pytest.fixture
def shifted(scene):
    return np.roll(scene, 3, axis=1)


@pytest.fixture
def no_flip(monkeypatch):
    """Make ``import flip_evaluator`` fail, as on a machine without the optional extra."""
    import sys
    monkeypatch.setitem(sys.modules, "flip_evaluator", None)
