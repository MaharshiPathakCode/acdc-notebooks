import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glare  # noqa: E402

IMG = np.random.default_rng(0).integers(0, 256, (64, 200, 3), dtype=np.uint8)
SUN = {"cx": 100.0, "cy": 10.0, "angle": 0.3}


def test_zero_severity_returns_input():
    assert glare.add_sun_glare(IMG, 0.0, SUN) is IMG


def test_output_is_valid_image():
    out = glare.add_sun_glare(IMG, 1.0, SUN)
    assert out.dtype == np.uint8 and out.shape == IMG.shape


def test_glare_only_brightens():
    out = glare.add_sun_glare(IMG, 0.5, SUN).astype(int)
    assert (out >= IMG.astype(int) - 1).all()


def test_more_severity_is_brighter():
    a = glare.add_sun_glare(IMG, 0.2, SUN).mean()
    b = glare.add_sun_glare(IMG, 1.0, SUN).mean()
    assert b > a > IMG.mean()


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 101)
    assert np.allclose(glare.linear_to_srgb(glare.srgb_to_linear(x)), x, atol=1e-6)


def test_v1_placement_is_reproducible():
    assert glare.sun_v1(5, 368, 1248) == glare.sun_v1(5, 368, 1248)
