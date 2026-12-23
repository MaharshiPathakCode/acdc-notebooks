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


def test_sun_above_horizon_projects_above_horizon_row():
    for el in (1.0, 5.0, 14.0):
        for az in (-30.0, 0.0, 30.0):
            sun = glare.sun_from_angles(el, az, 368, 1248)
            assert sun["cy"] < glare.horizon_row(368)


def test_sun_straight_ahead_is_at_principal_point():
    sun = glare.sun_from_angles(0.0, 0.0, 375, 1242)
    assert abs(sun["cx"] - glare.C.KITTI_CX) < 1e-6 and abs(sun["cy"] - glare.C.KITTI_CY) < 1e-6


def test_starburst_is_normalised():
    psf = glare.starburst_psf(1)
    assert psf.shape[2] == 3 and np.isclose(psf[..., 1].max(), 1.0, atol=1e-3)


def test_v2_without_extras_equals_v1():
    a = glare.add_sun_glare(IMG, 0.7, SUN)
    b = glare.add_sun_glare_v2(IMG, 0.7, SUN)
    assert (a == b).all()
