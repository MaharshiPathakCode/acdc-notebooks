"""Synthetic sun glare, added in linear light and clipped afterwards.

Components: a veiling glare core (Lorentzian, roughly the 1/r^2 fall-off of a glare spread
function), a wide halo, two thin streaks through the sun, and a uniform veil that lowers
contrast. The shapes are physics-inspired; their weights are hand-set (see config.py).
"""

import numpy as np

import config as C

TINT = np.array(C.SUN_TINT, dtype=np.float32)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def sun_v1(seed, h, w):
    """v1 placement: random screen position in the upper part of the frame."""
    rng = np.random.default_rng(seed)
    return {"cx": rng.uniform(*C.V1_SUN_X) * w,
            "cy": rng.uniform(*C.V1_SUN_Y) * h,
            "angle": rng.uniform(0, np.pi)}


def glare_field(h, w, sun):
    """Glare irradiance per pixel at severity 1, before tint (shape [H, W])."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - sun["cx"], yy - sun["cy"]
    r = np.sqrt(dx * dx + dy * dy)
    core = 1.0 / (1.0 + (r / (C.VEIL_CORE_RADIUS * w)) ** 2)
    halo = np.exp(-r / (C.HALO_SPREAD * w))
    ca, sa = np.cos(sun["angle"]), np.sin(sun["angle"])
    streak = (np.exp(-np.abs(dx * sa - dy * ca) / C.STREAK_WIDTH_PX)
              + 0.6 * np.exp(-np.abs(dx * ca + dy * sa) / C.STREAK_WIDTH_PX)) * np.exp(-r / (C.STREAK_DECAY * w))
    return C.VEIL_CORE_GAIN * core + C.HALO_GAIN * halo + C.STREAK_GAIN * streak + C.GLOBAL_VEIL


def add_sun_glare(image, severity, sun):
    """image: uint8 [H, W, 3]. severity: 0 (none) to 1 (strong). Returns uint8."""
    if severity <= 0:
        return image
    h, w = image.shape[:2]
    lin = srgb_to_linear(image.astype(np.float32) / 255.0)
    lin = lin + (glare_field(h, w, sun) * severity)[..., None] * TINT
    return np.round(linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0).astype(np.uint8)
