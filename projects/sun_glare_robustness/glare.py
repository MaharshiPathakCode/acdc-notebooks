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


# ---- v2 additions -------------------------------------------------------------------------

def horizon_row(h):
    """Image row of the horizon for the level-mounted KITTI camera, at image height h."""
    return C.KITTI_CY * h / C.KITTI_HW[0]


def sun_from_angles(elevation_deg, azimuth_deg, h, w, streak_angle=0.0):
    """Pinhole projection of the sun direction into the (resized) KITTI image.

    A direction at azimuth az and elevation el projects to
        x = cx + f * tan(az),   y = cy - f * tan(el) / cos(az)
    so every sun above the horizon (el > 0) lands above the horizon row.
    """
    sx, sy = w / C.KITTI_HW[1], h / C.KITTI_HW[0]
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return {"cx": (C.KITTI_CX + C.KITTI_F_PX * np.tan(az)) * sx,
            "cy": (C.KITTI_CY - C.KITTI_F_PX * np.tan(el) / np.cos(az)) * sy,
            "angle": streak_angle, "elevation": elevation_deg, "azimuth": azimuth_deg}


def sun_v2(seed, h, w):
    """Random low sun: elevation and azimuth drawn from the ranges in config.py."""
    rng = np.random.default_rng(seed)
    el = rng.uniform(*C.SUN_ELEVATION_DEG)
    az = rng.uniform(*C.SUN_AZIMUTH_DEG)
    return sun_from_angles(el, az, h, w, streak_angle=rng.uniform(0, np.pi))


def starburst_psf(seed, size=512):
    """Diffraction pattern of a lens aperture with dust and scratches (after Wu et al. 2021).

    PSF = |FFT(aperture)|^2. The pattern scales linearly with wavelength, so the 540 nm
    pattern is resampled for the R and B channels. Returns [P, P, 3], peak 1.
    """
    rng = np.random.default_rng(seed)
    n, out_px = 256, C.STARBURST_PX
    yy, xx = np.mgrid[0:n, 0:n] - n / 2
    ap = (np.sqrt(xx ** 2 + yy ** 2) < n * 0.22).astype(np.float32)
    for _ in range(rng.integers(20, 60)):                       # dust: dark dots
        cx, cy = rng.uniform(-n * .22, n * .22, 2)
        r = rng.uniform(1, 4)
        ap[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] *= rng.uniform(0.0, 0.5)
    for _ in range(rng.integers(3, 10)):                        # scratches: thin lines
        a, off = rng.uniform(0, np.pi), rng.uniform(-n * .2, n * .2)
        ap[np.abs(xx * np.sin(a) - yy * np.cos(a) - off) < rng.uniform(0.4, 1.0)] *= rng.uniform(0.0, 0.4)
    pad = np.zeros((size, size), np.float32)
    o = (size - n) // 2
    pad[o:o + n, o:o + n] = ap
    base = np.fft.fftshift(np.abs(np.fft.fft2(pad)) ** 2)
    base /= base.max()
    psf = np.zeros((out_px, out_px, 3), np.float32)
    for ch, lam in enumerate(C.WAVELENGTHS_NM):
        scale = (out_px / size) * (lam / 540.0)
        idx = np.clip(((np.arange(out_px) - out_px / 2) / scale + size / 2).astype(int), 0, size - 1)
        psf[..., ch] = base[np.ix_(idx, idx)]
    return psf


def add_sun_glare_v2(image, severity, sun, psf=None, noise_sigma=0.0, noise_seed=0):
    """v1 glare, plus an optional diffraction starburst and optional sensor noise."""
    if severity <= 0:
        return image
    h, w = image.shape[:2]
    lin = srgb_to_linear(image.astype(np.float32) / 255.0)
    g = glare_field(h, w, sun)[..., None] * TINT
    if psf is not None:
        p = psf.shape[0]
        y0, x0 = int(sun["cy"]) - p // 2, int(sun["cx"]) - p // 2
        ys, xs, ye, xe = max(0, y0), max(0, x0), min(h, y0 + p), min(w, x0 + p)
        if ye > ys and xe > xs:
            g[ys:ye, xs:xe] += C.SUN_TO_SCENE * psf[ys - y0:ye - y0, xs - x0:xe - x0]
    lin = lin + g * severity
    if noise_sigma > 0:
        lin = lin + np.random.default_rng(noise_seed).normal(0, noise_sigma, lin.shape).astype(np.float32)
    return np.round(linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0).astype(np.uint8)
