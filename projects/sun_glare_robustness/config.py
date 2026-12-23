"""All settings of the sun glare experiments in one place.

Values marked "hand-set" were chosen by looking at the rendered images, not derived
from a measurement. They are listed here so they can be changed and so it is clear
which numbers carry physical meaning and which do not.
"""

# ---- Data and models (from the RWTH ika ACDC course, section 2) -----------------------
IMG_HW = (368, 1248)          # input size of the course U-Nets
NUM_CLASSES = 30
UNLABELED_CLASS = 29          # "None" in the KITTI colour map, ignored in mIoU
SPLIT_SEED = 123              # same shuffle seed as the course notebooks
TRAIN_FRACTION = 0.7          # course split: 140 train / 60 validation images
MODELS = {
    "baseline": "segmentation_utils/pretrained_model/model",
    "augmented": "segmentation_utils/pretrained_model_with_augmentation/model",
}
CLASS_NAMES = {0: "road", 1: "sidewalk", 4: "person", 6: "car", 14: "building", 20: "pole",
               21: "traffic sign", 22: "traffic light", 23: "vegetation", 25: "sky"}
SAFETY_CLASSES = (0, 4, 6, 21)  # road, person, car, traffic sign
CAR_CLASS = 6

# ---- Camera geometry, from the KITTI calibration files (P2, 100 files) ----------------
KITTI_HW = (375, 1242)        # original image size
KITTI_F_PX = 714.0            # focal length in px (files range 707-722)
KITTI_CX = 605.0              # principal point x in px (600-610)
KITTI_CY = 179.0              # principal point y in px (173-185); camera is mounted level,
                              # so this row is approximately the horizon

# ---- Sun position (v2): physical angles instead of a random screen position -------------
SUN_ELEVATION_DEG = (2.0, 14.0)   # low sun, the glare case; above ~15 deg it leaves the frame
SUN_AZIMUTH_DEG = (-35.0, 35.0)   # relative to driving direction; horizontal FOV is about 82 deg

# ---- Sun position (v1): random screen position, kept to reproduce the first study -------
V1_SUN_X = (0.15, 0.85)       # fraction of image width
V1_SUN_Y = (0.00, 0.30)       # fraction of image height

# ---- Glare components (added in linear light, clipped afterwards) -------------------------
SUN_TINT = (1.00, 0.93, 0.80)  # warm sunlight, linear RGB (hand-set)
VEIL_CORE_RADIUS = 0.04       # x image width, Lorentzian core of the veiling glare (hand-set)
VEIL_CORE_GAIN = 3.0          # hand-set
HALO_SPREAD = 0.35            # x image width, exponential halo (hand-set)
HALO_GAIN = 0.6               # hand-set
STREAK_WIDTH_PX = 2.0         # hand-set
STREAK_DECAY = 0.5            # x image width (hand-set)
STREAK_GAIN = 0.8             # hand-set
GLOBAL_VEIL = 0.12            # uniform contrast loss at severity 1 (hand-set)

# Diffraction starburst (v2). The pattern itself is physical: |FFT(aperture)|^2 of a lens
# aperture with dust and scratches, at three wavelengths (Wu et al., ICCV 2021).
# Its strength is not: the real sun-to-scene ratio for a scene-exposed camera is around
# 1e3-1e4. The first try (40) made the pattern invisible; 2000 sits inside that range and
# makes it visible. Treat it as hand-tuned.
SUN_TO_SCENE = 2000.0
STARBURST_PX = 900            # rendered pattern size
WAVELENGTHS_NM = (620.0, 540.0, 460.0)  # R, G, B

NOISE_SIGMA_SCALE = 0.01      # sensor noise sigma = scale * sqrt(chi2(1)), drawn per image

# ---- Protocol ------------------------------------------------------------------------
SEVERITY_LEVELS = (0.2, 0.4, 0.6, 0.8, 1.0)   # level 1..5
V1_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
SUN_POSITIONS = 5             # per image in v2
BOOTSTRAP_RESAMPLES = 1000
BRIGHTNESS_C = (0.1, 0.2, 0.3, 0.4, 0.5)      # ImageNet-C brightness, severity 1..5
CONTRAST_C = (0.4, 0.3, 0.2, 0.1, 0.05)       # ImageNet-C contrast, severity 1..5

# Glare overlap test (after Chen et al., NeurIPS ML4AD 2021): a glare region placed at a set
# distance from a car. Direct sun cannot sit on most cars (they are below the horizon), so
# this models a flare ghost or reflection overlapping the object, not the sun disc itself.
OVERLAP_SEVERITY = 0.6
OVERLAP_DISTANCES = (("far (3R)", 3.0), ("border (1R)", 1.0), ("edge (0.5R)", 0.5), ("centre", 0.0))
CAR_MIN_PIXELS = 400
DETECTED_IF_PIXEL_RECALL = 0.5
