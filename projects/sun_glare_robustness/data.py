"""Loading the KITTI validation split and the RWTH course models."""

import glob
import os
import random
import sys

import numpy as np

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
SEC2 = os.path.abspath(os.path.join(HERE, "..", "..", "section_2_sensor_data_processing"))
sys.path.insert(0, SEC2)


def kitti_val_split():
    """Same split as the course notebooks: shuffle with seed 123, last 30 % is validation."""
    random.seed(C.SPLIT_SEED)
    imgs = sorted(glob.glob(os.path.join(SEC2, "datasets/kitti/image_2/*.png")))
    labs = sorted(glob.glob(os.path.join(SEC2, "datasets/kitti/semantic_rgb/*.png")))
    pairs = list(zip(imgs, labs))
    random.shuffle(pairs)
    return pairs[round(len(pairs) * C.TRAIN_FRACTION):]


def load_samples(pairs):
    """Returns a list of (image uint8 [H,W,3], label int [H,W])."""
    import tensorflow as tf
    from segmentation_utils.image_segmentation_utils import parse_sample
    out = []
    for ip, lp in pairs:
        # Label decoding uses tf.where; on Windows the GPU JIT compiler fails on it
        # ("JIT compilation failed [Op:SelectV2]"), so this part runs on the CPU.
        with tf.device("/CPU:0"):
            img, lab = parse_sample(ip, lp)
        out.append((img.numpy(), lab.numpy()[..., 0]))
    return out


def load_models():
    from segmentation_utils.image_segmentation_utils import getModel
    models = {}
    for name, weights in C.MODELS.items():
        m = getModel(input_shape=[*C.IMG_HW, 3], num_classes=C.NUM_CLASSES)
        m.load_weights(os.path.join(SEC2, weights)).expect_partial()
        models[name] = m
    return models


def predict(models, images):
    x = np.stack(images).astype(np.float32) / 255.0
    return {n: np.argmax(m(x, training=False).numpy(), -1) for n, m in models.items()}


def car_instances(label):
    import cv2
    n, comp, stats, cent = cv2.connectedComponentsWithStats((label == C.CAR_CLASS).astype(np.uint8), 8)
    cars = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= C.CAR_MIN_PIXELS:
            w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            cars.append({"mask": comp == i, "cx": cent[i][0], "cy": cent[i][1],
                         "R": 0.5 * max(w, h), "area": int(stats[i, cv2.CC_STAT_AREA])})
    return cars
