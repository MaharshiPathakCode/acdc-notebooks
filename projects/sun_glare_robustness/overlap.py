"""Glare overlap test, after the object-relative protocol of Chen et al. (NeurIPS ML4AD 2021).

A direct low sun sits above the horizon, so it cannot cover most cars in a KITTI frame. What
can land on a car is a lens flare ghost or a bright reflection. This test therefore places the
glare source at a set distance from the largest car in each image (3R, 1R, 0.5R, centre, with
R half the car's larger side) and asks whether the car is still found.

"Found" = at least 50 % of the car's ground-truth pixels predicted as car. Chen et al. used
bounding-box detection with YOLOv3; pixel recall is the closest equivalent for a segmentation
model, so the numbers are comparable in trend only.

    python overlap.py            # writes results/v2/overlap.csv
"""

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

import config as C
import data
import glare
from benchmark import RESULTS, write_csv


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def run_overlap(samples, models):
    psf = glare.starburst_psf(100)
    hits = {n: {k: [] for k in ["no glare"] + [d for d, _ in C.OVERLAP_DISTANCES]} for n in models}
    for i, (img, lab) in enumerate(samples):
        cars = data.car_instances(lab)
        if not cars:
            continue
        car = max(cars, key=lambda c: c["area"])           # one object per image, as in Chen et al.
        rng = np.random.default_rng(5000 + i)
        direction = rng.uniform(np.pi, 2 * np.pi)           # source above or beside the car
        streak = rng.uniform(0, np.pi)
        versions = [("no glare", img)]
        for key, f in C.OVERLAP_DISTANCES:
            d = f * car["R"]
            src = {"cx": float(np.clip(car["cx"] + d * np.cos(direction), 0, img.shape[1] - 1)),
                   "cy": float(np.clip(car["cy"] + d * np.sin(direction), 0, img.shape[0] - 1)),
                   "angle": streak}
            versions.append((key, glare.add_sun_glare_v2(img, C.OVERLAP_SEVERITY, src, psf,
                                                         noise_sigma=C.NOISE_SIGMA_SCALE,
                                                         noise_seed=999 + i)))
        preds = data.predict(models, [v for _, v in versions])
        for n, pr in preds.items():
            for (key, _), pm in zip(versions, pr):
                recall = float((pm[car["mask"]] == C.CAR_CLASS).mean())
                hits[n][key].append(recall >= C.DETECTED_IF_PIXEL_RECALL)

    rows = []
    for n in models:
        for key, v in hits[n].items():
            k, cnt = int(np.sum(v)), len(v)
            lo, hi = wilson(k, cnt)
            rows.append({"model": n, "placement": key, "found": k, "n_cars": cnt,
                         "rate": k / cnt, "ci_low": lo, "ci_high": hi})
            print(f"  {n:9s} {key:12s} found {k:2d}/{cnt}  ({100 * k / cnt:5.1f} %)")
    write_csv(os.path.join(RESULTS, "v2", "overlap.csv"), rows)


def main():
    samples = data.load_samples(data.kitti_val_split())
    models = data.load_models()
    t0 = time.time()
    run_overlap(samples, models)
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
