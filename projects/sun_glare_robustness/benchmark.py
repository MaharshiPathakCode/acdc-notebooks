"""Runs the glare experiments and writes CSV files to results/.

    python benchmark.py v1            # first study: 6 levels, 1 sun position per image
"""

import argparse
import csv
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

import config as C
import data
import glare
import metrics as M

RESULTS = os.path.join(data.HERE, "results")


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def present_classes(samples):
    p = np.unique(np.concatenate([lab.ravel() for _, lab in samples]))
    return p[p != C.UNLABELED_CLASS]


def class_columns(cm):
    i = M.iou(cm)
    return {f"IoU_{name}": float(i[c]) for c, name in C.CLASS_NAMES.items()}


def run_v1(samples, models, quick=False):
    levels = (0.0, 0.5, 1.0) if quick else C.V1_LEVELS
    present = present_classes(samples)
    rows, examples = [], {}
    for name, model in models.items():
        for s in levels:
            cm = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), np.int64)
            for i, (img, lab) in enumerate(samples):
                x = glare.add_sun_glare(img, s, glare.sun_v1(1000 + i, *img.shape[:2]))
                pred = data.predict({name: model}, [x])[name][0]
                cm += M.confusion(lab, pred)
                if i == 0 and name == "augmented":
                    examples[s] = (x, pred)
            rows.append({"model": name, "severity": s, "mIoU": M.miou(cm, present),
                         "safety_mIoU": float(np.nanmean(M.iou(cm)[list(C.SAFETY_CLASSES)])),
                         **class_columns(cm)})
            print(f"  v1 {name:9s} severity {s:.1f}  mIoU {rows[-1]['mIoU']:.3f}")
    write_csv(os.path.join(RESULTS, "v1", "metrics.csv"), rows)
    np.savez_compressed(os.path.join(RESULTS, "v1", "examples.npz"),
                        **{f"img_{s}": v[0] for s, v in examples.items()},
                        **{f"pred_{s}": v[1] for s, v in examples.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol", choices=["v1"])
    ap.add_argument("--quick", action="store_true", help="8 images, for a smoke test")
    a = ap.parse_args()
    pairs = data.kitti_val_split()
    if a.quick:
        pairs = pairs[:8]
    samples = data.load_samples(pairs)
    models = data.load_models()
    t0 = time.time()
    run_v1(samples, models, a.quick)
    print(f"done ({len(samples)} images, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
