"""Runs the glare experiments and writes CSV files to results/.

    python benchmark.py v1            # first study: 6 levels, 1 sun position per image
    python benchmark.py v2            # 5 levels, 5 calibrated sun positions, CIs, CD/rCD,
                                      # plus ImageNet-C brightness and contrast as references
    python benchmark.py v2 --ablation # glare with one part switched off at a time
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


# ---- v2 ------------------------------------------------------------------------------------

VARIANTS = {  # which glare parts are switched on; all but "full" are ablations
    "full": dict(starburst=True, noise=True, positions=C.SUN_POSITIONS, placement="angles"),
    "no_starburst": dict(starburst=False, noise=True, positions=C.SUN_POSITIONS, placement="angles"),
    "no_noise": dict(starburst=True, noise=False, positions=C.SUN_POSITIONS, placement="angles"),
    "one_position": dict(starburst=True, noise=True, positions=1, placement="angles"),
    "screen_placement": dict(starburst=True, noise=True, positions=C.SUN_POSITIONS, placement="screen"),
}


def imagenet_c_brightness(image, c):
    from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
    hsv = rgb_to_hsv(image / 255.0)
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return np.round(hsv_to_rgb(hsv) * 255).astype(np.uint8)


def imagenet_c_contrast(image, c):
    x = image / 255.0
    m = x.mean(axis=(0, 1), keepdims=True)
    return np.round(np.clip((x - m) * c + m, 0, 1) * 255).astype(np.uint8)


def glare_versions(img, i, level, v, psfs, sigmas):
    """All glare renderings of image i at one level for variant v (one per sun position)."""
    out = []
    for k in range(v["positions"]):
        seed = 1000 + 97 * k + i
        sun = glare.sun_v2(seed, *img.shape[:2]) if v["placement"] == "angles" else glare.sun_v1(seed, *img.shape[:2])
        out.append(glare.add_sun_glare_v2(img, level, sun,
                                          psf=psfs[k] if v["starburst"] else None,
                                          noise_sigma=sigmas[i, k] if v["noise"] else 0.0,
                                          noise_seed=7 * i + k))
    return out


def run_v2(samples, models, variant="full", refs=True, quick=False):
    v = dict(VARIANTS[variant])
    levels = (0.2, 1.0) if quick else C.SEVERITY_LEVELS
    if quick:
        v["positions"] = min(v["positions"], 2)
    present = present_classes(samples)
    psfs = [glare.starburst_psf(100 + k) for k in range(C.SUN_POSITIONS)]
    rng = np.random.default_rng(2026)
    sigmas = C.NOISE_SIGMA_SCALE * np.sqrt(rng.chisquare(1, (len(samples), C.SUN_POSITIONS)))

    conds = [("clean", 0.0)] + [("glare", s) for s in levels]
    if refs:
        conds += [("brightness", c) for c in C.BRIGHTNESS_C] + [("contrast", c) for c in C.CONTRAST_C]
    per_img = {(n, k, s): np.zeros((len(samples), C.NUM_CLASSES, C.NUM_CLASSES), np.int64)
               for n in models for k, s in conds}
    examples = {}
    t0 = time.time()
    for i, (img, lab) in enumerate(samples):
        for kind, s in conds:
            if kind == "glare":
                batch = glare_versions(img, i, s, v, psfs, sigmas)
            elif kind == "brightness":
                batch = [imagenet_c_brightness(img, s)]
            elif kind == "contrast":
                batch = [imagenet_c_contrast(img, s)]
            else:
                batch = [img]
            preds = data.predict(models, batch)
            for n, pr in preds.items():
                for b in pr:
                    per_img[(n, kind, s)][i] += M.confusion(lab, b)
            if i == 0 and kind in ("clean", "glare"):
                examples[s] = (batch[0], preds["augmented"][0])
        if i % 15 == 0:
            print(f"  {variant}: image {i + 1}/{len(samples)} ({time.time() - t0:.0f} s)")

    rows = []
    for (n, kind, s), pic in per_img.items():
        cm = pic.sum(0)
        lo, hi = M.bootstrap_ci(pic, present, n=200 if quick else C.BOOTSTRAP_RESAMPLES)
        rows.append({"model": n, "corruption": kind, "level": s, "mIoU": M.miou(cm, present),
                     "ci_low": lo, "ci_high": hi,
                     "safety_mIoU": float(np.nanmean(M.iou(cm)[list(C.SAFETY_CLASSES)])),
                     **class_columns(cm)})

    def get(n, kind, s):
        return next(r["mIoU"] for r in rows if r["model"] == n and r["corruption"] == kind and r["level"] == s)

    summary = []
    for kind, lv in [("glare", levels), ("brightness", C.BRIGHTNESS_C), ("contrast", C.CONTRAST_C)]:
        if (next(iter(models)), kind, lv[0]) not in per_img:
            continue
        ref = [get("baseline", kind, s) for s in lv]
        for n in models:
            m = [get(n, kind, s) for s in lv]
            cd, rcd = M.cd_rcd(m, ref, get(n, "clean", 0.0), get("baseline", "clean", 0.0))
            summary.append({"variant": variant, "model": n, "corruption": kind,
                            "clean_mIoU": get(n, "clean", 0.0), "mean_mIoU": float(np.mean(m)),
                            "retention_pct": 100 * float(np.mean(m)) / get(n, "clean", 0.0),
                            "CD_pct": cd, "rCD_pct": rcd})
            print(f"  {variant:16s} {n:9s} {kind:10s} retention {summary[-1]['retention_pct']:5.1f} %"
                  f"  CD {cd:5.1f} %  rCD {rcd:5.1f} %")

    folder = os.path.join(RESULTS, "v2") if variant == "full" else os.path.join(RESULTS, "ablation", variant)
    write_csv(os.path.join(folder, "metrics.csv"), rows)
    write_csv(os.path.join(folder, "summary.csv"), summary)
    if variant == "full":
        np.savez_compressed(os.path.join(folder, "examples.npz"),
                            **{f"img_{s}": e[0] for s, e in examples.items()},
                            **{f"pred_{s}": e[1] for s, e in examples.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol", choices=["v1", "v2"])
    ap.add_argument("--quick", action="store_true", help="8 images, for a smoke test")
    ap.add_argument("--ablation", action="store_true",
                    help="v2 only: run every variant except 'full', glare only, into results/ablation/")
    a = ap.parse_args()
    pairs = data.kitti_val_split()
    if a.quick:
        pairs = pairs[:8]
    samples = data.load_samples(pairs)
    models = data.load_models()
    t0 = time.time()
    if a.protocol == "v1":
        run_v1(samples, models, a.quick)
    elif a.ablation:
        for name in VARIANTS:
            if name != "full":
                run_v2(samples, models, name, refs=False, quick=a.quick)
    else:
        run_v2(samples, models, "full", refs=True, quick=a.quick)
    print(f"done ({len(samples)} images, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
