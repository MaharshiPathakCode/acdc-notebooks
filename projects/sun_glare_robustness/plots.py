"""Figures in IEEE format (SciencePlots 'science' + 'ieee' styles, Times, 8 pt).

Single-column figures are 3.5 in wide, double-column 7.16 in. Each figure is saved as a
vector PDF (for a paper) and a 600 dpi PNG (for the README) in results/figures/.

    python plots.py
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the styles)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
COL1, COL2 = 3.5, 7.16

plt.style.use(["science", "ieee", "no-latex"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"],
                     "savefig.dpi": 600, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.4, "legend.frameon": False})

# Two models, so two hues; checked for colour-blind separation. Marker and line style differ
# as well, so the curves stay apart in a greyscale print.
STYLE = {"baseline": dict(color="#0C5DA5", marker="o", ls="--", label="Baseline"),
         "augmented": dict(color="#E0611F", marker="s", ls="-", label="Augmented")}
REF_GREY = "#6E6E6E"


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def save(fig, name, dpi=600):
    """Line art at 600 dpi; photos at 300 dpi (the IEEE minimum for halftones)."""
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print("  wrote", name)


# ---- Fig. 1: method ------------------------------------------------------------------------

def fig_method():
    fig, ax = plt.subplots(figsize=(COL2, 1.6))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.8)
    steps = [("Light source", "sun from elevation\nand azimuth (KITTI\ncalibration)"),
             ("Optics", "veiling glare, halo,\nstreaks, diffraction\nstarburst"),
             ("Sensor", "linear-light sum,\nclipping, read\nnoise"),
             ("Perception", "RWTH U-Net,\nbaseline and\naugmented"),
             ("Metrics", "mIoU with 95 % CI,\nCD / rCD, car\nfound rate")]
    w, gap = 1.7, 0.33
    for i, (title, body) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.25), w, 1.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec="black", lw=0.6))
        ax.text(x + w / 2, 2.42, f"{i + 1}. {title}", ha="center", va="center", fontsize=7.5,
                weight="bold")
        ax.text(x + w / 2, 1.8, body, ha="center", va="center", fontsize=6.5, linespacing=1.15)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, 1.97), (x + w + gap - 0.03, 1.97),
                                         arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black"))
    # equivalent hardware chain: shown as a block only, its design is not disclosed
    x0, x1 = 0.1, 0.1 + 2 * (w + gap) + w
    ax.add_patch(FancyBboxPatch((x0, 0.08), x1 - x0, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#F2F2F2", ec=REF_GREY, lw=0.6, ls="--"))
    ax.text((x0 + x1) / 2, 0.48, "Physical test bench (sun simulator in front of a camera; design not "
            "disclosed).\nIts measured contrast loss vs. sun angle could later calibrate steps 1-3.",
            ha="center", va="center", fontsize=6.5, color="#333333")
    for xa in (x0 + w / 2, x1 - w / 2):
        ax.plot([xa, xa], [0.9, 1.23], ls="--", lw=0.7, color=REF_GREY)
    save(fig, "fig1_method")


# ---- Fig. 2: examples ----------------------------------------------------------------------

def label_colours():
    from data import SEC2  # noqa: F401  (puts the course utilities on sys.path)
    from segmentation_utils.image_segmentation_utils import rgb_to_class_id
    lut = np.zeros((C.NUM_CLASSES, 3), np.uint8)
    for rgb, cid in rgb_to_class_id.items():
        lut[cid] = rgb
    return lut


def fig_examples():
    ex = np.load(os.path.join(RES, "v2", "examples.npz"))
    lut = label_colours()
    levels = [0.0, 0.4, 1.0]
    fig, axes = plt.subplots(len(levels), 2, figsize=(COL2, 3.25), gridspec_kw=dict(wspace=0.02, hspace=0.04))
    for r, s in enumerate(levels):
        axes[r, 0].imshow(ex[f"img_{s}"])
        axes[r, 1].imshow(lut[ex[f"pred_{s}"]])
        axes[r, 0].set_ylabel("clean" if s == 0 else f"severity {s:.1f}", fontsize=7)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    axes[0, 0].set_title("Input", fontsize=8)
    axes[0, 1].set_title("Augmented model prediction", fontsize=8)
    save(fig, "fig2_examples", dpi=300)


# ---- Fig. 3: mIoU vs severity --------------------------------------------------------------

def fig_severity():
    v1 = read(os.path.join(RES, "v1", "metrics.csv"))
    v2 = read(os.path.join(RES, "v2", "metrics.csv"))
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    for n, st in STYLE.items():
        r2 = sorted([r for r in v2 if r["model"] == n and r["corruption"] in ("clean", "glare")],
                    key=lambda r: r["level"])
        x = [r["level"] for r in r2]
        ax.fill_between(x, [r["ci_low"] for r in r2], [r["ci_high"] for r in r2],
                        color=st["color"], alpha=0.18, lw=0)
        ax.plot(x, [r["mIoU"] for r in r2], color=st["color"], marker=st["marker"], ls=st["ls"],
                ms=3.5, lw=1.0, label=f"{st['label']}, v2")
        r1 = sorted([r for r in v1 if r["model"] == n], key=lambda r: r["severity"])
        ax.plot([r["severity"] for r in r1], [r["mIoU"] for r in r1], color=st["color"],
                marker=st["marker"], mfc="white", ls=":", ms=3, lw=0.7, alpha=0.8,
                label=f"{st['label']}, v1")
    ax.set_xlabel("Glare severity")
    ax.set_ylabel("mIoU")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 0.42)
    ax.legend(ncol=2, fontsize=6.5, loc="upper right")
    save(fig, "fig3_severity")


# ---- Fig. 4: glare next to ImageNet-C references -------------------------------------------

def bar_pair(ax, cats, values, xlabels):
    x = np.arange(len(cats))
    for j, (n, st) in enumerate(STYLE.items()):
        vals = [values[(n, c)] for c in cats]
        b = ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=st["color"], label=st["label"],
                   hatch="////" if n == "baseline" else None, edgecolor="white", lw=0.3)
        ax.bar_label(b, fmt="%.0f", fontsize=6, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.grid(axis="x", visible=False)


def fig_references():
    s = read(os.path.join(RES, "v2", "summary.csv"))
    vals = {(r["model"], r["corruption"]): r["retention_pct"] for r in s}
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    bar_pair(ax, ["glare", "brightness", "contrast"], vals,
             ["Sun glare\n(this work)", "Brightness\n(ImageNet-C)", "Contrast\n(ImageNet-C)"])
    ax.set_ylabel("mIoU retained (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig4_references")


# ---- Fig. 5: ablation ----------------------------------------------------------------------

ABLATION = [("full", "Full glare (v2)"), ("no_starburst", "No starburst"), ("no_noise", "No noise"),
            ("one_position", "1 sun position"), ("screen_placement", "Screen placement (v1)")]


def fig_ablation():
    vals, names = {}, []
    for key, label in ABLATION:
        p = (os.path.join(RES, "v2", "summary.csv") if key == "full"
             else os.path.join(RES, "ablation", key, "summary.csv"))
        if not os.path.exists(p):
            continue
        for r in read(p):
            if r["corruption"] == "glare":
                vals[(r["model"], label)] = r["retention_pct"]
        names.append(label)
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    y = np.arange(len(names))[::-1]
    for j, (n, st) in enumerate(STYLE.items()):
        v = [vals[(n, k)] for k in names]
        b = ax.barh(y + (0.5 - j) * 0.36, v, 0.34, color=st["color"], label=st["label"],
                    hatch="////" if n == "baseline" else None, edgecolor="white", lw=0.3)
        ax.bar_label(b, fmt="%.1f", fontsize=6, padding=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("mIoU retained under glare (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig5_ablation")


# ---- Fig. 6: glare overlap test ------------------------------------------------------------

def fig_overlap():
    rows = read(os.path.join(RES, "v2", "overlap.csv"))
    order = ["no glare"] + [d for d, _ in C.OVERLAP_DISTANCES]
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    x = np.arange(len(order))
    for j, (n, st) in enumerate(STYLE.items()):
        rr = {r["placement"]: r for r in rows if r["model"] == n}
        p = np.array([100 * rr[k]["rate"] for k in order])
        err = np.array([[100 * (rr[k]["rate"] - rr[k]["ci_low"]) for k in order],
                        [100 * (rr[k]["ci_high"] - rr[k]["rate"]) for k in order]])
        ax.errorbar(x + (j - 0.5) * 0.12, p, yerr=err, color=st["color"], marker=st["marker"],
                    ls=st["ls"], ms=3.5, lw=1.0, capsize=2, elinewidth=0.6, label=st["label"])
    n_cars = int(rows[0]["n_cars"])
    ax.set_xticks(x)
    ax.set_xticklabels(["none", "3R", "1R", "0.5R", "centre"])
    ax.set_xlabel(f"Glare source distance from car centre ({n_cars} cars)")
    ax.set_ylabel("Cars found (%)")
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig6_overlap")


# ---- Fig. 7: safety classes ----------------------------------------------------------------

def fig_classes():
    rows = read(os.path.join(RES, "v2", "metrics.csv"))
    cls = [C.CLASS_NAMES[c] for c in C.SAFETY_CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.0), sharey=True)
    for ax, n in zip(axes, STYLE):
        rr = sorted([r for r in rows if r["model"] == n and r["corruption"] in ("clean", "glare")],
                    key=lambda r: r["level"])
        for k, (c, mk) in enumerate(zip(cls, ["o", "s", "^", "D"])):
            ax.plot([r["level"] for r in rr], [r[f"IoU_{c}"] for r in rr], marker=mk, ms=3,
                    lw=0.9, color=str(0.1 + 0.22 * k), label=c)
        ax.set_title(STYLE[n]["label"], fontsize=8)
        ax.set_xlabel("Glare severity")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("IoU")
    axes[1].legend(fontsize=6, loc="upper right")
    save(fig, "fig7_classes")


def main():
    fig_method()
    fig_severity()
    fig_references()
    fig_classes()
    if os.path.exists(os.path.join(RES, "v2", "examples.npz")):
        fig_examples()
    if os.path.exists(os.path.join(RES, "v2", "overlap.csv")):
        fig_overlap()
    fig_ablation()


if __name__ == "__main__":
    main()
