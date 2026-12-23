"""Puts the two runs (v1, v2) next to published numbers and writes results/comparison.csv
plus Fig. 8.

The published values are copied by hand from the papers. They come from other models, other
datasets and, for GLARE, another task, so the comparison checks direction and ranking, not
equality.

    python compare.py
"""

import csv
import os

import numpy as np

import plots as P

PUBLISHED = {
    # RWTH ika, ACDC course notebook (expected output): same U-Nets, same KITTI split
    "rwth_clean_mIoU": {"baseline": 0.3437, "augmented": 0.3771},
    # Kamann & Rother, CVPR 2020, Table 2: DeepLabv3+ Xception-71 on Cityscapes,
    # mIoU (%) averaged over the 5 severity levels
    "kamann_xc71": {"clean": 78.6, "brightness": 68.0, "contrast": 58.7, "fog": 64.1,
                    "spatter": 50.4},
    # Gray et al., GLARE dataset, IEEE T-ITS 2023: mAP on real sun-glare test images
    "glare_tits2023_map": {"trained_without_glare": 19.4, "trained_with_glare": 39.6},
}


def v1_numbers():
    rows = P.read(os.path.join(P.RES, "v1", "metrics.csv"))
    out = {}
    for n in P.STYLE:
        rr = sorted([r for r in rows if r["model"] == n], key=lambda r: r["severity"])
        out[n] = {"clean": rr[0]["mIoU"], "glare_mean": float(np.mean([r["mIoU"] for r in rr[1:]]))}
        out[n]["glare_ret"] = 100 * out[n]["glare_mean"] / out[n]["clean"]
    return out


def v2_numbers():
    s = P.read(os.path.join(P.RES, "v2", "summary.csv"))
    out = {}
    for n in P.STYLE:
        rr = {r["corruption"]: r for r in s if r["model"] == n}
        out[n] = {"clean": rr["glare"]["clean_mIoU"], "glare_mean": rr["glare"]["mean_mIoU"],
                  **{f"{k}_ret": rr[k]["retention_pct"] for k in ("glare", "brightness", "contrast")}}
    return out


def build_table(v1, v2):
    k = PUBLISHED["kamann_xc71"]
    g = PUBLISHED["glare_tits2023_map"]
    rows = []
    for n in P.STYLE:
        rows.append({"quantity": f"clean mIoU, {n}", "source": "RWTH ika notebook",
                     "published": PUBLISHED["rwth_clean_mIoU"][n], "v1": v1[n]["clean"],
                     "v2": v2[n]["clean"], "note": "same model and split, should match"})
    for c in ("brightness", "contrast"):
        rows.append({"quantity": f"{c} retention %, augmented", "source": "Kamann & Rother 2020",
                     "published": 100 * k[c] / k["clean"], "v1": "", "v2": v2["augmented"][f"{c}_ret"],
                     "note": "different model (Xception-71) and data (Cityscapes)"})
    rows.append({"quantity": "glare retention %, augmented", "source": "none (nearest: fog, spatter)",
                 "published": "", "v1": v1["augmented"]["glare_ret"], "v2": v2["augmented"]["glare_ret"],
                 "note": f"fog {100 * k['fog'] / k['clean']:.1f} %, spatter {100 * k['spatter'] / k['clean']:.1f} %"})
    rows.append({"quantity": "gain from glare-aware training (x)", "source": "GLARE, IEEE T-ITS 2023",
                 "published": g["trained_with_glare"] / g["trained_without_glare"],
                 "v1": v1["augmented"]["glare_mean"] / v1["baseline"]["glare_mean"],
                 "v2": v2["augmented"]["glare_mean"] / v2["baseline"]["glare_mean"],
                 "note": "detection mAP on real glare vs segmentation mIoU on synthetic glare"})
    return rows


def fig_comparison(v1, v2):
    k = PUBLISHED["kamann_xc71"]
    items = [("Brightness", 100 * k["brightness"] / k["clean"], None, "brightness_ret"),
             ("Contrast", 100 * k["contrast"] / k["clean"], None, "contrast_ret"),
             ("Sun glare", None, "glare_ret", "glare_ret")]
    fig, ax = P.plt.subplots(figsize=(P.COL1, 2.3))
    y = np.arange(len(items))[::-1]
    for yi, (lab, pub, k1, k2) in zip(y, items):
        if pub is not None:
            ax.plot(pub, yi + 0.27, marker="D", ms=4, color=P.REF_GREY, ls="none",
                    label="Published (Kamann & Rother)" if lab == "Brightness" else None)
        for n, st in P.STYLE.items():
            dy = 0.1 if n == "augmented" else -0.18
            ax.plot(v2[n][k2], yi + dy, marker=st["marker"], ms=4, color=st["color"], ls="none",
                    label=f"{st['label']}, v2" if lab == "Brightness" else None)
            if k1:
                ax.plot(v1[n][k1], yi + dy - 0.1, marker=st["marker"], ms=4, mfc="white",
                        color=st["color"], ls="none", label=f"{st['label']}, v1")
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlim(0, 100)
    ax.set_xlabel("mIoU retained (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
              handletextpad=0.2, columnspacing=0.8)
    P.save(fig, "fig8_comparison")


def main():
    v1, v2 = v1_numbers(), v2_numbers()
    rows = build_table(v1, v2)
    path = os.path.join(P.RES, "comparison.csv")
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({kk: (f"{v:.4f}" if isinstance(v, float) else v) for kk, v in r.items()})
            print(f"  {r['quantity']:38s} published {r['published']!s:>8.8}  v1 {r['v1']!s:>8.8}  v2 {r['v2']!s:>8.8}")
    fig_comparison(v1, v2)


if __name__ == "__main__":
    main()
