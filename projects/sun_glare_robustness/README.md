# Sun glare and camera segmentation

What happens to a road-scene segmentation network when a low sun shines into the camera?
This project adds simulated sun glare to KITTI images and measures how much accuracy two
pre-trained U-Nets from the RWTH ACDC course keep.

Write-up: [REPORT.md](REPORT.md) (full) · [SUMMARY.md](SUMMARY.md) (one page)

![Example frames](results/figures/fig2_examples.png)
*Same frame, clean and with glare at severity 0.4 and 1.0, next to the augmented model's
prediction. At 1.0 the road class spreads into the glare region.*

## Main results (60 KITTI validation images, 5 sun positions per image)

| | Baseline U-Net | Augmented U-Net |
|---|---|---|
| Clean mIoU (RWTH notebook value) | 0.347 (0.344) | 0.380 (0.377) |
| mIoU kept under glare, levels 1 to 5 | 26.1 % | 62.4 % |
| mIoU kept under ImageNet-C brightness / contrast | 59.2 % / 14.7 % | 80.7 % / 69.1 % |
| Cars found with glare 3R / 1R / 0.5R from the car | 0 / 0 / 0 % | 67 / 10 / 3 % |

![mIoU vs severity](results/figures/fig3_severity.png)
*mIoU against glare severity. Solid: v2 with 95 % bootstrap band. Dotted: the first
version (v1), one sun position per image and no starburst or noise.*

![Cars found](results/figures/fig6_overlap.png)
*Share of cars still found (at least half their pixels labelled "car") as a flare ghost
moves onto the car. Error bars: 95 % Wilson intervals.*

All eight figures, as PDF and PNG, are in [results/figures/](results/figures/).

## How it works

```
config.py      every constant, with a note on where it comes from (measured or hand-set)
data.py        KITTI split (same as the course), label loading, the two RWTH models
glare.py       glare model: veil, halo, streaks, diffraction starburst, sensor noise
metrics.py     confusion matrix, mIoU, bootstrap interval, CD / rCD
benchmark.py   v1 and v2 experiments and the ablation, writes CSV files to results/
overlap.py     glare-near-a-car test
plots.py       IEEE-format figures (SciencePlots)
compare.py     v1 / v2 / published numbers side by side
tests/         unit tests for the glare model and the metrics
```

The sun position comes from the KITTI camera calibration: a sun at elevation 2 to 14° and
azimuth ±35° is projected through the pinhole model, so it always lands above the horizon.

## Parameters

All of them live in [config.py](config.py). The table says which ones come from data and
which ones were set by eye.

| Parameter | Value | Where it comes from |
|---|---|---|
| Focal length, principal point | f = 714 px, cx = 605, cy = 179 | Mean of 100 KITTI calibration files (f 707 to 722) |
| Sun elevation / azimuth | 2 to 14° / ±35° | Low-sun case inside the KITTI field of view (about 82° wide) |
| Severity levels | 0.2, 0.4, 0.6, 0.8, 1.0 | Five levels, as in ImageNet-C and Kamann & Rother |
| Sun positions per image | 5 | Chosen; the ablation shows 1 vs 5 changes the result by 1.9 points |
| Veil core, halo, streaks, global veil | see config.py | Hand-set; shapes follow a glare spread function, weights do not |
| Sun-to-scene ratio (starburst) | 2000 | Hand-tuned inside the 1e3 to 1e4 range; 40 was invisible |
| Starburst wavelengths | 620 / 540 / 460 nm | R, G, B; pattern from the lens aperture (Wu et al. 2021) |
| Sensor noise | sigma = 0.01 x sqrt(chi2(1)) per image | Follows Wu et al. 2021 |
| Brightness / contrast references | ImageNet-C constants | Hendrycks & Dietterich 2019 |
| Car found | at least 50 % of its pixels labelled "car" | Pixel stand-in for the box test of Chen et al. 2021 |
| Bootstrap | 1000 resamples over images | Standard 95 % percentile interval |

## Output files

| File | Content |
|---|---|
| `results/v1/metrics.csv` | v1: mIoU, safety mIoU and per-class IoU for each model and severity |
| `results/v2/metrics.csv` | v2: the same plus 95 % interval, for glare, brightness and contrast |
| `results/v2/summary.csv` | mIoU kept, CD and rCD per model and corruption |
| `results/v2/overlap.csv` | cars found per glare distance, with Wilson interval |
| `results/ablation/<variant>/` | `metrics.csv` and `summary.csv` for each ablation variant |
| `results/comparison.csv` | v1, v2 and published numbers side by side |
| `results/figures/` | Fig. 1 to 8, PDF and PNG |

## Running it

Needs the course repository around it (the models and the KITTI images live in
`section_2_sensor_data_processing/`).

```bash
conda env create -f environment.yml
conda activate acdc
python -m pytest tests            # 13 tests
python benchmark.py v1            # results/v1/
python benchmark.py v2            # results/v2/  (glare, brightness, contrast)
python benchmark.py v2 --ablation # results/ablation/
python overlap.py                 # results/v2/overlap.csv
python plots.py                   # results/figures/
python compare.py                 # results/comparison.csv
```

`--quick` runs 8 images as a smoke test. On Windows, TensorFlow's GPU JIT fails on the
label decoding step (`JIT compilation failed [Op:SelectV2]`), so `data.py` runs that step
on the CPU.

## Notes

- KITTI images and labels: CC BY-NC-SA 3.0 (Geiger et al. 2012; semantic labels by
  Alhaija et al. 2018). Figures that show KITTI frames carry the same licence.
- Models and course code: ika, RWTH Aachen University, MIT licence.
- The method figure shows a physical sun-glare test bench as a plain block. Its design is
  not published here.
