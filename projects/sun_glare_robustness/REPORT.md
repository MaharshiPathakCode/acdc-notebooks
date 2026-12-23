# Sun glare and camera segmentation: report

Maharshi Pathak · December 2026 · One-page version: [SUMMARY.md](SUMMARY.md)

## 1. In short

I took the two segmentation networks from the RWTH ACDC course, added simulated low-sun
glare to the 60 KITTI validation images, and measured how much accuracy each one keeps.

- The baseline network keeps 26 % of its clean mIoU under glare. The mildest level already
  takes away 60 %.
- The network trained with brightness, contrast and noise augmentation keeps 62 %. That is
  less than it keeps under global brightness (81 %) or contrast (69 %) changes.
- Cars are the weak spot. When a flare ghost lands at the border of a car, the augmented
  model finds 10 % of cars; on the car, none.
- Before trusting any of this, I checked that the setup reproduces RWTH's published clean
  accuracy (0.347 / 0.380 here, 0.344 / 0.377 in the course notebook).

## 2. Learned: what the course and the papers gave me

The ACDC course (ika, RWTH Aachen) teaches camera segmentation with a U-Net on KITTI. It
ships two trained models: a baseline and one trained with photometric augmentation. The
course measures them on clean images only.

From the literature I took the parts I needed:

| Topic | What I took | Source |
|---|---|---|
| Corruption benchmarks | Five severity levels, results as mIoU kept, plus CD and relative CD with a reference model | Hendrycks & Dietterich 2019; Kamann & Rother 2020 |
| Flare physics | Glare adds up in linear light; a lens with dust and scratches makes a starburst that is the Fourier transform of its aperture | Wu et al. 2021 |
| Glare near objects | Place the glare at set distances from an object and count how often it is still found | Chen et al. 2021 |
| Real glare data | Training with glare doubled traffic-sign detection mAP (19.4 to 39.6) | Gray et al. 2023 (GLARE dataset) |

## 3. Experimented: two versions of the glare model

![Method](results/figures/fig1_method.png)
*Fig. 1. The simulated chain. The dashed block stands for a physical sun-glare test bench;
it is shown only as a block, its design is not part of this work.*

**v1, first try.** A glare field made of a bright core, a wide halo, two thin streaks and a
uniform veil, added in linear light and clipped. One random sun position per image, in the
upper part of the frame. Six severity values from 0 to 1.

**v2, closer to the papers.** v1 plus:

- a diffraction starburst computed from a dusty, scratched aperture at 620, 540 and 460 nm,
- sensor read noise with a new sigma for every image,
- five sun positions per image and severity, so 300 glare images per level,
- a 95 % bootstrap interval on every mIoU (1000 resamples over images),
- CD and rCD with the baseline as reference,
- ImageNet-C brightness and contrast on the same images, as a known yardstick.

**Where the sun goes.** In the first version the sun was dropped anywhere in the top 30 %
of the frame. That can put it below the real horizon, which a low sun cannot do. In v2 the
sun is placed from an elevation (2 to 14°) and azimuth (±35°) and projected through the
KITTI camera model. I read the focal length and principal point from 100 KITTI calibration
files (f = 707 to 722 px, cy = 173 to 185 px) and used f = 714, cx = 605, cy = 179.

**What went wrong on the way.**

- *The GPU crashed on label loading.* TensorFlow's JIT compiler failed on `tf.where` in the
  course's label decoder (`JIT compilation failed [Op:SelectV2]`) on Windows. I moved that
  one step to the CPU; the models still run on the GPU.
- *The starburst was invisible at first.* With a sun-to-scene ratio of 40 the pattern was
  too faint to see. Measured ratios for a camera exposed for the scene are roughly 1e3 to
  1e4, so I set 2000. That number is hand-tuned inside the plausible range, not measured.
- *The glare weights are hand-set.* Core, halo, streak and veil strengths were chosen by eye
  so that severity 1 looks like a strong low sun. All of them sit in `config.py` with that
  label.

## 4. Applied: checks before the numbers

| Check | Result |
|---|---|
| Clean mIoU against the RWTH notebook | 0.347 / 0.380 vs 0.344 / 0.377 |
| Split | Same as the course: shuffle seed 123, last 30 % (60 images) |
| v1 rerun after splitting the code into modules | Same numbers as the original single-file run (one value differs by 0.0001) |
| v2 with the old screen placement | 62.9 %, same as the original v2 run |
| Unit tests | 13 pass, among them: glare only brightens, sRGB round trip, a sun above the horizon lands above the horizon row, v2 with starburst and noise off equals v1, bootstrap interval contains the estimate |
| Reference corruptions | Brightness hurts less than contrast, the same order as Kamann & Rother |

## 5. Results

### 5.1 Accuracy under glare

![Severity](results/figures/fig3_severity.png)
*Fig. 2. mIoU against severity. Solid lines: v2 with 95 % band. Dotted: v1.*

| Level | Baseline mIoU [95 % CI] | Augmented mIoU [95 % CI] |
|---|---|---|
| Clean | 0.347 [0.302, 0.394] | 0.380 [0.333, 0.417] |
| 0.2 | 0.139 [0.129, 0.156] | 0.296 [0.263, 0.323] |
| 0.4 | 0.103 [0.097, 0.112] | 0.266 [0.236, 0.291] |
| 0.6 | 0.083 [0.078, 0.091] | 0.237 [0.212, 0.258] |
| 0.8 | 0.070 [0.065, 0.076] | 0.206 [0.184, 0.223] |
| 1.0 | 0.059 [0.055, 0.065] | 0.179 [0.161, 0.193] |

v2 is harder than v1 for the augmented model: it keeps 62.4 % instead of 70.8 %. At every
level the v1 value lies above the top of the v2 interval, so the drop is not noise. The
baseline stays at about 26 % in both, because it already fails at the mildest level.

### 5.2 Glare next to standard corruptions

![References](results/figures/fig4_references.png)
*Fig. 3. Share of clean mIoU kept, averaged over five levels.*

| Corruption | Model | mIoU kept | CD | rCD |
|---|---|---|---|---|
| Sun glare | baseline | 26.1 % | 100 % (ref.) | 100 % (ref.) |
| Sun glare | augmented | 62.4 % | 83.9 % | 55.7 % |
| Brightness (ImageNet-C) | augmented | 80.7 % | 87.3 % | 51.8 % |
| Contrast (ImageNet-C) | augmented | 69.1 % | 77.7 % | 39.6 % |

The augmentation was built for global brightness and contrast changes, and it handles those
better than glare. Glare is local and very bright, which is a different problem.

### 5.3 Which part of the glare does the damage (ablation)

![Ablation](results/figures/fig5_ablation.png)
*Fig. 4. One part of the v2 glare switched off at a time.*

| Variant | Baseline | Augmented |
|---|---|---|
| Full v2 glare | 26.1 % | 62.4 % |
| No starburst | 26.2 % | 66.1 % |
| No sensor noise | 26.4 % | 64.7 % |
| One sun position instead of five | 26.2 % | 64.3 % |
| Old screen placement | 26.5 % | 62.9 % |

The starburst costs the augmented model the most (3.7 points), then noise (2.3 points).
Using five sun positions instead of one gives a slightly lower and more stable number.
Placing the sun correctly above the horizon changes the result by only 0.5 points; it
matters for realism, not for the headline value. The baseline doesn't react to any of it.

### 5.4 Glare near a car

A direct low sun sits above the horizon, so it rarely covers a car in a KITTI frame. What
can land on a car is a flare ghost or a reflection. For this test I put the glare source
at set distances from the largest car in each image (R is half the car's larger side) at
severity 0.6. A car counts as found if at least half its pixels are labelled "car".

![Overlap](results/figures/fig6_overlap.png)
*Fig. 5. Cars found, with 95 % Wilson intervals (60 cars).*

| Glare source | Baseline | Augmented |
|---|---|---|
| None | 98 % (59/60) | 97 % (58/60) |
| 3R away | 0 % | 67 % (40/60) |
| At the border (1R) | 0 % | 10 % (6/60) |
| At the edge (0.5R) | 0 % | 3 % (2/60) |
| On the centre | 0 % | 0 % |

The failures are misses. The car merges into "road" or "sky", which for a driving function
means an obstacle that isn't there in the output.

### 5.5 Classes that matter for driving (augmented model)

![Classes](results/figures/fig7_classes.png)
*Fig. 6. IoU of road, person, car and traffic sign against severity.*

- Car IoU: 0.81 clean, 0.68 at 0.2, 0.44 at 1.0.
- Person IoU: 0.25 clean, 0.04 at 0.2. Pedestrians are nearly gone at the mildest level.
- Traffic light IoU: 0.54 clean, 0.35 at 0.2, 0.14 at 1.0.

### 5.6 Comparison with published numbers

![Comparison](results/figures/fig8_comparison.png)
*Fig. 7. mIoU kept: published (grey), v1 (open) and v2 (filled).*

| Source | Published | This work | Reading |
|---|---|---|---|
| RWTH ACDC notebook (same models, same split) | Clean mIoU 0.344 / 0.377 | 0.347 / 0.380 | Reproduced within 0.003 |
| Kamann & Rother 2020 (DeepLabv3+ Xception-71, Cityscapes) | Kept: brightness 86.5 %, contrast 74.7 % | 80.7 %, 69.1 % | Same order, about 6 points lower; they report that more accurate models also hold up better (78.6 vs 38.0 mIoU clean) |
| Gray et al. 2023, GLARE (real glare, sign detection) | Training with glare: mAP x2.0 | Augmentation: glare mIoU x2.6 | Same direction; different task and real vs synthetic glare |
| Chen et al. 2021 (synthetic glare on KITTI, YOLOv3) | Detection falls as glare reaches the object (figure only) | 97, 67, 10, 3, 0 % | Same trend |

## 6. Limits

- The glare is synthetic. Its shape follows the physics, but its strength is hand-tuned and
  nobody has compared it with real glare photos yet.
- 60 labelled test images. The clean interval is about ±0.045 wide.
- One small model family (U-Net, about 0.38 mIoU). Larger networks may hold up better.
- The car test uses pixel recall as a stand-in for box detection.
- Severity 0.2 to 1.0 is a model setting, not a measured luminance.

## 7. Next steps

1. Train with glare using Chen et al.'s settings (glare on 20 % of training images, at most
   half of any object covered) and see how much accuracy comes back.
2. Compare the v2 glare with real frames from the GLARE dataset, for example with FID.
3. Give the severity scale a physical meaning: sweep the sun angle in the model and record
   contrast loss against angle, the quantity a physical bench measures (Fig. 1). Bench
   access isn't available, so this would be an approximate calibration from simulation,
   to be checked against measured data later. ISO 18844 describes how flare is measured.
4. A small glare monitor that flags frames where segmentation can't be trusted, as
   proposed by Chen et al. and Yahiaoui et al.

## 8. Reproducing

Hardware: Intel i7-12700H, 16 GB RAM, NVIDIA RTX 3060 Laptop (6 GB). Software: Windows 11,
conda env from `environment.yml` (Python 3.10, TensorFlow 2.10.1, CUDA 11.2, cuDNN 8.1).
Commands are in the [README](README.md). Every random draw is seeded.

## References

1. C. Kamann and C. Rother, "Benchmarking the robustness of semantic segmentation models," CVPR 2020; IJCV 2021, doi:10.1007/s11263-020-01383-2.
2. D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," ICLR 2019, arXiv:1903.12261.
3. Y. Wu et al., "How to train neural networks for flare removal," ICCV 2021, arXiv:2011.12485.
4. Y. Chen, F. Liu and K. Pei, "Self-supervised sun glare detection CNN for self-aware autonomous driving," ML4AD Workshop, NeurIPS 2021.
5. N. Gray et al., "GLARE: A dataset for traffic sign detection in sun glare," IEEE T-ITS 2023, arXiv:2209.08716.
6. L. Yahiaoui et al., "Let the sunshine in: sun glare detection on automotive surround-view cameras," IS&T Electronic Imaging 2020.
7. A. Geiger, P. Lenz and R. Urtasun, "Are we ready for autonomous driving? The KITTI vision benchmark suite," CVPR 2012. Semantic labels: H. Alhaija et al., IJCV 2018.
8. Institute for Automotive Engineering (ika), RWTH Aachen University, ACDC notebooks (MIT licence), github.com/ika-rwth-aachen/acdc-notebooks.
