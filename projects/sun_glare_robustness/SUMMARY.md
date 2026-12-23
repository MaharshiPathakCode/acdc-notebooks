# Sun glare and camera segmentation: one-page summary

Maharshi Pathak · December 2026 · Full report: [REPORT.md](REPORT.md)

**Question.** How much accuracy does a camera segmentation network lose when a low sun
shines into the lens, and does standard augmented training protect it?

**Learned.** Started from the RWTH ACDC course: two trained U-Nets (baseline and
augmented) on KITTI. Took the test protocol from published corruption benchmarks (five
severity levels, CD/rCD, ImageNet-C references) and the flare physics from Wu et al. 2021.

**Experimented.** Built a glare model in two steps. v1: bright core, halo, streaks and veil.
v2 adds a diffraction starburst from a dusty lens aperture, sensor noise, five sun positions
per image placed through the KITTI camera calibration, and 95 % confidence intervals. Two
problems on the way: a GPU compiler crash on label loading (fixed by moving that step to the
CPU) and a starburst too faint to see at first (strength raised from 40 to 2000, hand-tuned
within the physically plausible range).

**Applied.** Checked the setup first: clean accuracy matches RWTH's published values within
0.003 mIoU, and the refactored code reproduces the first runs. Then ran 60 test images,
5 levels, 5 sun positions, an ablation and a glare-near-a-car test.

**Results**

| | Baseline | Augmented |
|---|---|---|
| Clean mIoU | 0.347 | 0.380 |
| Accuracy kept under glare | 26 % | 62 % |
| Accuracy kept under brightness / contrast change | 59 % / 15 % | 81 % / 69 % |
| Cars found, glare at the car's border | 0 % | 10 % |
| Pedestrian IoU, clean to mildest glare | 0.04 to 0.00 | 0.25 to 0.04 |

![mIoU vs severity](results/figures/fig3_severity.png)

1. Without augmentation, mild glare already removes 60 % of the accuracy.
2. Augmentation more than doubles what is kept, but glare still hurts more than the global
   changes the augmentation was designed for.
3. The failures are misses: cars and pedestrians disappear into "road" or "sky".
4. The ablation shows the diffraction starburst does the most damage.

**Limits.** Synthetic glare with hand-tuned strength, 60 test images, one small model family.

**Next.** Train with glare and measure the gain; compare synthetic with real glare (GLARE
dataset); calibrate the severity scale in simulation against the contrast-loss-vs-angle
quantity a physical test bench measures (bench design not disclosed).
