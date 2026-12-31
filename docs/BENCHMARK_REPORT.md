# Benchmark Report — Software-Complete Release

Generated from the reproducible commands in the README on 2026-12-30. All results are synthetic. They verify software behaviour and relative baseline behaviour; they do **not** estimate real factory performance.

## Reference-difference sanity benchmark

Protocol: 10 normal boards and 40 defective boards at 640x480, threshold 0.18, aligned synthetic reference.

| Defect | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Missing component | 1.000 | 0.814 | 0.897 | 0.814 |
| Solder bridge | 0.901 | 0.995 | 0.945 | 0.896 |
| Scratch | 0.913 | 0.991 | 0.949 | 0.905 |
| Burn mark | 0.988 | 0.877 | 0.915 | 0.867 |

- Defective-board detection: **40/40**
- Normal false positives: **0/10**

## Normal-only model comparison (pipeline sanity check)

Protocol: one synthetic board product, 12 normal camera/lighting variants for training, 40 test images (8 normal and 8 per defect), 320x240, patch size 16. Training and test augmentation seeds are disjoint.

| Model | Supervision | Image AUROC (sanity check) | Image AP | Pixel AUROC | Pixel AUPRO | Best pixel F1 |
|---|---|---:|---:|---:|---:|---:|
| PatchCore-lite | none (normal-only) | 1.000 | 1.000 | 0.981 | 0.937 | 0.564 |
| PaDiM | none (normal-only) | 1.000 | 1.000 | 0.901 | 0.671 | 0.209 |
| Prototype residual | none (normal-only) | 1.000 | 1.000 | 0.964 | 0.906 | 0.528 |

Interpretation: image-level AUROC 1.000 is a **pipeline sanity check** — separation is trivial in this controlled same-product synthetic setting. Pixel localization is the discriminating metric. PatchCore-lite localizes best, prototype residual is close, and the compact PaDiM implementation is weakest at pixel level. Best-F1 thresholds are diagnostic values selected on the benchmark set, not deployment thresholds.

## Robustness

Protocol: 24 defective boards at 320x240 under controlled perturbations.

| Condition | Detection rate | Mean pixel F1 |
|---|---:|---:|
| Clean | 1.000 | 0.941 |
| Lighting change | 1.000 | 0.937 |
| Gaussian noise | 1.000 | 0.936 |
| Blur | 1.000 | 0.154 |
| 6 px shift | 1.000 | 0.100 |
| 2 degree rotation | 1.000 | 0.117 |
| Perspective warp | 1.000 | 0.090 |
| 6 px shift + phase alignment | 1.000 | 0.679 |

Detection remains high because misalignment itself creates large differences. Localization collapses without alignment, which is the important failure mode. Phase-correlation alignment recovers much of the localization quality. A production camera still needs a fixed mount, fiducials, and perspective correction.

## Latency on the development environment

320x240 images, 30 repeats after warm-up. These numbers describe the current execution environment only, not Raspberry Pi or ESP32 hardware.

| Method | Mean ms | p95 ms | FPS at mean |
|---|---:|---:|---:|
| Reference difference | 7.60 | 7.88 | 131.5 |
| PatchCore-lite | 24.65 | 26.46 | 40.6 |
| PaDiM | 17.49 | 18.27 | 57.2 |
| Prototype residual | 17.51 | 18.34 | 57.1 |

## Reproduction

```bash
pcb-inspector evaluate --samples-per-defect 10 --output outputs/evaluation.json
pcb-inspector benchmark-models --train-normal 12 --test-per-class 8 --output outputs/model-benchmark.json
pcb-inspector robustness --samples-per-defect 6 --output outputs/robustness.json
pcb-inspector latency --repeats 30 --output outputs/latency.json
pcb-inspector failure-gallery --output assets/failure-gallery.png
```
