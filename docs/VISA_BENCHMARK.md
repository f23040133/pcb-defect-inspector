# VisA PCB Benchmark Protocol

## Dataset

VisA (Visual Anomaly) by Amazon Science, released under **CC BY 4.0**
(Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly
Detection and Segmentation*, ECCV 2022). Official source:
https://github.com/amazon-science/spot-diff

The four PCB categories (pcb1–pcb4) each contain about 1,000 normal and
100 anomalous images with pixel-level defect masks. Unlike DeepPCB, there
is no aligned template image, so this benchmark tests normal-only anomaly
detection rather than reference differencing.

The dataset is not bundled with this repository. Download it from the
official source and point the tools at the local copy:

```bash
pcb-inspector inspect-visa --root data/VisA_pytorch/1cls
```

Both the original Amazon layout (`pcb1/Data/Images/Normal|Anomaly`) and
the reorganised one-class layout (`pcb1/train/good`, `pcb1/test/good|bad`,
`pcb1/ground_truth/bad`) are supported by the loader.

## Planned protocol

- One-class setup per PCB category: train on normal images only.
- Methods: PatchCore-lite, PaDiM, prototype residual, DINOv2 PatchCore.
- Metrics: image AUROC/AP, pixel AUROC, AUPRO, best pixel F1 (diagnostic),
  latency per image.
- Report per-category and mean results; never tune thresholds on the test
  split and call it unbiased.
- Attribute VisA (CC BY 4.0) in every report that uses it.

## Results (2026-12-31)

Normal-only DINOv2 PatchCore: 100 normal training images per category
(seeded random 4,096-token coreset), 2x2 tiling, official one-class test
split (100 normal + 100 anomalous per category; pcb3/pcb4 have 101 test
normals). Pixel metrics at 128x128; best pixel F1 is diagnostic.

| Category | Image AUROC | Image AP | Pixel AUROC | AUPRO | Best pixel F1 (diagnostic) |
|---|---:|---:|---:|---:|---:|
| pcb1 | 0.908 | 0.880 | 0.980 | 0.819 | 0.709 |
| pcb2 | 0.750 | 0.706 | 0.893 | 0.615 | 0.228 |
| pcb3 | 0.881 | 0.890 | 0.942 | 0.647 | 0.371 |
| pcb4 | 0.970 | 0.960 | 0.945 | 0.782 | 0.346 |
| **Mean** | **0.877** | **0.859** | **0.940** | **0.716** | **0.413** |

Latency about 700 ms/image in the development environment. pcb2 is the
hardest category for this configuration. Full JSON:
`docs/results/visa-benchmark.json`. Reproduce:

```bash
pcb-inspector benchmark-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --train-limit 100 --tiles 2
```

Dataset counts verified locally: pcb1 1,004 normal/100 anomaly, pcb2
1,001/100, pcb3 1,006/100, pcb4 1,005/100, all anomalies with masks.
VisA is CC BY 4.0 (Amazon Science); attribute it in any reuse.
