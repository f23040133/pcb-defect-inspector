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

## Status

Loader, summary CLI and tests are implemented. Dataset download and the
first benchmark run are the next session's task.
