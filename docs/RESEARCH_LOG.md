# Research Log

## 2026-12-30 — Project launch

### Motivation

Industrial anomaly detection is usually evaluated on generic textures and manufactured objects. PCB inspection adds a distinctive structure: traces, pads, repeated components, silkscreen, and electrically meaningful defects. This project connects that structure with Myan Uddin's research on industrial visual anomaly detection and his interest in embedded systems.

### Initial question

Can a reproducible synthetic PCB environment support the full research loop—defect generation, anomaly localization, evaluation, visualization, and eventual edge deployment—before real factory data is available?

### MVP implemented

- Deterministic synthetic PCB layouts
- Four defect families with exact masks
- Aligned-reference colour-difference detector
- Heatmap, bounding boxes, CLI, tests, CI, and evaluation harness

### First synthetic sanity benchmark

Command:

```bash
pcb-inspector evaluate --samples-per-defect 10
```

Result over 10 normal and 40 defective boards:

- Normal false positives: **0 / 10**
- Defective boards detected: **40 / 40**
- Mean pixel F1 by defect:
  - missing component: **0.898**
  - solder bridge: **0.944**
  - scratch: **0.947**
  - burn mark: **0.916**

An early scoring rule based on the 99.5th percentile missed small defects covering less than 0.5% of the board. The score was changed to the mean of the 256 strongest heatmap pixels, which is still more stable than a single-pixel maximum but does not erase small defects.

### Interpretation boundary

The first benchmark uses perfectly aligned synthetic reference/defect pairs. It verifies the pipeline and localization code; it must not be presented as real-world PCB inspection performance.

### Next experiments

1. Export a versioned synthetic dataset with train/validation/test splits.
2. Add lighting, rotation, perspective, and camera-noise augmentation.
3. Implement a PatchCore-lite baseline using frozen visual features.
4. Compare reference differencing and feature-memory localization under misalignment.
5. Photograph a small set of real boards and measure the synthetic-to-real gap.

## 2026-12-30 — Software-complete system

### Implemented

- Versioned synthetic dataset export with COCO/YOLO annotations, manifests, and checksums
- More realistic vias, silkscreen, fiducials, and lighting variation
- Augmentation, phase-correlation alignment, and perspective correction
- PatchCore-lite, PaDiM, and prototype-residual normal-only baselines
- Optional frozen ViT feature adapter
- Image/pixel AUROC, AP, AUPRO, F1, threshold analysis, robustness, failure gallery, and latency benchmarks
- HTML dashboard with conveyor simulation, FastAPI service, ONNX export, and ESP32-CAM firmware
- Model/dataset cards, annotation protocol, deployment guide, and domain-gap study design

### Findings

- PatchCore-lite gave the strongest synthetic pixel localization (AUPRO 0.937), followed by prototype residual (0.906) and PaDiM (0.671).
- Camera misalignment preserved detection but destroyed localization; phase-correlation alignment recovered mean F1 from 0.100 to 0.679 under a 6 px shift.
- Image-level AUROC saturated at 1.000 for all normal-only baselines in the same-product synthetic protocol, so pixel metrics and robustness are more informative.

### Remaining evidence gap

Real PCB photographs, Raspberry Pi measurements, and ESP32-CAM hardware validation are still required before a v1.0.0 claim.


## 2026-12-30 — DeepPCB public-data benchmark

- Added a DeepPCB loader for aligned template/test pairs and six-class box
  annotations. Dataset images are not redistributed.
- Connected-component boxes merged long trace edges and performed poorly.
- Added phase-correlation alignment and local-mean-ranked peak boxes.
- Parameters were selected on 200 trainval images (F1 0.696 at IoU 0.33),
  then frozen for the official 500-image test split.
- Full test result: precision 0.489, recall 0.807, F1 0.609 at IoU 0.33;
  precision 0.278, recall 0.459, F1 0.346 at IoU 0.50.
- Next modelling step: learned features/classification to reduce false
  positives and enable class-aware evaluation.

## 2026-12-30 — DeepPCB classifier filter

Trained a dependency-light softmax crop classifier on 800 trainval images, calibrated on 200 held-out trainval images, and froze keep threshold 0.70 before official test evaluation. Test precision improved 0.489 → 0.872 and class-agnostic box F1 0.609 → 0.827 at IoU 0.33, with recall 0.807 → 0.786 (for context, the DeepPCB authors report 98.6% mAP / 98.2% class-aware F-score with supervised detectors). Next model comparison should use frozen DINOv2 features or another learned feature extractor; real-board validation remains open.

## 2026-12-30 — DINOv2 template feature difference

Added quantized DINOv2 ViT-S/14 ONNX patch-token extraction with 2x2 tiling. A shared global memory bank failed across DeepPCB board designs (smoke class-agnostic box F1 0.173); per-board template feature difference reached validation F1 0.661 and official-test class-agnostic box F1 0.660 at IoU 0.33. This beats the classical reference (0.609) but not the supervised classifier pipeline (0.827), and is slower. Recorded as an honest foundation-feature baseline (originally mislabelled "DINOv2 PatchCore"; renamed in Phase 1 review fixes because template mode compares against each board's own aligned template rather than a PatchCore memory bank).
