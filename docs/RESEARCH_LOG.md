# Research Log

## 2026-12-30 — Project launch

### Motivation

Industrial anomaly detection is usually evaluated on generic textures and manufactured objects. PCB inspection adds a distinctive structure: traces, pads, repeated components, silkscreen, and electrically meaningful defects. This project connects that structure with Md Myan Uddin's research on industrial visual anomaly detection and his interest in embedded systems.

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
