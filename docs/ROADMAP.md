# Roadmap

PCB Defect Inspector will grow in small, verifiable milestones. Each milestone should end with working code, tests, documentation, and—where relevant—an experiment note.

## Phase 1 — Synthetic foundation

- [x] Deterministic PCB generator
- [x] Missing-component, solder-bridge, scratch, and burn-mark defects
- [x] Pixel-level ground-truth masks
- [x] Reference-difference anomaly detector
- [x] Heatmap and bounding-box visualization
- [x] CLI, unit tests, and CI
- [x] Synthetic evaluation harness
- [ ] Dataset export in COCO / YOLO-style formats
- [ ] More realistic components, silkscreen, vias, and lighting variation

## Phase 2 — Learning-based baselines

- [ ] PatchCore-lite feature-memory bank
- [ ] PaDiM-style Gaussian feature baseline
- [ ] Frozen Vision Transformer feature extraction
- [ ] Prototype-based anomaly scoring inspired by INP-Former
- [ ] Image-level AUROC and pixel-level AUPRO/F1 reporting
- [ ] Failure-case gallery and threshold analysis

## Phase 3 — Real boards

- [ ] Photograph normal PCBs under a repeatable lighting setup
- [ ] Define an annotation protocol and defect taxonomy
- [ ] Collect consented, redistributable defect examples
- [ ] Alignment and perspective-correction pipeline
- [ ] Synthetic-to-real domain-gap study

## Phase 4 — Product and edge deployment

- [ ] Interactive web dashboard
- [ ] FastAPI inference service
- [ ] ONNX export
- [ ] CPU, Raspberry Pi, and ESP32-camera latency benchmarks
- [ ] Live conveyor / digital-twin simulation
- [ ] Model cards and deployment documentation

## Next sprint — v0.2.0 dataset and robustness

1. Versioned synthetic dataset export with train/validation/test splits
2. COCO-style annotations and a dataset card
3. Lighting, rotation, perspective, blur, and camera-noise augmentation
4. Reference-misalignment robustness benchmark
5. Failure-case gallery with reproducible seeds
6. Updated benchmark report separating synthetic and real-world claims

Exit criteria: a reviewer can generate the same dataset version, run the robustness benchmark, and reproduce the reported metrics from documented commands.

## Working rhythm

The project is developed through meaningful increments: a feature, a test, an experiment, a visualization, or a documented research finding. Empty commits and artificial activity are intentionally avoided. Delivery follows the [project charter](PROJECT_CHARTER.md) and [quality gates](QUALITY_GATES.md).
