# Roadmap

## Software-complete release — v0.9.0

### Synthetic foundation

- [x] Deterministic PCB generator
- [x] Missing-component, solder-bridge, scratch, and burn-mark defects
- [x] Pixel-level ground-truth masks
- [x] Reference-difference anomaly detector
- [x] Heatmap and bounding-box visualization
- [x] CLI, unit tests, and CI
- [x] Synthetic evaluation harness
- [x] Dataset export in COCO and YOLO formats with manifest/checksums
- [x] More realistic components, silkscreen, vias, fiducials, and lighting variation

### Learning-based baselines

- [x] PatchCore-lite feature-memory bank
- [x] PaDiM-style Gaussian feature baseline
- [x] Frozen Vision Transformer feature-extraction adapter
- [x] Prototype-based anomaly scoring inspired by INP-Former
- [x] Image-level AUROC/AP and pixel-level AUROC/AUPRO/F1 reporting
- [x] Failure-case gallery and threshold analysis

### Robustness and real-data readiness

- [x] Lighting, noise, blur, rotation, perspective, and translation augmentation
- [x] Alignment and perspective-correction pipeline
- [x] Annotation protocol and defect taxonomy
- [x] Real-dataset validator with consent and board-leakage checks
- [x] DeepPCB loader and benchmark protocol
- [x] DeepPCB defect classifier false-positive filter
- [x] DINOv2 template feature difference (DeepPCB) and kNN patch memory (VisA) baselines
- [x] VisA PCB loader and benchmark protocol
- [x] VisA PCB benchmark run
- [x] DeepPCB error analysis (docs/ERROR_ANALYSIS.md)
- [x] Synthetic-to-real domain-gap study design

### Product and edge deployment

- [x] Interactive web dashboard
- [x] FastAPI inference service
- [x] Browser web inspector for image testing
- [x] Docker and Docker Compose packaging
- [x] ONNX export
- [x] CPU latency benchmark
- [x] Live conveyor / digital-twin simulation
- [x] Model card, dataset card, and deployment documentation
- [x] ESP32-CAM firmware draft (untested on hardware)

## Remaining physical validation — v1.0.0

These items require Myan's hardware and consented real PCB photographs; they are not claimed as complete:

- [ ] Photograph normal PCBs under a repeatable lighting setup
- [ ] Collect consented, redistributable defect examples
- [ ] Run the synthetic-to-real domain-gap study
- [ ] Measure Raspberry Pi end-to-end latency
- [ ] Validate ESP32-CAM capture and API workflow on hardware
- [x] Select a public license (MIT)

## Working rhythm

The project is developed through meaningful increments: a feature, a test, an experiment, a visualization, or a documented research finding. Empty commits and artificial activity are intentionally avoided. Delivery follows the [project charter](PROJECT_CHARTER.md) and [quality gates](QUALITY_GATES.md).
