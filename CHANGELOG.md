# Changelog

All notable changes to PCB Defect Inspector will be documented here.

## [Unreleased]

### Fixed

- **VisA pixel metrics & split mapping (`visa.py`)**: included normal test images with all-zero masks in pixel AUROC and AUPRO, switched mask resizing to `NEAREST` (preventing bilinear dilation), keyed `split_csv/1cls.csv` by root-relative path with loud failure on unmapped images or missing masks, recorded dataset layout and SHA-256 provenance, and added per-category checkpointing (`--categories`, `--checkpoint-dir`).
- **AUPRO calculation (`metrics.py`)**: replaced coarse 40-threshold truncation with a 256-threshold monotone PRO curve and linear interpolation at `max_fpr = 0.3` (unit-tested: random scores give 0.15 ± 0.01, perfect scores give 1.0); vectorised `roc_auc` tie-averaged ranking.
- **Re-ran VisA PCB benchmark (full official training normals, 3 seeds)**: DINOv2 kNN patch memory reached mean image AUROC **0.872 ± 0.006**, image AP **0.859 ± 0.010**, pixel AUROC **0.965 ± 0.001**, AUPRO **0.814 ± 0.003**, best pixel F1 (diagnostic) **0.395 ± 0.006**.
- **Method naming & placeholder fix (`dino_patchcore.py`, `visa.py`, docs, `web.py`)**: renamed VisA baseline to **DINOv2 kNN patch memory** and DeepPCB template mode to **DINOv2 template feature difference**; replaced placeholder `memory_bank_size` in template mode with `null` plus actual `reference_tokens_per_image`.
- **Documentation honesty**: added explicit "class-agnostic box F1 at IoU 0.33" wording, DeepPCB authors' 98.6% mAP / 98.2% class-aware F-score context, and `Supervision` columns across comparison tables; removed web "defect label/confidence" overstatement; fixed "Five" → "Six" inspection methods; labelled synthetic AUROC 1.000 as a pipeline sanity check; changed ESP32-CAM status to "untested firmware draft".

## [0.10.0] - 2026-12-31

### Added

- DeepPCB public-dataset loader and class-agnostic reference benchmark
- DeepPCB benchmark protocol with licence and evidence-boundary notes
- DeepPCB defect/background classifier; official-test F1 improved from 0.609 to 0.827 at IoU 0.33
- DINOv2 ViT-S/14 PatchCore ONNX baseline; official-test F1 0.660 at IoU 0.33
- VisA PCB loader, summary CLI and benchmark protocol (CC BY 4.0 dataset, not bundled)
- VisA PCB DINOv2 PatchCore benchmark: mean image AUROC 0.877, pixel AUROC 0.940, AUPRO 0.716
- Web inspector benchmark-evidence panel and per-box label/confidence
- DeepPCB error analysis document
- Ruff/mypy/coverage quality gates (62% branch coverage)
- CV/LinkedIn package document
- Alignment and peak-box DeepPCB baseline: full test F1 0.609 at IoU 0.33

## [0.9.1] - 2026-12-30

### Added

- Browser web inspector at `/` for drag-and-drop PCB image testing
- Test/reference upload, threshold control, alignment toggle, synthetic demo
- Visual verdict, score, overlay, heatmap, bounding boxes, warnings, and latency
- Upload validation, EXIF handling, in-memory processing, and security headers
- `pcb-inspector serve` command and web-inspector tests
- Dockerfile, Docker Compose packaging, and MIT licence

### Known limitations

- Reference-based inspection needs the same board design, camera position, scale, and lighting for reliable results.
- Single-image mode without a reference is exploratory and requires human review.
- Real PCB validation and physical edge-device measurements are pending.

## [0.9.0] - 2026-12-30

### Added

- Versioned synthetic dataset export in COCO and YOLO formats
- Realistic vias, silkscreen, fiducials, and lighting variation
- Augmentation, alignment, and perspective-correction tools
- PatchCore-lite, PaDiM, and prototype-residual baselines
- Frozen Vision Transformer feature adapter
- AUROC, average precision, AUPRO, threshold, robustness, failure, and latency benchmarks
- HTML dashboard with conveyor digital-twin simulation
- FastAPI inference service and ONNX export
- ESP32-CAM firmware package
- Benchmark report, model card, dataset card, annotation protocol, deployment guide, and domain-gap study design

### Known limitations

- Real PCB validation and physical edge-device measurements are pending.
- A public license has not yet been selected.

## [0.1.0] - 2026-12-30

### Added

- Deterministic synthetic PCB generator with normal and defective variants
- Missing-component, solder-bridge, scratch, and burn-mark defects
- Pixel-level defect masks and generation metadata
- Reference-based anomaly detector with heatmap, score, verdict, and bounding boxes
- Exploratory single-image local-contrast baseline
- Command-line interface for generation, inspection, and evaluation
- Synthetic evaluation harness with per-defect precision, recall, F1, and IoU
- Unit tests and GitHub Actions CI for Python 3.11 and 3.12
- Roadmap, research log, and architecture diagram

### Known limitations

- Results are from perfectly aligned synthetic reference/defect pairs.
- No real PCB dataset or factory validation is included yet.
- A public license has not yet been selected.
