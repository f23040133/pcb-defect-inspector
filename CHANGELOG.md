# Changelog

All notable changes to PCB Defect Inspector will be documented here.

## [0.11.0] - 2026-12-31

### Added

- **Two-Stream Siamese CNN (`deeppcb_cnn.py`)**: 86K-parameter PyTorch model (`SiameseDefectCNN`) with shared 4-stage encoder, `[f_test, f_tpl, diff, |diff|]` fusion, 7-class classification, and 4-D box refinement trained on DeepPCB `trainval` only (disjoint group-folder validation, 4.2 min on CPU). On the frozen 500-image official test split: class-agnostic box F1 @ IoU 0.33 **0.858** (95% CI `0.840–0.875`), IoU 0.50 F1 **0.835** (+37.2 pp over softmax), matched defect-class accuracy **97.2%**, official class-aware F-score **0.833**, and 6-class mAP **0.751** (`mousebite` AP `0.430 → 0.677`, `pin-hole` AP `0.427 → 0.716`).
- **VisA greedy k-centre coreset & 3-seed ablation (`visa.py`, `ablate-visa`)**: added farthest-first greedy k-centre coreset selection and 3×3 local neighbourhood averaging; controlled 3-seed ablation (`docs/results/visa-ablation.json`) shows greedy coreset improves Image AUROC by **+5.5 pp** (`0.832 → 0.887`) while 3×3 local averaging over-smooths last-layer ViT tokens (`0.887 → 0.824`).
- **6-page Technical Report & real-data figure**: authored [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) and [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf) with SOTA comparison, ablations, limitations, and CC BY 4.0 real-data VisA qualitative figure (`assets/visa-qualitative-real.png`).
- **Shared protocol & provenance (`protocol.py`, `provenance.py`)**: public box-matching, DeepPCB group-folder splitting, trainval/test group-overlap analysis, image-level 95% bootstrap CIs, and full run provenance (git SHA, exact command, package versions, dataset metadata, seed).
- **Reproducible DeepPCB sweeps & official class-aware evaluation (`deeppcb.py`, `deeppcb_classifier.py`)**: committed `sweep-deeppcb-peaks` CLI (`docs/results/deeppcb-peak-sweep.json`); group-folder validation split excluding GT-centred oracle crops; automated 13-point validation box-F1 sweep saved as `keep_threshold` inside `.npz`; `x1,y1,x2,y2,confidence,type` + `submit.zip` export and exact class-aware evaluation (`evaluation/script.py` rules).
- **Compact device API (`api.py`, `web.py`)**: `POST /api/inspect/device` returning compact JSON (<2 KB, no base64 images) for microcontroller clients; web benchmark panel now loads dynamically from `docs/results/*.json`.
- **CI & end-to-end tests (`.github/workflows/tests.yml`)**: added `ruff check .` and `mypy src` to GitHub Actions; expanded test suite to 57 tests covering ONNX parity, API security, `protocol.py`, `SiameseDefectCNN`, and synthetic DeepPCB/VisA/DINOv2 E2E pipelines.

### Fixed

- **Deployment, security & performance (`api.py`, `web.py`, `detector.py`, `onnx_export.py`, `esp32_cam_inspector.ino`)**:
  - Vectorised `connected_boxes` with foreground-pixel and component caps (1600×1600 all-white mask finishes in <1 s).
  - Offloaded CPU inspection to FastAPI's threadpool, added streamed upload size limit and `DecompressionBombError` → HTTP 422 handling, and fixed filename `innerHTML` self-XSS with `textContent`.
  - Added 5×5 edge-padded `AveragePool` blur and small-image `TopK` guard to ONNX export (verified at `atol=1e-4`).
  - Updated ESP32-CAM untested firmware draft with compact/spaced JSON verdict parser, `cameraReady` flag, Wi-Fi timeout/reconnect, and `/api/inspect/device` target.
- **Refactoring & typing (`dino_patchcore.py`, `features.py`, `deeppcb*.py`)**: removed duplicated `_is_validation` and cross-module private imports; replaced `DinoV2OnnxExtractor.__new__` tiling hack with `_extract_single()`; fixed `mypy` error in `features.py` when `[vit]` / PyTorch is installed.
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
