<div align="center">

# PCB Defect Inspector

**Reference-guided Siamese CNN inspection and normal-only DINOv2 anomaly localisation for printed circuit boards — with leak-free public benchmarks.**

[![Tests](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml/badge.svg)](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/f23040133/pcb-defect-inspector?color=2ea44f)](https://github.com/f23040133/pcb-defect-inspector/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-yellow.svg)](LICENSE)
[![Coverage](https://img.shields.io/badge/branch%20coverage-75%25-brightgreen)](pyproject.toml)

[Results](#results) · [Technical Report](docs/TECHNICAL_REPORT.pdf) · [Quick Start](#quick-start) · [Web Inspector](#web-inspector) · [Documentation](#documentation)

<br>

<img src="assets/visa-qualitative-real.png" alt="Real VisA PCB1–PCB4 test boards, ground-truth anomaly masks, and DINOv2 kNN heatmap overlays" width="760">

<br>

<sub><b>Real-board normal-only localisation on VisA PCB1–PCB4:</b> test images, ground-truth masks, and frozen DINOv2 ViT-S/14 kNN patch-memory heatmaps. VisA imagery by Zou et al. / Amazon Science, used under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub>

</div>

---

## Why This Project

Automated optical inspection (AOI) of PCBs spans two practical regimes: **reference-guided inspection** when an aligned golden template exists, and **normal-only anomaly detection** when only defect-free boards are available without per-board templates. Most student repositories stop at synthetic demos or leaky single-split scripts; this project combines a CPU-trainable **86K-parameter Two-Stream Siamese CNN** (`SiameseDefectCNN`) with 4-D box refinement, **training-free DINOv2 ViT coreset memory banks**, and **strictly leak-free evaluation** (board-group validation splits, 95% bootstrap CIs, SHA-256 provenance, and transparent failure analysis). Built by **[Myan Uddin](https://github.com/f23040133)**, a Computer Science undergraduate at **NJUPT**, it extends ongoing undergraduate thesis work on **INP-Former / Vision Transformer visual anomaly detection** toward resource-constrained embedded inspection systems. Full methodology and ablations are documented in the **[6-page Technical Report (PDF)](docs/TECHNICAL_REPORT.pdf)** ([Markdown source](docs/TECHNICAL_REPORT.md)).

---

## Contributions

- **CPU-trainable Two-Stream Siamese CNN with 4-D box refinement ([`deeppcb_cnn.py`](src/pcb_defect_inspector/deeppcb_cnn.py)):** an 86,235-parameter PyTorch network trained solely on DeepPCB `trainval` crop pairs that raises official 500-image test **class-agnostic box F1 @ IoU 0.50 from `0.463` to `0.835`** (+37.2 pp), matched defect-class accuracy from **`85.3%` to `97.2%`**, and official class-aware **6-class mAP from `0.556` to `0.751`** (`pin-hole` +28.9 pp AP, `mousebite` +24.7 pp AP).
- **Corrected VisA normal-only protocol & 3-seed ViT coreset ablation ([`visa.py`](src/pcb_defect_inspector/visa.py), [`metrics.py`](src/pcb_defect_inspector/metrics.py)):** includes normal test boards with all-zero masks in pixel AUROC/AUPRO, resizes masks with `NEAREST`, integrates 256-threshold linearly interpolated AUPRO @ FPR 0.3, and shows across 3 seeds that **greedy k-centre coreset lifts Image AUROC from `0.832` to `0.887`** (+5.5 pp) whereas **3×3 spatial averaging hurts last-layer ViT tokens** (`0.887 → 0.824`).
- **Leak-free evaluation & cryptographic provenance ([`protocol.py`](src/pcb_defect_inspector/protocol.py), [`provenance.py`](src/pcb_defect_inspector/provenance.py)):** enforces disjoint DeepPCB board-group validation (`group77000`, `group92000`), excludes ground-truth oracle crops from validation, discloses official `trainval`/`test` group overlap (7 shared / 4 unseen groups), computes 1,000-resample image-level 95% bootstrap CIs, and records git/SHA-256 provenance in [`docs/results/*.json`](docs/results/).
- **6-page academic technical report ([`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf)):** covers supervision-stratified SOTA comparisons, per-class failure modes, the `0.807` upstream proposal-recall ceiling, and exact single-command reproduction.
- **Hardened inspection service, ONNX parity & edge draft ([`api.py`](src/pcb_defect_inspector/api.py), [`web.py`](src/pcb_defect_inspector/web.py), [`onnx_export.py`](src/pcb_defect_inspector/onnx_export.py)):** vectorised connected-component extraction, ONNX 5×5 `AveragePool` blur parity (`atol = 1e-4`), FastAPI threadpool offloading with streamed upload and decompression-bomb HTTP 422 guards, `<2 KB` `/api/inspect/device` endpoint, and **57 unit tests** (`75%` branch coverage, `ruff` + `mypy` in CI).

---

## Results

### 1. DeepPCB — Official 500-Image Test Split (3,140 Ground-Truth Boxes)

All hyperparameters and keep-thresholds were selected on a **disjoint group-folder validation split** (`group77000`, `group92000`; detector-proposed candidates only, no ground-truth oracle crops) and frozen for one evaluation pass on the official 500-image test split.

| Method | Supervision | Class-Agnostic Box F1 @ 0.33 (95% CI) | Class-Agnostic Box F1 @ 0.50 (95% CI) | Matched Class Acc | Official Class-Aware F-score | Official 6-Class mAP | Evidence JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Classical reference | Template | 0.609 (0.582–0.639) | 0.346 (0.326–0.368) | — | — | — | [`deeppcb-test-full.json`](docs/results/deeppcb-test-full.json) |
| DINOv2 template feature diff | Template | 0.660 | 0.334 | — | — | — | [`dino-patchcore-test-full.json`](docs/results/dino-patchcore-test-full.json) |
| Reference + NumPy softmax | Template + labelled | 0.810 (0.789–0.831) | 0.463 (0.441–0.484) | 85.3% | 0.692 (0.671–0.714) | 0.556 | [`deeppcb-classifier-test-full.json`](docs/results/deeppcb-classifier-test-full.json) |
| **Reference + `SiameseDefectCNN`** | **Template + labelled** | **0.858 (0.840–0.875)** | **0.835 (0.816–0.852)** | **97.2%** | **0.833 (0.815–0.851)** | **0.751** | [`deeppcb-siamese-cnn-test-full.json`](docs/results/deeppcb-siamese-cnn-test-full.json) |
| *DeepPCB authors (Tang et al., 2019)* | *Template + labelled (end-to-end)* | — | — | — | *0.982 (98.2%)* | *0.986 (98.6%)* | Published SOTA context |

- **Per-class official AP @ IoU 0.33 (`NumPy softmax → SiameseDefectCNN`):** `copper` `0.781 → 0.857` · `short` `0.657 → 0.837` · `pin-hole` `0.427 → 0.716` (**+0.289**) · `open` `0.523 → 0.713` · `spur` `0.515 → 0.706` · `mousebite` `0.430 → 0.677` (**+0.247**).
- **Bottleneck analysis:** `SiameseDefectCNN` cuts false positives from `2,654` to `196` (**92.7% precision**) and classifies matched defects at **97.2% accuracy**, so the remaining gap to `98.6%` mAP is bounded primarily by upstream classical peak-box proposal recall (**0.807**). Details: [DeepPCB Benchmark](docs/DEEPPCB_BENCHMARK.md) · [Error Analysis](docs/ERROR_ANALYSIS.md).

### 2. VisA PCB (`pcb1`–`pcb4`) — Normal-Only Anomaly Detection

Evaluated across all official test images (402 normal with all-zero masks + 400 anomalous across `pcb1`–`pcb4`, `split_csv/1cls.csv`), `NEAREST` 128×128 masks, and 3 seeds (`[7, 11, 23]`) using frozen quantized DINOv2 ViT-S/14 ONNX:

| Configuration | Supervision | Train Normals / Cat. | Memory Tokens | Image AUROC | Image AP | Pixel AUROC | AUPRO (@0.3) | Evidence JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| DINOv2 kNN patch memory (2×2 tiles, random) | None (normal-only) | All (~904) | 4,096 | **0.872 ± 0.006** | 0.859 ± 0.010 | **0.965 ± 0.001** | **0.814 ± 0.003** | [`visa-benchmark.json`](docs/results/visa-benchmark.json) |
| Ablation: 1×1 tiles, random subsample | None (normal-only) | 50 | 1,024 | 0.808 ± 0.012 | 0.793 ± 0.014 | 0.925 ± 0.003 | 0.603 ± 0.021 | [`visa-ablation.json`](docs/results/visa-ablation.json) |
| Ablation: 2×2 tiles, random subsample | None (normal-only) | 50 | 1,024 | 0.832 ± 0.014 | 0.824 ± 0.018 | 0.949 ± 0.005 | 0.774 ± 0.018 | [`visa-ablation.json`](docs/results/visa-ablation.json) |
| **Ablation: 2×2 tiles, greedy k-centre coreset** | **None (normal-only)** | **50** | **1,024** | **0.887 ± 0.009** | **0.878 ± 0.010** | 0.959 ± 0.002 | 0.798 ± 0.012 | [`visa-ablation.json`](docs/results/visa-ablation.json) |
| Ablation: 2×2 tiles, greedy + 3×3 local avg | None (normal-only) | 50 | 1,024 | 0.824 ± 0.002 | 0.811 ± 0.003 | 0.931 ± 0.004 | 0.654 ± 0.016 | [`visa-ablation.json`](docs/results/visa-ablation.json) |
| *Published PatchCore (mid-layer CNN, Zou et al., 2022)* | *None (normal-only)* | *All (~904)* | *Coreset* | *~0.951* | — | — | — | Published SOTA context |

Per-category (`pcb1`–`pcb4`) breakdown and negative-result analysis of 3×3 ViT smoothing: [VisA Benchmark](docs/VISA_BENCHMARK.md).

### 3. Synthetic Same-Product Testbed (Pipeline Sanity Check)

On the deterministic single-product synthetic suite ([`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md)), `Image AUROC = 1.000` across `PatchCore-lite` (Pixel AUPRO `0.937`), `Prototype residual` (`0.906`), and `PaDiM` (`0.671`) serves strictly as a **pipeline sanity check** for software verification, not a measure of real-world inspection difficulty.

---

## Methods Overview

| Method | Core Idea | Supervision | Best For |
| :--- | :--- | :--- | :--- |
| **Classical Reference Difference** (`detector.py`, `alignment.py`) | Phase-correlation alignment, 5×5 box-blurred RMS RGB difference, and local-mean peak boxes | Template | Fast CPU inspection and candidate box proposal with a golden reference |
| **Reference + NumPy Softmax** (`deeppcb_classifier.py`, `classifier.py`) | ~8 KB multinomial logistic classifier on difference, gradient, and spatial-bin crop features | Template + labelled | Dependency-light, interpretable false-positive filtering without PyTorch |
| **Reference + `SiameseDefectCNN`** (`deeppcb_cnn.py`) | Shared 4-stage CNN on aligned 32×32 crop pairs with `[f_test, f_tpl, diff, \|diff\|]` fusion, 7-class head, and 4-D box refinement | Template + labelled | Highest-accuracy CPU classification and tight IoU 0.50 defect boxes |
| **DINOv2 Template Feature Diff** (`dino_patchcore.py`) | Frozen quantized DINOv2 ViT-S/14 ONNX patch cosine distance against that board's aligned template | Template | Training-free semantic comparison when no defect labels exist |
| **DINOv2 kNN Patch Memory / Coreset** (`visa.py`) | Frozen DINOv2 ViT-S/14 2×2-tiled normal token bank with random or greedy k-centre coreset | None (normal-only) | High-resolution colour PCBs without per-board golden templates |
| **Synthetic Normal-Only Suite** (`models.py`) | Compact `PatchCore-lite`, INP-Former-inspired `Prototype residual`, and per-patch Gaussian `PaDiM` | None (normal-only) | Rapid algorithm prototyping, regression tests, and sanity checks |

---

## Quick Start

### Clone & Install

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv && source .venv/bin/activate
pip install -e .              # core CLI + NumPy/Pillow detectors
pip install -e '.[all]'       # adds FastAPI web app ([api]), ONNX ([onnx]), PyTorch/timm ([vit])
```

### Generate & Inspect a Synthetic Board

```bash
pcb-inspector generate --seed 42 --output outputs/ref.png
pcb-inspector generate --seed 42 --defect solder_bridge --output outputs/test.png
pcb-inspector inspect --image outputs/test.png --reference outputs/ref.png \
  --overlay outputs/overlay.png --report outputs/report.json
```

<div align="center">
<img src="assets/demo-overlay.png" alt="Synthetic reference-difference defect localisation demo overlay" width="600">
<br>
<sub><b>Synthetic demo output:</b> deterministic reference-difference heatmap and bounding-box overlay for fast local verification.</sub>
</div>

### Web Inspector

```bash
# Option A: Docker Compose (localhost-bound, read-only container filesystem)
docker compose up --build

# Option B: Local FastAPI server
pip install -e '.[api]'
pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` to upload a test board and reference board, inspect the **verdict, anomaly score, heatmap, generic `anomaly` bounding boxes, alignment shift, and latency**, or query `POST /api/inspect/device` for a compact (`<2 KB`) JSON payload for microcontrollers. Benchmark numbers on the page load dynamically from `docs/results/*.json`.

### Reproduce Published Benchmarks & Tests

```bash
# Automated quality gates (57 unit tests, 75% branch coverage, ruff, mypy)
PYTHONPATH=src python -m unittest discover -s tests -v
ruff check . && mypy src

# Download Apache-2.0 quantized DINOv2 ViT-S/14 ONNX weights (outside git)
pcb-inspector download-dinov2 --output models/dinov2-small-quantized.onnx

# DeepPCB (place research-use dataset at data/DeepPCB)
pcb-inspector sweep-deeppcb-peaks --root data/DeepPCB --output docs/results/deeppcb-peak-sweep.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test --output docs/results/deeppcb-test-full.json
pcb-inspector benchmark-dino-patchcore --root data/DeepPCB \
  --model models/dinov2-small-quantized.onnx --mode template --tiles 2 \
  --output docs/results/dino-patchcore-test-full.json
pcb-inspector train-deeppcb-classifier --root data/DeepPCB \
  --output models/deeppcb-classifier.npz --report-output docs/results/deeppcb-classifier-training.json
pcb-inspector benchmark-deeppcb-classifier --root data/DeepPCB \
  --model models/deeppcb-classifier.npz --split test --output docs/results/deeppcb-classifier-test-full.json
pcb-inspector train-deeppcb-cnn --root data/DeepPCB \
  --output models/deeppcb-siamese-cnn.pt --epochs 15 --report-output docs/results/deeppcb-siamese-cnn-training.json
pcb-inspector benchmark-deeppcb-cnn --root data/DeepPCB \
  --model models/deeppcb-siamese-cnn.pt --split test \
  --export-predictions outputs/deeppcb-cnn-preds --output docs/results/deeppcb-siamese-cnn-test-full.json

# VisA PCB1–PCB4 (place CC BY 4.0 Amazon layout + split_csv/1cls.csv at data/VisA)
pcb-inspector benchmark-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --tiles 2 --seeds 7 11 23 \
  --output docs/results/visa-benchmark.json
pcb-inspector ablate-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --train-limit 50 --memory-size 1024 --seeds 7 11 23 \
  --output docs/results/visa-ablation.json
```

---

## Architecture & Repository Layout

```text
pcb-defect-inspector/
├── src/pcb_defect_inspector/
│   ├── deeppcb_cnn.py         # Two-Stream SiameseDefectCNN (7-class + 4-D box refinement)
│   ├── deeppcb_classifier.py  # NumPy softmax baseline & official class-aware mAP evaluator
│   ├── deeppcb.py             # DeepPCB loader, peak-box proposer & validation sweep
│   ├── visa.py                # VisA PCB loader, DINOv2 kNN memory, greedy coreset & ablations
│   ├── dino_patchcore.py      # DINOv2 ONNX extractor & DeepPCB template feature difference
│   ├── detector.py            # Reference-difference detector & vectorised connected boxes
│   ├── alignment.py           # Sub-pixel / integer phase-correlation board alignment
│   ├── models.py              # Normal-only synthetic baselines (PatchCore-lite, Prototype, PaDiM)
│   ├── revision.py            # ECO-conditioned paired Rev-A/Rev-B pilot dataset generator
│   ├── revision_verifier.py   # Phase B baselines & pixel-space ECO-conditioned verifier
│   ├── revision_features.py   # Phase C DINOv2/Siamese feature-space ECO verifiers & ablations
│   ├── revision_phase_e.py    # Phase E Patch-NCC outside head, NL-ECO parser, uncertainty abstention & 1k scale-up
│   ├── protocol.py            # Shared IoU matching, group splits & 95% bootstrap CIs
│   ├── metrics.py             # AUROC, AP & 256-threshold linearly interpolated AUPRO
│   ├── provenance.py          # Git SHA, package versions & SHA-256 file provenance
│   ├── onnx_export.py         # Reference detector ONNX export (5x5 AveragePool parity)
│   ├── api.py & web.py        # Hardened FastAPI service, /api/inspect/device & browser UI
│   └── cli.py                 # Unified `pcb-inspector` CLI
├── docs/                      # Technical report (PDF + MD), benchmark protocols & result JSONs
├── firmware/esp32_cam_inspector/ # Untested ESP32-CAM capture-and-POST firmware draft
├── tests/                     # Unit & end-to-end tests (ruff + mypy in CI)
└── Dockerfile & docker-compose.yml
```

---

## Documentation

| Document | Contents |
| :--- | :--- |
| **[Technical Report (PDF)](docs/TECHNICAL_REPORT.pdf)** · **[Markdown](docs/TECHNICAL_REPORT.md)** | 6-page academic report: architecture rationale, protocols, SOTA comparison & ablations |
| [DeepPCB Benchmark](docs/DEEPPCB_BENCHMARK.md) | Group-split sweeps, `SiameseDefectCNN`, official class-aware mAP/F-score & split audit |
| [VisA Benchmark](docs/VISA_BENCHMARK.md) | Corrected pixel protocol, `pcb1`–`pcb4` results & 3-seed coreset/aggregation ablation |
| [Revision-Aware ECO Pilot](docs/REVISION_AWARE.md) · [Data Card](docs/REVISION_DATASET_CARD.md) | Phases A–E synthetic pilot: ECO generator, homography, Siamese+Patch-NCC verifier, NL-ECO, abstention & 1k scale-up |
| [DINOv2 Template Feature Diff](docs/DINO_PATCHCORE.md) | Training-free foundation-feature baseline on DeepPCB |
| [Error Analysis](docs/ERROR_ANALYSIS.md) | Weak-class breakdown (`mousebite`, `pin-hole`) & classical proposal-recall ceiling |
| [Synthetic Benchmark Report](docs/BENCHMARK_REPORT.md) | Controlled synthetic sanity checks, perturbation robustness & CPU latency |
| [Deployment Guide](docs/DEPLOYMENT.md) | Docker, FastAPI (`/api/inspect/device`), ONNX parity, Raspberry Pi & ESP32-CAM draft |
| [Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) | Intended use, supervision assumptions, licensing & data governance |
| [Annotation Protocol](docs/ANNOTATION_PROTOCOL.md) · [Domain-Gap Study](docs/DOMAIN_GAP_STUDY.md) | Real-board labelling taxonomy & planned synthetic-to-real transfer protocol |
| [Project Charter](docs/PROJECT_CHARTER.md) · [Quality Gates](docs/QUALITY_GATES.md) | Evidence-before-claims engineering rules |
| [CV Package](docs/CV_PACKAGE.md) · [Changelog](CHANGELOG.md) | Verified CV/interview summary & release history through `v0.11.0` |

### Roadmap Toward `v1.0.0` ([full roadmap](docs/ROADMAP.md))

- [x] Deterministic synthetic PCB testbed, perturbation suite, and COCO/YOLO dataset export
- [x] Leak-free DeepPCB pipeline: group-split sweeps, NumPy softmax baseline, and `SiameseDefectCNN` (`0.858` class-agnostic box F1 @ 0.33, `0.751` official 6-class mAP)
- [x] Corrected VisA PCB1–PCB4 normal-only DINOv2 benchmark (`0.872` Image AUROC) and 3-seed greedy coreset ablation (`0.887` Image AUROC)
- [x] Hardened FastAPI/web inspector, ONNX export parity (`atol = 1e-4`), 57 tests (`75%` branch coverage), and 6-page technical report
- [ ] Photograph physical PCBs under repeatable lighting and collect consented real defect samples
- [ ] Execute synthetic-to-real domain-gap transfer study on photographed boards
- [ ] Measure on-device Raspberry Pi end-to-end latency and validate ESP32-CAM firmware on physical hardware

---

## Limitations

- **Not factory AOI performance:** benchmark metrics measure controlled research protocols and do not replace physical board qualification, industrial optics, or production QA.
- **Upstream proposal-recall ceiling (`0.807`):** on DeepPCB, `SiameseDefectCNN` reaches `92.7%` precision and `97.2%` matched class accuracy, but overall recall (`0.797`) is capped by the classical difference peak proposer (`0.807` recall), leaving small `mousebite` (`70.1%` recall) and `pin-hole` (`72.8%` recall) defects as the main gap to end-to-end detectors (`98.6%` mAP).
- **DeepPCB domain & split overlap:** DeepPCB consists of binarised grayscale scans with synthetically drawn defects, and 7 of 11 official `test` board-design groups also appear in `trainval` (4 groups unseen).
- **Quantized last-layer ViT ceiling on VisA:** the CPU-friendly quantized DINOv2 ONNX graph exposes only final-layer patch tokens (evaluated at `128×128` mask resolution) rather than multi-scale intermediate features used by full-precision GPU PatchCore (`~0.951` Image AUROC).
- **Pending hardware & CI container validation:** [`firmware/esp32_cam_inspector/`](firmware/esp32_cam_inspector/README.md) is an **untested firmware draft** not yet run on physical ESP32-CAM hardware, Raspberry Pi latency has not been measured on device, and the Docker image build is not yet verified in GitHub Actions CI.

---

## Licence & Attributions

- **Source code & documentation:** released under the [MIT Licence](LICENSE).
- **DeepPCB dataset:** Tang et al. (2019), research-use only; dataset images and DeepPCB-trained weight files (`.pt`, `.npz`) are **never redistributed** in this repository.
- **VisA (Visual Anomaly) dataset:** Zou et al., ECCV 2022 / Amazon Science, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (used in benchmark evaluation and [`assets/visa-qualitative-real.png`](assets/visa-qualitative-real.png)).
- **DINOv2 ViT-S/14 weights:** Meta AI, licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), downloaded separately via `pcb-inspector download-dinov2`.

<div align="center">

**Built by [Myan Uddin](https://github.com/f23040133)** · B.Eng. Computer Science (Class of 2027), NJUPT · Computer Vision & Embedded AI Research

</div>
