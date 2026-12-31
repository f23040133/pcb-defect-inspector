<div align="center">

# 🔍 PCB Defect Inspector

### Computer-vision research & engineering for printed-circuit-board inspection

**Synthetic defects · Anomaly localisation · Frozen DINOv2 baselines · Public benchmarks · Edge prototype**

[![Tests](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml/badge.svg)](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/f23040133/pcb-defect-inspector?color=2ea44f)](https://github.com/f23040133/pcb-defect-inspector/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-yellow.svg)](LICENSE)
[![Tests: 54](https://img.shields.io/badge/tests-54%20passing-brightgreen)](#quality)
[![Coverage](https://img.shields.io/badge/coverage-75%25-green)](#quality)

[Quick start](#-quick-start) · [Results](#-benchmark-results) · [Web inspector](#-web-inspector) · [Methods](#-methods) · [Documentation](#-documentation) · [Roadmap](#-roadmap)

<img src="assets/demo-overlay.png" alt="PCB defect localisation overlay" width="720">

*Reference-based defect localisation with heatmap and bounding box.*

</div>

---

## Why this project?

PCB Defect Inspector is an original flagship project by **[Myan Uddin](https://github.com/f23040133)** connecting **industrial visual anomaly detection**, **Vision Transformers**, and **embedded systems / PCB design**.

It is a complete software loop — not just a model notebook:

> **Generate → Export → Inspect → Benchmark → Analyse failures → Serve → Edge prototype**

| | |
|---|---|
| 🧪 **Synthetic data engine** | Deterministic PCBs with components, traces, vias, silkscreen, fiducials, lighting variation and exact pixel masks |
| 🎯 **Four defect families** | Missing component · solder bridge · scratch · burn mark |
| 🧠 **Six inspection methods** | Reference difference · defect classifier · PatchCore-lite · PaDiM · prototype residual · frozen DINOv2 baselines |
| 📊 **Honest benchmarks** | DeepPCB + VisA public datasets, group-split sweeps, bootstrap 95% CIs, official class-aware mAP/F-score, failure analysis |
| 🌐 **Browser web inspector** | Drag-and-drop image testing with verdict, score, heatmap, boxes and live JSON-backed benchmark evidence |
| 🚀 **Deployment & edge prototype** | FastAPI (threadpool + `/api/inspect/device`) · Docker · ONNX (5×5 blur parity) · ESP32-CAM untested firmware draft |

---

## 📊 Benchmark results

### DeepPCB — official 500-image test split

Parameters and keep threshold (`0.50`, stored in `.npz`) were selected on a **disjoint DeepPCB group-folder validation split** (`group77000`, `group92000`; detector-only candidates, no GT-centred oracle crops), then frozen for the official test split. Confidence intervals are 1,000-resample image-level 95% percentile bootstraps.

| Method | Supervision | Precision | Recall | Class-agnostic box F1 @ IoU 0.33 (95% CI) |
|---|---|---:|---:|---:|
| Classical reference | template | 0.489 | 0.807 | 0.609 (0.582–0.639) |
| DINOv2 template feature difference | template | 0.630 | 0.693 | 0.660 |
| **Reference + defect classifier** | **template + labelled** | **0.828** | **0.793** | **0.810 (0.789–0.831)** |

**Official DeepPCB class-aware evaluation (IoU 0.33, matching `evaluation/script.py`):**

- Lightweight interpretable NumPy baseline (`Reference + defect classifier`): **6-class mAP `0.556`** (global AP `0.562`), **class-aware F-score `0.692` (95% CI `0.671–0.714`)** — vs. the DeepPCB authors' supervised deep object detectors (**98.6% mAP / 98.2% class-aware F-score**, [tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)).
- False-positive boxes reduced **2,654 → 517**; matched defect-class accuracy: **85.3% (95% CI `83.8%–86.8%`)** across six DeepPCB classes.
- **Official split group overlap:** 7 of 11 test board-design groups appear in `trainval`; 4 test groups (`group12000`, `group12100`, `group12300`, `group90100`) are unseen.
- Full protocol, sweeps & per-class AP: [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) · [Error analysis](docs/ERROR_ANALYSIS.md)

### VisA PCB — normal-only anomaly detection

**DINOv2 kNN patch memory** across `pcb1`–`pcb4` official test splits (CC BY 4.0, Amazon Science). Uses all official training normals per category (~904/category), 2x2 tiling, seeded random 4,096-token subsample (3 seeds: 7, 11, 23), all official test images in pixel metrics (normal images use all-zero masks, NEAREST resize at 128x128), and linearly interpolated AUPRO up to FPR 0.3:

| Method | Supervision | Image AUROC | Image AP | Pixel AUROC | AUPRO (@0.3) |
|---|---|---:|---:|---:|---:|
| DINOv2 kNN patch memory | none (normal-only) | **0.872 ± 0.006** | **0.859 ± 0.010** | **0.965 ± 0.001** | **0.814 ± 0.003** |

Full protocol & per-category breakdown: [VisA benchmark](docs/VISA_BENCHMARK.md)

### Synthetic same-product protocol (pipeline sanity check)

Image-level AUROC `1.000` is a **pipeline sanity check** under this controlled same-product synthetic setting, not an indicator of real-world difficulty:

| Model | Supervision | Image AUROC (sanity check) | Pixel AUROC | Pixel AUPRO | Best pixel F1 |
|---|---|---:|---:|---:|---:|
| PatchCore-lite | none (normal-only) | 1.000 | 0.981 | **0.937** | **0.564** |
| PaDiM | none (normal-only) | 1.000 | 0.901 | 0.671 | 0.209 |
| Prototype residual | none (normal-only) | 1.000 | 0.964 | 0.906 | 0.528 |

Reference detector: **40/40** defective synthetic boards detected, **0/10** normal false positives.

> ⚠️ Benchmark results are research evidence, **not factory-performance claims**. Real-board photographs and Raspberry Pi / ESP32 hardware validation are the remaining steps toward v1.0.0.

<div align="center">
<img src="assets/failure-gallery.png" alt="Failure-case gallery under camera shift" width="720">
<br><em>Failure gallery: localisation — not detection — is the main failure mode under camera misalignment.</em>
</div>

---

## 🚀 Quick start

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Generate and inspect a defective board:

```bash
pcb-inspector generate --seed 42 --output outputs/reference.png
pcb-inspector generate --seed 42 --defect scratch \
  --output outputs/defective.png --mask outputs/mask.png
pcb-inspector inspect \
  --image outputs/defective.png \
  --reference outputs/reference.png \
  --overlay outputs/overlay.png \
  --report outputs/report.json
```

Export a versioned dataset (COCO + YOLO + manifest + checksums):

```bash
pcb-inspector export-dataset \
  --output data/exported/synthetic-pcb-v1 \
  --train-per-class 40 --validation-per-class 10 --test-per-class 10
```

Reproduce the published evidence suite:

```bash
# Synthetic sanity & robustness
pcb-inspector evaluate --samples-per-defect 10 --output outputs/evaluation.json
pcb-inspector robustness --samples-per-defect 6
pcb-inspector latency --repeats 30

# DeepPCB: group-split peak sweep, reference baseline, classifier train/sweep, official test + export
pcb-inspector sweep-deeppcb-peaks --root data/DeepPCB --output docs/results/deeppcb-peak-sweep.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test --output docs/results/deeppcb-test-full.json
pcb-inspector train-deeppcb-classifier --root data/DeepPCB \
  --output models/deeppcb-classifier.npz --report-output docs/results/deeppcb-classifier-training.json
pcb-inspector benchmark-deeppcb-classifier --root data/DeepPCB \
  --model models/deeppcb-classifier.npz --split test \
  --export-predictions outputs/deeppcb-preds --output docs/results/deeppcb-classifier-test-full.json

# VisA PCB: full official training normals, 2x2 tiles, 3 seeds
pcb-inspector benchmark-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --tiles 2 --seeds 7 11 23 \
  --output docs/results/visa-benchmark.json
```

---

## 🌐 Web inspector

```bash
docker compose up --build
# or: pip install -e '.[api]' && pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>, upload a test PCB image plus a normal reference of the same board design, and inspect the **verdict, anomaly score, heatmap, bounding boxes (generic `anomaly` detections with local score), alignment shift and latency** — with a benchmark-evidence panel loaded dynamically from `docs/results/*.json`. Microcontroller clients can call `POST /api/inspect/device` for a compact (<2 KB) JSON response without base64 images. One-click synthetic demos included. Uploads are streamed with size/pixel-bomb limits, processed in memory, and never stored.

---

## 🧠 Methods

<div align="center">
<img src="assets/architecture.svg" alt="Project architecture" width="720">
</div>

| Method | Supervision | Idea | Best for |
|---|---|---|---|
| **Reference difference** | template | Aligned template comparison + peak-box extraction | Same-design boards with a golden reference |
| **Defect classifier** | template + labelled | NumPy softmax crop classifier filtering false positives | Six-class DeepPCB lightweight baseline |
| **PatchCore-lite** | none (normal-only) | Handcrafted patch descriptors + greedy-coreset memory bank | Normal-only inspection, no labels |
| **PaDiM** | none (normal-only) | Per-position Gaussian + Mahalanobis scoring | Aligned same-product boards |
| **Prototype residual** | none (normal-only) | INP-inspired normal prototypes | Thesis-aligned research baseline |
| **DINOv2 baselines** | none (VisA) / template (DeepPCB) | Frozen ViT-S/14 patch tokens (quantized ONNX): kNN patch memory on VisA, template feature difference on DeepPCB | Foundation-feature baselines |

Supporting systems: shared `protocol.py` matching/group-splitting/bootstrap CIs, phase-correlation alignment, perspective correction, augmentation/robustness studies, AUROC/AP/AUPRO/F1 metrics, HTML dashboard with conveyor digital twin, FastAPI service, ONNX export (5×5 blur parity), ESP32-CAM untested firmware draft.

---

## 🗂️ Project structure

```text
src/pcb_defect_inspector/
├── synthetic.py          # PCB + defect generation with exact masks
├── dataset.py            # COCO/YOLO export, real-data validation
├── protocol.py           # shared box matching, group splits, bootstrap 95% CIs
├── provenance.py         # git/command/environment/SHA-256 benchmark provenance
├── deeppcb.py            # DeepPCB loader, peak sweep + reference benchmark
├── classifier.py         # defect/background crop classifier + .npz threshold
├── deeppcb_classifier.py # group-split training, box-F1 sweep, official eval/export
├── dino_patchcore.py     # DINOv2 ONNX template feature diff + global kNN
├── visa.py               # VisA PCB loader + kNN patch-memory benchmark
├── detector.py           # reference + local-contrast detectors (vectorised boxes)
├── models.py             # PatchCore-lite, PaDiM, prototype residual
├── alignment.py          # phase correlation, perspective correction
├── metrics.py            # AUROC, AP, AUPRO, F1
├── benchmark.py          # robustness, failure gallery, latency
├── web.py / api.py       # browser inspector + FastAPI service (/api/inspect/device)
├── onnx_export.py        # ONNX graph export with 5x5 AveragePool parity
└── cli.py                # command-line interface
firmware/                 # ESP32-CAM untested firmware draft
tests/                    # 54 unit + integration + parity + security tests
docs/                     # benchmark, research and deployment documentation
assets/                   # architecture + generated visuals
```

---

## ✅ Quality

- **54 tests** passing on Python 3.11 + 3.12 (GitHub Actions)
- **Ruff** and **mypy** clean in CI (including with optional `[vit]` / PyTorch / timm installed) · **75%** branch coverage
- Evidence-before-claims governance: [project charter](docs/PROJECT_CHARTER.md) · [quality gates](docs/QUALITY_GATES.md)
- Synthetic, validation and real-data results always labelled separately

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
ruff check . && mypy src
```

---

## 📚 Documentation

| | |
|---|---|
| [Benchmark report](docs/BENCHMARK_REPORT.md) | Synthetic evidence suite (pipeline sanity check) |
| [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) | Group-split sweeps, official class-aware mAP/F-score, group overlap |
| [VisA benchmark](docs/VISA_BENCHMARK.md) | Normal-only PCB1–PCB4 results (DINOv2 kNN patch memory) |
| [DINOv2 template feature difference](docs/DINO_PATCHCORE.md) | Foundation-feature DeepPCB baseline |
| [Error analysis](docs/ERROR_ANALYSIS.md) | Weak classes + next experiments |
| [Model card](docs/MODEL_CARD.md) · [Dataset card](docs/DATASET_CARD.md) | Intended use + limitations |
| [Deployment guide](docs/DEPLOYMENT.md) | Docker, API, ONNX, ESP32-CAM draft |
| [CV package](docs/CV_PACKAGE.md) | CV bullets, LinkedIn text, demo script |
| [Roadmap](docs/ROADMAP.md) · [Research log](docs/RESEARCH_LOG.md) | Direction + dated evidence |

---

## 🗺️ Roadmap

- [x] Synthetic generation, dataset export, alignment, robustness
- [x] PatchCore-lite, PaDiM, prototype residual, frozen DINOv2 baselines
- [x] DeepPCB + VisA public benchmarks, group-split sweeps, official class-aware eval, error analysis
- [x] Web inspector, FastAPI (`/api/inspect/device`), Docker, ONNX parity, ESP32-CAM untested firmware draft
- [ ] Real PCB photograph validation (consented, redistributable)
- [ ] Raspberry Pi / ESP32-CAM hardware latency validation
- [ ] **v1.0.0** — real-board + hardware evidence complete

---

## 🔬 Research context

This project extends Myan's ongoing undergraduate thesis work on **industrial visual anomaly detection with INP-Former / Vision Transformers** into a concrete electronics-inspection setting, and supports a later synthetic-to-real study with photographed boards and frozen ViT features.

## 📄 Licence

Released under the [MIT Licence](LICENSE). DeepPCB data is research-use only and is not redistributed; VisA is CC BY 4.0 (Amazon Science); DINOv2 weights are Apache-2.0 and downloaded separately.

<div align="center">

**Built by [Myan Uddin](https://github.com/f23040133)** · Computer Science, NJUPT · Computer Vision & AI Research

⭐ Star the repo if it helps your inspection research.

</div>
