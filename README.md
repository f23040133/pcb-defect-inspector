<div align="center">

# 🔍 PCB Defect Inspector

### Computer-vision research & engineering for printed-circuit-board inspection

**Two-Stream Siamese CNN · Frozen DINOv2 Coreset · Public Benchmarks · Technical Report · Hardened API**

[![Tests](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml/badge.svg)](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/f23040133/pcb-defect-inspector?color=2ea44f)](https://github.com/f23040133/pcb-defect-inspector/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-yellow.svg)](LICENSE)
[![Tests: 57](https://img.shields.io/badge/tests-57%20passing-brightgreen)](#quality)
[![Technical Report](https://img.shields.io/badge/report-PDF%20%7C%20Markdown-059669)](docs/TECHNICAL_REPORT.pdf)

[Contributions](#-contributions) · [Results](#-benchmark-results) · [Technical Report](docs/TECHNICAL_REPORT.pdf) · [Quick start](#-quick-start) · [Web inspector](#-web-inspector) · [Documentation](#-documentation)

<img src="assets/demo-overlay.png" alt="PCB defect localisation overlay" width="720">

*Reference-based defect localisation with heatmap and bounding box.*

</div>

---

## 🎯 Contributions

PCB Defect Inspector (`v0.11.0`) is an original flagship project by **[Myan Uddin](https://github.com/f23040133)** connecting **industrial visual anomaly detection**, **Vision Transformers**, and **embedded systems / PCB design**. Full 6-page write-up: **[Technical Report (PDF)](docs/TECHNICAL_REPORT.pdf)** · **[Markdown source](docs/TECHNICAL_REPORT.md)**.

1. **Two-Stream Siamese CNN with 4-D box refinement (`deeppcb_cnn.py`)**: an 86K-parameter PyTorch CNN trained on DeepPCB `trainval` only (4.2 min on CPU) that raises IoU 0.50 box F1 from **0.463 → 0.835** (+37.2 pp), matched defect-class accuracy from **85.3% → 97.2%**, and official 6-class mAP from **0.556 → 0.751** (including +24.7 pp AP on `mousebite` and +28.9 pp AP on `pin-hole`).
2. **VisA normal-only DINOv2 ablation (`visa.py`)**: fixed pixel AUROC/AUPRO (including normal all-zero masks, `NEAREST` masks, 256-threshold linearly interpolated AUPRO) and ran a 3-seed ablation showing **greedy k-centre coreset** boosts Image AUROC by **+5.5 pp** (`0.832 → 0.887`) while **3×3 local averaging hurts last-layer ViT tokens** (`0.887 → 0.824`) by over-smoothing fine PCB features.
3. **Leak-free evaluation & provenance (`protocol.py`, `provenance.py`)**: disjoint DeepPCB group-folder validation splits, detector-only validation (no GT oracle crops), official `trainval`/`test` group-overlap disclosure (7 shared / 4 unseen), 1,000-resample 95% bootstrap CIs, and SHA-256 run provenance.
4. **Hardened inspection & deployment loop**: vectorised connected-component boxes (<1 s on 1600×1600 masks), ONNX 5×5-blur parity (`atol=1e-4`), FastAPI threadpool + streamed upload/bomb guards + `<2 KB` `/api/inspect/device` endpoint, XSS-free dynamic web UI, and an untested ESP32-CAM firmware draft.

---

## 📊 Benchmark results

### DeepPCB — official 500-image test split

All thresholds and hyperparameters were selected on a **disjoint DeepPCB group-folder validation split** (`group77000`, `group92000`; detector-only candidates, no GT-centred oracle crops), then frozen for the official 500-image test split. Confidence intervals are 1,000-resample image-level 95% bootstraps.

| Method | Supervision | Box F1 @ 0.33 (95% CI) | Box F1 @ 0.50 (95% CI) | Matched Cls Acc | Official Class-Aware F-score (95% CI) | Official 6-Class mAP |
|---|---|---:|---:|---:|---:|---:|
| Classical reference | template | 0.609 (0.582–0.639) | 0.346 (0.326–0.368) | — | — | — |
| DINOv2 template feature diff | template | 0.660 | 0.334 | — | — | — |
| Reference + NumPy softmax | template + labelled | 0.810 (0.789–0.831) | 0.463 (0.441–0.484) | 85.3% | 0.692 (0.671–0.714) | 0.556 |
| **Reference + SiameseDefectCNN** | **template + labelled** | **0.858 (0.840–0.875)** | **0.835 (0.816–0.852)** | **97.2%** | **0.833 (0.815–0.851)** | **0.751** |
| *DeepPCB authors (deep detector)* | *template + labelled* | — | — | — | *0.982* | *0.986* |

- **Why the gap to 98.6% mAP remains:** `SiameseDefectCNN` hits **92.7% precision** (196 FP vs. 2,654 classical) and **97.2% class accuracy** on proposed candidates; overall recall (**0.797**) is bounded by the upstream classical peak-box proposal stage (**0.807** recall).
- **Official split group overlap:** 7 of 11 test board-design groups appear in `trainval`; 4 test groups (`group12000`, `group12100`, `group12300`, `group90100`) are unseen.
- Full protocol & per-class AP: [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) · [Technical Report](docs/TECHNICAL_REPORT.pdf) · [Error analysis](docs/ERROR_ANALYSIS.md)

### VisA PCB — normal-only anomaly detection

**DINOv2 kNN patch memory** across `pcb1`–`pcb4` official test splits (CC BY 4.0, Amazon Science; all official training normals ~904/category, 2×2 tiling, 3 seeds `[7, 11, 23]`, all official test images incl. normal all-zero masks, `NEAREST` masks at 128×128, linearly interpolated AUPRO @ FPR 0.3):

| Method | Supervision | Image AUROC | Image AP | Pixel AUROC | AUPRO (@0.3) |
|---|---|---:|---:|---:|---:|
| DINOv2 kNN patch memory (all train, 4,096 random) | none | **0.872 ± 0.006** | **0.859 ± 0.010** | **0.965 ± 0.001** | **0.814 ± 0.003** |
| DINOv2 greedy k-centre coreset (50 train, 1,024 tokens) | none | **0.887 ± 0.009** | 0.878 ± 0.010 | 0.959 ± 0.001 | 0.798 ± 0.005 |
| *Published PatchCore (full-precision mid-layer CNN, Zou et al.)* | *none* | *~0.951* | — | — | — |

Full per-category breakdown & 4-config ablation (1×1 vs. 2×2, random vs. greedy coreset, 3×3 local averaging): [VisA benchmark](docs/VISA_BENCHMARK.md)

<div align="center">
<img src="assets/visa-qualitative-real.png" alt="Real VisA PCB anomalies and DINOv2 kNN heatmap overlays" width="640">
<br><em>Real VisA PCB1–PCB4 test anomalies (CC BY 4.0, Amazon Science), ground-truth masks, and DINOv2 kNN heatmap overlays.</em>
</div>

### Synthetic same-product protocol (pipeline sanity check)

Image-level AUROC `1.000` is a **pipeline sanity check** under this controlled same-product synthetic setting, not an indicator of real-world difficulty:

| Model | Supervision | Image AUROC (sanity check) | Pixel AUROC | Pixel AUPRO | Best pixel F1 |
|---|---|---:|---:|---:|---:|
| PatchCore-lite | none (normal-only) | 1.000 | 0.981 | **0.937** | **0.564** |
| PaDiM | none (normal-only) | 1.000 | 0.901 | 0.671 | 0.209 |
| Prototype residual | none (normal-only) | 1.000 | 0.964 | 0.906 | 0.528 |

> ⚠️ Benchmark results are research evidence, **not factory-performance claims**. Real-board photographs and Raspberry Pi / ESP32 hardware validation are the remaining steps toward v1.0.0.

---

## 🚀 Quick start

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Reproduce the published evidence suite:

```bash
# DeepPCB: peak sweep, reference baseline, NumPy classifier, Two-Stream Siamese CNN
pcb-inspector sweep-deeppcb-peaks --root data/DeepPCB --output docs/results/deeppcb-peak-sweep.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test --output docs/results/deeppcb-test-full.json
pcb-inspector train-deeppcb-classifier --root data/DeepPCB \
  --output models/deeppcb-classifier.npz --report-output docs/results/deeppcb-classifier-training.json
pcb-inspector benchmark-deeppcb-classifier --root data/DeepPCB \
  --model models/deeppcb-classifier.npz --split test --output docs/results/deeppcb-classifier-test-full.json

# Two-Stream Siamese CNN (requires: pip install -e '.[vit]')
pcb-inspector train-deeppcb-cnn --root data/DeepPCB \
  --output models/deeppcb-siamese-cnn.pt --epochs 15 --report-output docs/results/deeppcb-siamese-cnn-training.json
pcb-inspector benchmark-deeppcb-cnn --root data/DeepPCB \
  --model models/deeppcb-siamese-cnn.pt --split test \
  --export-predictions outputs/deeppcb-cnn-preds --output docs/results/deeppcb-siamese-cnn-test-full.json

# VisA PCB: full official training normals + 3-seed coreset/tiling ablation
pcb-inspector benchmark-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --tiles 2 --seeds 7 11 23 \
  --output docs/results/visa-benchmark.json
pcb-inspector ablate-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx --train-limit 50 --memory-size 1024 --seeds 7 11 23 \
  --output docs/results/visa-ablation.json
```

---

## 🌐 Web inspector

```bash
docker compose up --build
# or: pip install -e '.[api]' && pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>, upload a test PCB image plus a normal reference of the same board design, and inspect the **verdict, anomaly score, heatmap, bounding boxes (generic `anomaly` detections with local score), alignment shift and latency** — with benchmark evidence loaded dynamically from `docs/results/*.json`. Microcontroller clients can call `POST /api/inspect/device` for a compact (<2 KB) JSON response. Uploads are streamed with size/pixel-bomb limits, processed in memory, and never stored.

---

## ✅ Quality

- **57 tests** passing on Python 3.11 + 3.12 (GitHub Actions)
- **Ruff** and **mypy** clean in CI (including with optional `[vit]` / PyTorch / `timm` installed)
- Evidence-before-claims governance: [project charter](docs/PROJECT_CHARTER.md) · [quality gates](docs/QUALITY_GATES.md)

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
ruff check . && mypy src
```

---

## 📚 Documentation

| | |
|---|---|
| **[Technical Report (PDF)](docs/TECHNICAL_REPORT.pdf)** · **[Markdown](docs/TECHNICAL_REPORT.md)** | 6-page research & engineering report with SOTA comparison & ablations |
| [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) | Group-split sweeps, SiameseDefectCNN, official class-aware mAP/F-score |
| [VisA benchmark](docs/VISA_BENCHMARK.md) | Normal-only PCB1–PCB4 results + 3-seed coreset/tiling ablation |
| [DINOv2 template feature difference](docs/DINO_PATCHCORE.md) | Foundation-feature DeepPCB baseline |
| [Error analysis](docs/ERROR_ANALYSIS.md) | Weak classes + proposal-recall ceiling |
| [Benchmark report](docs/BENCHMARK_REPORT.md) | Synthetic evidence suite (pipeline sanity check) |
| [Model card](docs/MODEL_CARD.md) · [Dataset card](docs/DATASET_CARD.md) | Intended use + limitations |
| [Deployment guide](docs/DEPLOYMENT.md) | Docker, FastAPI (`/api/inspect/device`), ONNX parity, ESP32-CAM draft |
| [CV package](docs/CV_PACKAGE.md) | CV bullets, LinkedIn text, demo script |
| [Roadmap](docs/ROADMAP.md) · [Research log](docs/RESEARCH_LOG.md) | Direction + dated evidence |

---

## 🔬 Research context

This project extends Myan's ongoing undergraduate thesis work on **industrial visual anomaly detection with INP-Former / Vision Transformers** into a concrete electronics-inspection setting, and supports a later synthetic-to-real study with photographed boards and frozen ViT features.

## 📄 Licence

Released under the [MIT Licence](LICENSE). DeepPCB data is research-use only and is not redistributed; VisA is CC BY 4.0 (Amazon Science); DINOv2 weights are Apache-2.0 and downloaded separately.

<div align="center">

**Built by [Myan Uddin](https://github.com/f23040133)** · Computer Science, NJUPT · Computer Vision & AI Research

</div>
