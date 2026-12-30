<div align="center">

# 🔍 PCB Defect Inspector

### Computer-vision research & engineering for printed-circuit-board inspection

**Synthetic defects · Anomaly localisation · DINOv2 PatchCore · Public benchmarks · Edge deployment**

[![Tests](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml/badge.svg)](https://github.com/f23040133/pcb-defect-inspector/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/f23040133/pcb-defect-inspector?color=2ea44f)](https://github.com/f23040133/pcb-defect-inspector/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-yellow.svg)](LICENSE)
[![Tests: 30](https://img.shields.io/badge/tests-30%20passing-brightgreen)](#quality)
[![Coverage](https://img.shields.io/badge/coverage-62%25-orange)](#quality)

[Quick start](#-quick-start) · [Results](#-benchmark-results) · [Web inspector](#-web-inspector) · [Methods](#-methods) · [Documentation](#-documentation) · [Roadmap](#-roadmap)

<img src="assets/demo-overlay.png" alt="PCB defect localisation overlay" width="720">

*Reference-based defect localisation with heatmap and bounding box.*

</div>

---

## Why this project?

PCB Defect Inspector is an original flagship project by **[Myan Uddin](https://github.com/f23040133)** connecting **industrial visual anomaly detection**, **Vision Transformers**, and **embedded systems / PCB design**.

It is a complete software loop — not just a model notebook:

> **Generate → Export → Inspect → Benchmark → Analyse failures → Serve → Deploy to the edge**

| | |
|---|---|
| 🧪 **Synthetic data engine** | Deterministic PCBs with components, traces, vias, silkscreen, fiducials, lighting variation and exact pixel masks |
| 🎯 **Four defect families** | Missing component · solder bridge · scratch · burn mark |
| 🧠 **Five inspection methods** | Reference difference · defect classifier · PatchCore-lite · PaDiM · prototype residual · DINOv2 PatchCore |
| 📊 **Honest benchmarks** | DeepPCB + VisA public datasets, failure analysis, robustness and latency studies |
| 🌐 **Browser web inspector** | Drag-and-drop image testing with verdict, score, heatmap, boxes and benchmark evidence |
| 🚀 **Deployment ready** | FastAPI · Docker · ONNX export · ESP32-CAM capture client |

---

## 📊 Benchmark results

### DeepPCB — official 500-image test split

Class-agnostic boxes at IoU 0.33. Parameters selected on trainval/validation only, then frozen.

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Classical reference | 0.489 | 0.807 | 0.609 |
| DINOv2 PatchCore (template memory) | 0.630 | 0.693 | 0.660 |
| **Reference + defect classifier** | **0.872** | **0.786** | **0.827** |

- False-positive boxes reduced **2,654 → 362**
- Matched defect-class accuracy: **85.7%** across six DeepPCB classes
- Full protocol: [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) · [Error analysis](docs/ERROR_ANALYSIS.md)

### VisA PCB — normal-only anomaly detection

DINOv2 PatchCore across PCB1–PCB4 official test splits (CC BY 4.0, Amazon Science):

| Image AUROC | Image AP | Pixel AUROC | AUPRO |
|---:|---:|---:|---:|
| **0.877** | **0.859** | **0.940** | **0.716** |

Full protocol: [VisA benchmark](docs/VISA_BENCHMARK.md)

### Synthetic same-product protocol

| Model | Image AUROC | Pixel AUROC | Pixel AUPRO | Best pixel F1 |
|---|---:|---:|---:|---:|
| PatchCore-lite | 1.000 | 0.981 | **0.937** | **0.564** |
| PaDiM | 1.000 | 0.901 | 0.671 | 0.209 |
| Prototype residual | 1.000 | 0.964 | 0.906 | 0.528 |

Reference detector: **40/40** defective synthetic boards detected, **0/10** normal false positives.

> ⚠️ Benchmark results are research evidence, **not factory-performance claims** and not official class-aware mAP. Real-board photographs and Raspberry Pi / ESP32 hardware validation are the remaining steps toward v1.0.0.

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

Reproduce the evidence suite:

```bash
pcb-inspector evaluate --samples-per-defect 10 --output outputs/evaluation.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test
pcb-inspector benchmark-visa --root data/VisA --model models/dinov2-small-quantized.onnx
pcb-inspector robustness --samples-per-defect 6
pcb-inspector latency --repeats 30
```

---

## 🌐 Web inspector

```bash
docker compose up --build
# or: pip install -e '.[api]' && pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>, upload a test PCB image plus a normal reference of the same board design, and inspect the **verdict, anomaly score, heatmap, bounding boxes, defect label/confidence, alignment shift and latency** — with a benchmark-evidence panel comparing every method. One-click synthetic demos included. Uploads are processed in memory and never stored.

---

## 🧠 Methods

<div align="center">
<img src="assets/architecture.svg" alt="Project architecture" width="720">
</div>

| Method | Idea | Best for |
|---|---|---|
| **Reference difference** | Aligned template comparison + peak-box extraction | Same-design boards with a golden reference |
| **Defect classifier** | NumPy softmax crop classifier filtering false positives | Six-class DeepPCB inspection |
| **PatchCore-lite** | Handcrafted patch descriptors + coreset memory bank | Normal-only inspection, no labels |
| **PaDiM** | Per-position Gaussian + Mahalanobis scoring | Aligned same-product boards |
| **Prototype residual** | INP-inspired normal prototypes | Thesis-aligned research baseline |
| **DINOv2 PatchCore** | Frozen ViT-S/14 patch tokens (quantized ONNX) + memory bank | Foundation-feature baseline, VisA/DeepPCB |

Supporting systems: phase-correlation alignment, perspective correction, augmentation/robustness studies, AUROC/AP/AUPRO/F1 metrics, threshold analysis, HTML dashboard with conveyor digital twin, FastAPI service, ONNX export, ESP32-CAM firmware.

---

## 🗂️ Project structure

```text
src/pcb_defect_inspector/
├── synthetic.py          # PCB + defect generation with exact masks
├── dataset.py            # COCO/YOLO export, real-data validation
├── deeppcb.py            # DeepPCB loader + benchmark
├── classifier.py         # defect/background crop classifier
├── deeppcb_classifier.py # classifier training + filtered benchmark
├── dino_patchcore.py     # DINOv2 ONNX PatchCore
├── visa.py               # VisA PCB loader + benchmark
├── detector.py           # reference + local-contrast detectors
├── models.py             # PatchCore-lite, PaDiM, prototype residual
├── alignment.py          # phase correlation, perspective correction
├── metrics.py            # AUROC, AP, AUPRO, F1
├── benchmark.py          # robustness, failure gallery, latency
├── web.py / api.py       # browser inspector + FastAPI service
├── onnx_export.py        # ONNX graph export
└── cli.py                # command-line interface
firmware/                 # ESP32-CAM capture client
tests/                    # 30 unit + integration tests
docs/                     # benchmark, research and deployment documentation
assets/                   # architecture + generated visuals
```

---

## ✅ Quality

- **30 tests** passing on Python 3.11 + 3.12 (GitHub Actions)
- **Ruff** and **mypy** clean · **62%** branch coverage
- Evidence-before-claims governance: [project charter](docs/PROJECT_CHARTER.md) · [quality gates](docs/QUALITY_GATES.md)
- Synthetic, validation and real-data results always labelled separately

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## 📚 Documentation

| | |
|---|---|
| [Benchmark report](docs/BENCHMARK_REPORT.md) | Synthetic evidence suite |
| [DeepPCB benchmark](docs/DEEPPCB_BENCHMARK.md) | Official-test protocol + classifier |
| [VisA benchmark](docs/VISA_BENCHMARK.md) | Normal-only PCB1–PCB4 results |
| [DINOv2 PatchCore](docs/DINO_PATCHCORE.md) | Foundation-feature baseline |
| [Error analysis](docs/ERROR_ANALYSIS.md) | Weak classes + next experiments |
| [Model card](docs/MODEL_CARD.md) · [Dataset card](docs/DATASET_CARD.md) | Intended use + limitations |
| [Deployment guide](docs/DEPLOYMENT.md) | Docker, API, ESP32-CAM |
| [CV package](docs/CV_PACKAGE.md) | CV bullets, LinkedIn text, demo script |
| [Roadmap](docs/ROADMAP.md) · [Research log](docs/RESEARCH_LOG.md) | Direction + dated evidence |

---

## 🗺️ Roadmap

- [x] Synthetic generation, dataset export, alignment, robustness
- [x] PatchCore-lite, PaDiM, prototype residual, DINOv2 PatchCore
- [x] DeepPCB + VisA public benchmarks, defect classifier, error analysis
- [x] Web inspector, FastAPI, Docker, ONNX, ESP32-CAM firmware
- [ ] Real PCB photograph validation (consented, redistributable)
- [ ] Raspberry Pi / ESP32-CAM hardware latency validation
- [ ] **v1.0.0** — real-board + hardware evidence complete

---

## 🔬 Research context

This project extends Myan's thesis work on **industrial visual anomaly detection with INP-Former / Vision Transformers** into a concrete electronics-inspection setting, and supports a later synthetic-to-real study with photographed boards and frozen ViT features.

## 📄 Licence

Released under the [MIT Licence](LICENSE). DeepPCB data is research-use only and is not redistributed; VisA is CC BY 4.0 (Amazon Science); DINOv2 weights are Apache-2.0 and downloaded separately.

<div align="center">

**Built by [Myan Uddin](https://github.com/f23040133)** · Computer Science, NJUPT · Computer Vision & AI Research

⭐ Star the repo if it helps your inspection research.

</div>
