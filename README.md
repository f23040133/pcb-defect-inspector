# PCB Defect Inspector

**Computer-vision research and engineering for printed-circuit-board inspection.**

PCB Defect Inspector is an original project by [Myan Uddin](https://github.com/f23040133), connecting industrial visual anomaly detection with embedded systems and PCB design. It provides a complete software loop: synthetic defect generation, dataset export, anomaly localization, normal-only baselines, robustness analysis, browser web inspector, dashboard, API, ONNX export, latency benchmarking, and an ESP32-CAM capture client.

> **Current status:** `v0.9.1` software-complete release with browser image testing, plus an unreleased DeepPCB public-data benchmark. On the official 500-image DeepPCB test split, the classical reference baseline reached class-agnostic box precision 0.489, recall 0.807, and F1 0.609 at IoU 0.33. Physical Raspberry Pi/ESP32 validation and Myan's own consented PCB photographs remain pending. Synthetic and DeepPCB results are not factory-performance claims.

![Synthetic scratch defect localized by the reference detector](assets/demo-overlay.png)

![Project architecture](assets/architecture.svg)

## Highlights

- Deterministic synthetic PCBs with components, traces, vias, silkscreen, fiducials, and lighting variation
- Four defect families: missing component, solder bridge, scratch, and burn mark
- Pixel masks, COCO annotations, YOLO labels, manifests, and checksums
- Reference-difference detector with heatmap, score, verdict, and bounding boxes
- PatchCore-lite, PaDiM, and INP-inspired prototype-residual baselines
- Optional frozen Vision Transformer feature adapter
- Image AUROC/AP, pixel AUROC/AUPRO/F1, threshold analysis, and failure gallery
- Lighting, noise, blur, rotation, perspective, and misalignment robustness studies
- Phase-correlation alignment and perspective correction
- Self-contained HTML dashboard with conveyor digital-twin simulation
- Browser web inspector for drag-and-drop PCB image testing
- FastAPI inference service
- ONNX export for the reference detector
- CPU latency benchmark and ESP32-CAM firmware package
- Real-dataset validator, annotation protocol, model card, and domain-gap study design
- DeepPCB public-dataset loader and reference-detector benchmark protocol
- NumPy defect classifier that filters false positives and predicts six DeepPCB classes
- DINOv2 PatchCore foundation-feature baseline through quantized ONNX

## Quick start

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv
source .venv/bin/activate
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

Export a versioned dataset:

```bash
pcb-inspector export-dataset \
  --output data/exported/synthetic-pcb-v1 \
  --train-per-class 40 \
  --validation-per-class 10 \
  --test-per-class 10
```

Run the complete evidence suite:

```bash
pcb-inspector evaluate --samples-per-defect 10 --output outputs/evaluation.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test \
  --output outputs/deeppcb-benchmark.json
pcb-inspector benchmark-models --train-normal 12 --test-per-class 8 \
  --output outputs/model-benchmark.json
pcb-inspector robustness --samples-per-defect 6 --output outputs/robustness.json
pcb-inspector latency --repeats 30 --output outputs/latency.json
pcb-inspector failure-gallery --output assets/failure-gallery.png
pcb-inspector dashboard --output outputs/dashboard.html \
  --model-benchmark outputs/model-benchmark.json \
  --robustness outputs/robustness.json \
  --overlay assets/demo-overlay.png \
  --failure-gallery assets/failure-gallery.png
```

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Benchmark snapshot

Synthetic same-product protocol; see the [full benchmark report](docs/BENCHMARK_REPORT.md).

| Model | Image AUROC | Pixel AUROC | Pixel AUPRO | Best pixel F1 |
|---|---:|---:|---:|---:|
| PatchCore-lite | 1.000 | 0.981 | 0.937 | 0.564 |
| PaDiM | 1.000 | 0.901 | 0.671 | 0.209 |
| Prototype residual | 1.000 | 0.964 | 0.906 | 0.528 |

The reference detector detected 40/40 defective synthetic boards with 0/10 normal false positives in the aligned sanity benchmark. Robustness analysis shows localization—not detection—is the main failure mode under camera misalignment; phase-correlation alignment recovers much of the lost F1.

![Failure-case gallery under camera shift](assets/failure-gallery.png)

## Web image test

Run it with Docker:

```bash
docker compose up --build
```

Then open <http://127.0.0.1:8000/>.

Or install the web dependencies and start the local inspector:

```bash
pip install -e '.[api]'
pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>, upload a test PCB image and a normal reference
image of the same board design, then inspect the verdict, score, heatmap,
bounding boxes, alignment shift, and latency. A one-click synthetic demo is
included. Uploaded images are processed in memory and are not stored.

## API and deployment

```bash
pip install -e '.[api,onnx]'
pcb-inspector serve --host 127.0.0.1 --port 8000
pcb-inspector export-onnx --output models/reference-detector.onnx
```

See the [deployment guide](docs/DEPLOYMENT.md) and [ESP32-CAM firmware](firmware/esp32_cam_inspector/README.md).

## Documentation

- [Project charter](docs/PROJECT_CHARTER.md)
- [Roadmap](docs/ROADMAP.md)
- [Benchmark report](docs/BENCHMARK_REPORT.md)
- [DeepPCB benchmark protocol](docs/DEEPPCB_BENCHMARK.md)
- [DINOv2 PatchCore](docs/DINO_PATCHCORE.md)
- [VisA PCB benchmark protocol](docs/VISA_BENCHMARK.md)
- [Model card](docs/MODEL_CARD.md)
- [Dataset card](docs/DATASET_CARD.md)
- [Annotation protocol](docs/ANNOTATION_PROTOCOL.md)
- [Domain-gap study](docs/DOMAIN_GAP_STUDY.md)
- [Deployment guide](docs/DEPLOYMENT.md)
- [Quality gates](docs/QUALITY_GATES.md)
- [Research log](docs/RESEARCH_LOG.md)

## Project structure

```text
src/pcb_defect_inspector/
├── synthetic.py     # PCB and defect generation
├── dataset.py       # COCO/YOLO export and real-data validation
├── deeppcb.py       # DeepPCB loader and public-data benchmark
├── classifier.py    # defect/background crop classifier
├── deeppcb_classifier.py # classifier training and filtered benchmark
├── dino_patchcore.py # DINOv2 ONNX PatchCore baseline
├── transforms.py    # augmentation and camera perturbations
├── alignment.py     # phase correlation and perspective correction
├── features.py      # patch descriptors and frozen ViT adapter
├── detector.py      # reference and local-contrast detectors
├── models.py        # PatchCore-lite, PaDiM, prototype residual
├── metrics.py       # AUROC, AP, AUPRO, F1, threshold analysis
├── benchmark.py     # model, robustness, failure, latency studies
├── dashboard.py     # HTML dashboard and conveyor simulation
├── web.py           # browser image-test UI and payloads
├── api.py           # FastAPI web/API service
├── onnx_export.py   # ONNX graph export
└── cli.py           # command-line interface
firmware/            # ESP32-CAM capture client
tests/               # unit and integration tests
docs/                # research, benchmark, and deployment documentation
assets/              # architecture and generated visuals
```

## Research context

This project extends Myan's work on industrial visual anomaly detection and Vision Transformers into a concrete electronics-inspection setting. It is designed to support a later synthetic-to-real study with photographed boards and frozen ViT features.

## License

This project is released under the [MIT License](LICENSE).
