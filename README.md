# PCB Defect Inspector

**Computer-vision research and engineering for printed-circuit-board inspection.**

PCB Defect Inspector is an original, evolving project by [Myan Uddin](https://github.com/f23040133), connecting industrial visual anomaly detection with embedded systems and PCB design. The long-term goal is a practical inspection pipeline that can generate controlled defects, localize anomalies, benchmark models, export them for edge deployment, and present results in a live dashboard.

> **Current status:** `v0.1.0` MVP foundation. The repository currently contains a deterministic synthetic PCB generator, a reference-based anomaly detector, visualization tools, a command-line interface, tests, and a synthetic evaluation harness. It does not yet claim real-world inspection accuracy.

![Project architecture](assets/architecture.svg)

## What works now

- Generate normal and defective synthetic PCB images with pixel-level masks
- Simulate four defect families:
  - missing component
  - solder bridge
  - scratch
  - burn mark
- Compare an inspected board with an aligned reference board
- Produce an anomaly heatmap, score, verdict, and bounding boxes
- Evaluate the baseline over multiple synthetic boards and defect types
- Run the complete test suite locally or in GitHub Actions

## Quick start

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Generate a normal reference board and a defective board:

```bash
pcb-inspector generate --seed 42 --output outputs/reference.png
pcb-inspector generate --seed 42 --defect scratch --output outputs/defective.png --mask outputs/mask.png
```

Inspect the defective board:

```bash
pcb-inspector inspect \
  --image outputs/defective.png \
  --reference outputs/reference.png \
  --overlay outputs/overlay.png \
  --report outputs/report.json
```

Run the synthetic sanity benchmark:

```bash
pcb-inspector evaluate --samples-per-defect 10 --output outputs/evaluation.json
```

Run tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Why synthetic data first?

Real PCB defect datasets are difficult to collect, label, and redistribute. A controlled generator makes it possible to:

1. verify the inspection pipeline end to end;
2. create rare defects on demand;
3. measure localization against exact masks;
4. study failure modes before collecting camera data; and
5. build reproducible experiments for later deep-learning models.

Synthetic results are treated only as pipeline sanity checks—not as evidence of factory performance.

## Roadmap

- [x] Deterministic synthetic PCB and defect-mask generator
- [x] Reference-based anomaly localization baseline
- [x] CLI, tests, CI, and synthetic evaluation
- [ ] PatchCore-lite feature-memory baseline
- [ ] Self-supervised / INP-inspired anomaly-detection experiments
- [ ] Real PCB photo dataset and annotation protocol
- [ ] Interactive inspection dashboard
- [ ] ONNX export and CPU/edge latency benchmarks
- [ ] ESP32 camera / embedded inspection prototype

See the [project charter](docs/PROJECT_CHARTER.md), [roadmap](docs/ROADMAP.md), [quality gates](docs/QUALITY_GATES.md), and [research log](docs/RESEARCH_LOG.md) for the staged plan, delivery standards, and experiment notes.

## Project structure

```text
src/pcb_defect_inspector/
├── synthetic.py    # deterministic PCB + defect generation
├── detector.py     # anomaly scoring and localization
├── evaluation.py   # synthetic benchmark metrics
├── visualize.py    # heatmap and bounding-box overlays
└── cli.py          # command-line interface
tests/              # unit tests
docs/               # roadmap and research log
assets/             # diagrams
```

## Research context

This project extends Myan's work on industrial visual anomaly detection and Vision Transformers into a concrete electronics-inspection setting. Planned comparisons include classical reference differencing, feature-memory methods such as PatchCore, and prototype-based approaches inspired by INP-Former.

## License

A license will be selected before external contributions are invited.
