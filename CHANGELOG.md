# Changelog

All notable changes to PCB Defect Inspector will be documented here.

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
