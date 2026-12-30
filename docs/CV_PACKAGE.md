# CV / LinkedIn Package — PCB Defect Inspector

Repository: https://github.com/f23040133/pcb-defect-inspector

## One-line CV entry

Built PCB Defect Inspector, a computer-vision system for PCB anomaly
detection with synthetic defect generation, a defect classifier, DINOv2
PatchCore and public-dataset benchmarks (DeepPCB official-test F1 0.827).

## Three-bullet CV version

- **PCB Defect Inspector** (Python, NumPy, ONNX, FastAPI, Docker): synthetic
  PCB/defect generation with exact masks, reference inspection, alignment,
  browser web inspector, REST API and ESP32-CAM firmware package.
- Benchmarked on DeepPCB (500-image official test): classical reference
  F1 0.609 → trainval-trained defect classifier F1 0.827 at IoU 0.33
  (precision 0.872, recall 0.786, 85.7% matched defect-class accuracy);
  frozen DINOv2 PatchCore baseline F1 0.660.
- Normal-only anomaly detection on VisA PCB categories (CC BY 4.0) with
  mean image AUROC 0.877, pixel AUROC 0.940, AUPRO 0.716; 30 automated tests, CI on
  Python 3.11/3.12, ruff/mypy clean, MIT licence.

## LinkedIn project description

PCB Defect Inspector is my flagship computer-vision project on industrial
visual anomaly detection. It generates synthetic PCBs with exact defect
masks, inspects boards against a normal reference, classifies six defect
types, and benchmarks classical, classifier and DINOv2 PatchCore methods on
the DeepPCB and VisA public datasets. It ships with a browser inspector,
FastAPI service, Docker packaging, ONNX export and honest error analysis —
including where it fails (small mousebite/pin-hole defects) and what I would
try next. Real-board and hardware validation are the next milestones.

## Short post draft (not posted)

I built a PCB defect inspection system end to end: synthetic data, anomaly
detection, a defect classifier, DINOv2 PatchCore, and public benchmarks.
DeepPCB official test: F1 0.609 (classical) → 0.827 (with classifier).
The failures taught me more than the wins — small defects are still hard.
Code: github.com/f23040133/pcb-defect-inspector

## Supervisor summary (one paragraph)

PCB Defect Inspector is a reproducible research-engineering platform for
industrial visual anomaly detection, aligned with my thesis on
Vision-Transformer anomaly detection. It combines structure-aware synthetic
defect generation, reference-based inspection, a supervised candidate
classifier and frozen DINOv2 PatchCore, evaluated under frozen protocols on
DeepPCB and VisA with per-class error analysis. The classifier pipeline
reaches F1 0.827 on the DeepPCB official test split; DINO features alone
reach 0.660, with complementary failure modes that motivate my next research
direction. Limitations (no factory data yet, no hardware validation) are
documented rather than hidden.

## Demo video script outline (90 seconds)

1. (0–10s) Problem: one missed solder defect can kill a board; manual AOI
   review is slow.
2. (10–30s) Web inspector: upload test + reference, show overlay, heatmap,
   boxes, latency.
3. (30–50s) Synthetic generator: four defect types with exact masks.
4. (50–70s) Benchmarks: DeepPCB F1 0.609 → 0.827 with classifier; DINO
   PatchCore 0.660; VisA normal-only AUROC 0.877.
5. (70–85s) Error analysis: mousebite/pin-hole misses, next experiments.
6. (85–90s) Repo link, MIT licence, invitation to reproduce.
