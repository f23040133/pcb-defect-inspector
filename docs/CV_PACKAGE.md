# CV / LinkedIn Package — PCB Defect Inspector

Repository: https://github.com/f23040133/pcb-defect-inspector

## One-line CV entry

Built PCB Defect Inspector, a computer-vision system for PCB anomaly
detection with synthetic defect generation, a defect classifier, frozen DINOv2
baselines and public-dataset benchmarks (DeepPCB official-test class-agnostic
box F1 0.827 at IoU 0.33; VisA PCB normal-only image AUROC 0.872 / AUPRO 0.814).

## Three-bullet CV version

- **PCB Defect Inspector** (Python, NumPy, ONNX, FastAPI, Docker): synthetic
  PCB/defect generation with exact masks, reference inspection, alignment,
  browser web inspector, REST API and an untested ESP32-CAM capture firmware draft.
- Benchmarked on DeepPCB (500-image official test, class-agnostic box F1 at
  IoU 0.33): classical reference (template) 0.609 → trainval-trained defect
  classifier (template + labelled) 0.827 (precision 0.872, recall 0.786, 85.7%
  matched defect-class accuracy); frozen DINOv2 template feature difference
  baseline 0.660 (vs authors' supervised 98.6% mAP / 98.2% class-aware F-score).
- Normal-only anomaly detection on VisA PCB categories (CC BY 4.0, all official
  training normals, 3 seeds, DINOv2 kNN patch memory) with mean image AUROC
  0.872 ± 0.006, pixel AUROC 0.965 ± 0.001, AUPRO 0.814 ± 0.003; automated
  tests, CI on Python 3.11/3.12, ruff clean, MIT licence.

## LinkedIn project description

PCB Defect Inspector is my flagship computer-vision project on industrial
visual anomaly detection. It generates synthetic PCBs with exact defect
masks, inspects boards against a normal reference, classifies six defect
types, and benchmarks classical, classifier and frozen DINOv2 methods on the
DeepPCB and VisA public datasets. It ships with a browser inspector, FastAPI
service, Docker packaging, ONNX export and honest error analysis — including
where it fails (small mousebite/pin-hole defects) and what I would try next.
Real-board and hardware validation are the next milestones.

## Short post draft (not posted)

I built a PCB defect inspection system end to end: synthetic data, anomaly
detection, a defect classifier, frozen DINOv2 baselines, and public benchmarks.
DeepPCB official test (class-agnostic box F1 @ IoU 0.33): 0.609 (classical) →
0.827 (with classifier). VisA PCB normal-only: image AUROC 0.872, AUPRO 0.814.
The failures taught me more than the wins — small defects are still hard.
Code: github.com/f23040133/pcb-defect-inspector

## Supervisor summary (one paragraph)

PCB Defect Inspector is a reproducible research-engineering platform for
industrial visual anomaly detection, aligned with my ongoing undergraduate
thesis on Vision-Transformer anomaly detection. It combines structure-aware
synthetic defect generation, reference-based inspection, a supervised candidate
classifier and frozen DINOv2 patch-token baselines (template feature difference
on DeepPCB and kNN patch memory on VisA), evaluated under frozen protocols with
per-class error analysis. The classifier pipeline reaches class-agnostic box F1
0.827 at IoU 0.33 on the DeepPCB official test split (vs 0.660 for DINOv2
template feature difference and the authors' 98.6% mAP / 98.2% class-aware
F-score with supervised detectors); on VisA PCB normal-only evaluation across
all official training normals (3 seeds), DINOv2 kNN patch memory reaches mean
image AUROC 0.872 and AUPRO 0.814. Limitations (no factory data yet, untested
ESP32 firmware draft, no hardware validation) are documented rather than hidden.

## Demo video script outline (90 seconds)

1. (0–10s) Problem: one missed solder defect can kill a board; manual AOI
   review is slow.
2. (10–30s) Web inspector: upload test + reference, show overlay, heatmap,
   boxes, latency.
3. (30–50s) Synthetic generator: four defect types with exact masks.
4. (50–70s) Benchmarks: DeepPCB class-agnostic box F1 0.609 → 0.827 with
   classifier; DINOv2 template feature difference 0.660; VisA normal-only
   DINOv2 kNN AUROC 0.872 / AUPRO 0.814.
5. (70–85s) Error analysis: mousebite/pin-hole misses, next experiments.
6. (85–90s) Repo link, MIT licence, invitation to reproduce.
