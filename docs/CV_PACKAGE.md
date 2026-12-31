# CV / LinkedIn Package — PCB Defect Inspector (v0.11.0)

Repository: https://github.com/f23040133/pcb-defect-inspector  
Technical Report (PDF): https://github.com/f23040133/pcb-defect-inspector/blob/main/docs/TECHNICAL_REPORT.pdf

## One-line CV entry

Built PCB Defect Inspector, a reproducible computer-vision platform for PCB
anomaly detection featuring an 86K-param Two-Stream Siamese CNN (DeepPCB
official test: IoU 0.50 F1 0.835, 97.2% class accuracy, 6-class mAP 0.751),
frozen DINOv2 greedy-coreset detection on VisA (AUROC 0.887), and a 6-page
technical report.

## Three-bullet CV version

- **PCB Defect Inspector** (Python, PyTorch, NumPy, ONNX, FastAPI, Docker):
  end-to-end PCB inspection platform with synthetic defect generation,
  hardened FastAPI/web inspector (`/api/inspect/device`, threadpool,
  decompression-bomb guard), ONNX 5×5-blur parity (`atol=1e-4`), and an
  untested ESP32-CAM firmware draft; 57 automated tests, CI (`ruff` + `mypy`),
  MIT licence.
- Designed and trained an 86K-parameter **Two-Stream Siamese CNN** with joint
  7-class classification and 4-D box refinement on DeepPCB `trainval` (disjoint
  group-folder validation, 4.2 min on CPU): improved official-test IoU 0.50
  box F1 **0.463 → 0.835** (+37.2 pp), matched defect-class accuracy
  **85.3% → 97.2%**, official class-aware F-score **0.692 → 0.833**, and
  6-class mAP **0.556 → 0.751** (with 95% bootstrap CIs and honest proposal-recall
  ceiling analysis vs. authors' 98.6% mAP).
- Evaluated frozen DINOv2 ViT-S/14 on VisA PCB1–PCB4 (CC BY 4.0, normal-only,
  fixed pixel protocol incl. normal all-zero masks, 3 seeds): mean image AUROC
  **0.872** / pixel AUROC **0.965** / AUPRO **0.814** (all train normals);
  controlled ablation showed greedy k-centre coreset adds **+5.5 pp AUROC**
  (`0.832 → 0.887`) while 3×3 local averaging over-smooths last-layer ViT
  tokens (`0.887 → 0.824`). Authored a 6-page technical report (PDF + Markdown).

## Supervisor summary (one paragraph)

PCB Defect Inspector (`v0.11.0`) is a reproducible research-engineering
platform for industrial visual anomaly detection, aligned with my ongoing
undergraduate thesis on Vision-Transformer anomaly detection (INP-Former /
ViT). It spans both reference-guided inspection on DeepPCB and normal-only
anomaly detection on VisA PCB1–PCB4 under leak-free group-folder validation
splits, 1,000-resample 95% bootstrap confidence intervals, and SHA-256 run
provenance. On DeepPCB, a compact 86K-parameter Two-Stream Siamese CNN with
joint 7-class classification and 4-D box refinement lifts IoU 0.50 F1 from
0.463 to 0.835, matched class accuracy from 85.3% to 97.2%, and official
6-class mAP from 0.556 to 0.751 (including +24.7 pp AP on mousebite and +28.9
pp on pin-hole), while pinpointing upstream proposal recall (0.807) as the
exact remaining gap to supervised deep detectors (98.6% mAP). On VisA, a
3-seed ablation demonstrates that greedy k-centre coreset improves image AUROC
by +5.5 pp (`0.832 → 0.887`), whereas PatchCore-style 3×3 local averaging
degrades last-layer ViT tokens (`0.887 → 0.824`) due to over-smoothing. Full
evidence, protocols, and limitations (no factory photographs or physical
hardware validation yet) are documented in `docs/TECHNICAL_REPORT.pdf`.
