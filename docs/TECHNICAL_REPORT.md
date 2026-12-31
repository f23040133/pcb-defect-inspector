# PCB Defect Inspector: Reproducible Reference-Guided Deep Inspection and Normal-Only Vision Transformer Anomaly Detection

**Author:** Myan Uddin (Computer Science, Nanjing University of Posts and Telecommunications)  
**Version:** v0.11.0 · **Date:** December 31, 2026  
**Repository:** https://github.com/f23040133/pcb-defect-inspector (MIT Licence)

---

## Abstract

Automated optical inspection (AOI) of printed circuit boards spans two distinct operational regimes: **reference-guided inspection**, where an aligned golden template is available for a known board design, and **normal-only anomaly detection**, where only defect-free training images exist without per-board templates. This report presents *PCB Defect Inspector* (v0.11.0), an end-to-end research and engineering platform covering both regimes across two public benchmarks (DeepPCB and VisA PCB1–PCB4) alongside a deterministic synthetic testbed, a hardened FastAPI/web inspector, ONNX export with exact numerical parity, and an untested ESP32-CAM firmware draft.

On the official 500-image DeepPCB test split, we enforce a leak-free evaluation protocol using disjoint board-design group-folder validation, detector-only validation crops (excluding ground-truth-centred oracle crops), 1,000-resample image-level 95% bootstrap confidence intervals, and official class-aware evaluation. Replacing a handcrafted NumPy softmax classifier with an 86K-parameter **Two-Stream Siamese CNN (`SiameseDefectCNN`)** with joint 7-class classification and 4-D bounding-box refinement improves class-agnostic box F1 at IoU 0.33 from **0.810 to 0.858** (95% CI 0.840–0.875), IoU 0.50 F1 from **0.463 to 0.835** (+37.2 percentage points), matched defect-class accuracy from **85.3% to 97.2%**, official class-aware F-score from **0.692 to 0.833**, and 6-class mAP from **0.556 to 0.751** (including +24.7 pp AP on `mousebite` and +28.9 pp AP on `pin-hole`), while training in 4.2 minutes on a single CPU thread. On VisA PCB1–PCB4 under a corrected normal-only pixel protocol (including normal test images with all-zero masks, `NEAREST` mask resizing, and 256-threshold linearly interpolated AUPRO), frozen quantized DINOv2 ViT-S/14 kNN patch memory reaches mean image AUROC **0.872 ± 0.006**, pixel AUROC **0.965 ± 0.001**, and AUPRO **0.814 ± 0.003**. A controlled 3-seed ablation shows that farthest-first greedy k-centre coreset selection improves image AUROC by **+5.5 pp** over random subsampling (`0.832 → 0.887`), whereas PatchCore-style 3×3 local spatial averaging degrades last-layer ViT tokens (`0.887 → 0.824`) by over-smoothing fine PCB features. All remaining gaps to supervised deep detectors (DeepPCB authors' 98.6% mAP) and full-precision mid-layer PatchCore (~95.1% VisA AUROC) are analysed transparently.

---

## 1. Contributions

1. **Leak-free, reproducible evaluation protocols with uncertainty quantification:** Shared public protocol primitives (`protocol.py`) implementing greedy box matching, disjoint DeepPCB group-folder validation splits, official `trainval`/`test` group-overlap disclosure, 1,000-resample image-level 95% bootstrap confidence intervals, exact official class-aware DeepPCB mAP/F-score scoring, and SHA-256 run provenance (`provenance.py`).
2. **CPU-efficient Two-Stream Siamese CNN with box refinement (`deeppcb_cnn.py`):** A compact 86K-parameter Siamese CNN operating on aligned 32×32 test/template crop pairs with difference fusion (`[f_test, f_tpl, f_test - f_tpl, |f_test - f_tpl|]`), raising DeepPCB IoU 0.50 F1 by +37.2 pp and 6-class mAP by +19.5 pp over the linear baseline without a GPU.
3. **Corrected VisA normal-only evaluation and ViT coreset/aggregation ablation (`visa.py`, `metrics.py`):** Fixed AUPRO via 256-threshold monotone linear interpolation at `max_fpr = 0.3` (unit-tested: random scores ≈ 0.15 ± 0.01, perfect = 1.0), included normal test images in pixel metrics, and ablated tiling resolution, greedy k-centre coreset, and 3×3 local averaging across 3 seeds.
4. **Hardened inspection software loop:** Vectorised connected-component box extraction (<1 s on worst-case 1600×1600 masks), ONNX export with 5×5 edge-padded `AveragePool` blur parity (`atol = 1e-4`), FastAPI threadpool offloading, streamed upload and decompression-bomb HTTP 422 guards, compact `<2 KB` microcontroller endpoint (`/api/inspect/device`), and 54 automated tests at 75% branch coverage with `ruff` and `mypy` enforced in CI.

---

## 2. Related Work

**Industrial Visual Anomaly Detection.** Memory-bank and distribution-based methods dominate normal-only inspection when defective training samples are scarce. PaDiM [Defard et al., ICPR 2021] models per-location patch Gaussians via Mahalanobis distance, whereas PatchCore [Roth et al., CVPR 2022] aggregates mid-level CNN neighbourhood features and applies greedy k-centre coreset subsampling to achieve ~95.1% mean image AUROC on VisA. Vision-language and foundation-model approaches such as WinCLIP [Jeong et al., CVPR 2023] and DINOv2 [Oquab et al., TMLR 2024] enable training-free patch representations, while prototype-reconstruction transformers such as INP-Former [Luo et al., CVPR 2025] extract normal prototypes directly from test-time context.

**PCB Defect Benchmarks.** DeepPCB [Tang et al., 2019] provides 1,500 aligned, binarised template/test pairs (1,000 `trainval`, 500 `test`) across six defect classes (`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`), where supervised deep object detectors reach 98.6% mAP and 98.2% class-aware F-score at IoU 0.33. VisA [Zou et al., ECCV 2022] (CC BY 4.0) provides four high-resolution colour PCB categories (`pcb1`–`pcb4`, ~904 normal training images and 200–201 test images each) without aligned templates, testing true normal-only localisation.

---

## 3. System Architecture and Methods

### 3.1 Reference-Guided DeepPCB Pipeline and Architecture Choice

We compare four methods on DeepPCB under explicit supervision levels:

1. **Classical Reference Difference (`template`):** Phase-correlation alignment, RMS RGB difference smoothed with a 5×5 box blur, and local-mean-ranked peak boxes (`peak_threshold = 0.95`, `box_size = 48`, selected by committed group-split sweep).
2. **DINOv2 Template Feature Difference (`template`):** Frozen quantized DINOv2 ViT-S/14 ONNX over 2×2 tiles (32×32 token grid); each test patch is scored by cosine distance to its nearest token in that board's own aligned template.
3. **Reference + NumPy Softmax Classifier (`template + labelled`):** Lightweight ~8 KB multinomial logistic regression over handcrafted difference/gradient/spatial-bin crop features, filtering false-positive proposals.
4. **Reference + Two-Stream Siamese CNN (`template + labelled`):** Our Phase 3 deep model (`SiameseDefectCNN`, 86,235 parameters).

**Why a Two-Stream Siamese CNN instead of YOLOv8n?** On our 4-core CPU environment (no GPU), training a full 640×640 single-stage detector like YOLOv8n from scratch takes hours and discards DeepPCB's strongest inductive bias: the aligned defect-free template. Instead, `SiameseDefectCNN` feeds aligned 32×32 grayscale test and template crops through a shared 4-stage stride-2 convolutional encoder (`1 → 16 → 32 → 64 → 64` with BatchNorm + ReLU), fuses `[f_test, f_tpl, f_test - f_tpl, |f_test - f_tpl|]` via a 1×1 bottleneck (`256 → 96`) and global average pooling, and branches into two heads:

- **7-class classification head** (`background` + 6 defect classes) trained with inverse-frequency class-weighted cross-entropy;
- **4-D box-refinement head** predicting normalised `(dx, dy, dw, dh)` offsets relative to the 48×48 candidate box, trained with Smooth L1 loss on positive proposals only.

Training uses AdamW (`lr = 1e-3`, CosineAnnealingLR, 15 epochs, batch size 128, random horizontal/vertical flip symmetries, single CPU thread to avoid container OpenMP spin-wait contention) and completes in **4.2 minutes**.

### 3.2 Normal-Only VisA Pipeline

For VisA (`pcb1`–`pcb4`), where no aligned golden template exists, each image is tiled (`1×1` or `2×2`) and encoded with frozen quantized DINOv2 ViT-S/14 ONNX into L2-normalised patch tokens. Normal training tokens per category are subsampled via either seeded random sampling or farthest-first **greedy k-centre coreset** selection (`greedy_kcenter_coreset`), with optional 3×3 edge-padded local neighbourhood averaging. Test patches are scored by nearest-neighbour cosine distance to the memory bank, and the image anomaly score is the mean of the top-16 patch distances.

---

## 4. Experimental Protocols and Reproducibility

- **Disjoint DeepPCB Group-Folder Validation:** Official DeepPCB `trainval.txt` spans 7 board-design groups (`group00041`, `group13000`, `group20085`, `group44000`, `group50600`, `group77000`, `group92000`). Rather than hashing individual images (which leaks board designs across train and validation), `protocol.split_by_group` holds out two complete groups (`group77000`, `group92000`; 211 images) for validation and trains on the remaining five groups (789 images).
- **No Oracle Crops in Validation:** While ground-truth-centred crops augment training positives, validation evaluates strictly on detector-proposed candidates (`validation_includes_gt_crops = false`). Keep thresholds are selected by sweeping `[0.10, 0.90]` on validation box F1 at IoU 0.33, persisted directly in `.npz`/`.pt` weights, and frozen for a single official test pass.
- **Official Split Group Overlap Disclosure:** Auditing `trainval.txt` against `test.txt` reveals that **7 of 11 official test groups** appear in `trainval`, while **4 test groups** (`group12000`, `group12100`, `group12300`, `group90100`) are unseen. Official test numbers therefore reflect mixed seen/unseen-group generalisation.
- **Official DeepPCB Class-Aware Evaluation:** Predictions are exported as 500 `x1,y1,x2,y2,confidence,type` files plus `submit.zip`. Because the authors' legacy `evaluation/script.py` requires Python 2.7 and `Polygon2`, `evaluate_deeppcb_class_aware` implements its exact greedy IoU > 0.33 class-matching and `compute_ap` formulas alongside standard 6-class mAP.
- **VisA Fixed Pixel Protocol:** Official Amazon layout keyed by root-relative path from `split_csv/1cls.csv` (SHA-256 `a48557e6...`, failing loudly on unmapped files). All official test images (402 normal + 400 anomalous) are included in pixel AUROC and AUPRO (normal images contribute all-zero masks), masks are resized with `NEAREST` to 128×128 (no bilinear dilation), and AUPRO integrates a 256-threshold monotone PRO curve with linear interpolation at `max_fpr = 0.3`.

---

## 5. Results and Honest SOTA Comparison

### 5.1 DeepPCB Official Test Split (500 Images, 3,140 GT Boxes)

| Method | Supervision | Class-Agnostic F1 @ 0.33 (95% CI) | Class-Agnostic F1 @ 0.50 (95% CI) | Matched Cls Acc | Official Class-Aware F-score (95% CI) | Official 6-Class mAP |
|---|---|---:|---:|---:|---:|---:|
| Classical reference | template | 0.609 (0.582–0.639) | 0.346 (0.326–0.368) | — | — | — |
| DINOv2 template feature diff | template | 0.660 | 0.334 | — | — | — |
| Reference + NumPy softmax | template + labelled | 0.810 (0.789–0.831) | 0.463 (0.441–0.484) | 85.3% | 0.692 (0.671–0.714) | 0.556 |
| **Reference + SiameseDefectCNN** | **template + labelled** | **0.858 (0.840–0.875)** | **0.835 (0.816–0.852)** | **97.2%** | **0.833 (0.815–0.851)** | **0.751** |
| *DeepPCB authors (deep detector)* | *template + labelled* | — | — | — | *0.982* | *0.986* |

**Key Findings on DeepPCB:**
1. **Box refinement solves the IoU 0.50 bottleneck:** Class-agnostic F1 at IoU 0.50 jumps from **0.463 → 0.835** (+37.2 pp), directly validating our Phase 1 error-analysis hypothesis that fixed 48×48 peak boxes limited strict-IoU localisation.
2. **Siamese difference features dramatically improve classification and false-positive rejection:** False positives drop **2,654 → 517 (softmax) → 196 (SiameseDefectCNN)**, precision reaches **0.927**, and matched defect-class accuracy rises from **85.3% → 97.2%** (95% CI 96.5%–97.8%).
3. **Per-class official AP gains on hard small defects (`mousebite` and `pin-hole`):**

| Defect Class | GT Boxes | Softmax AP | SiameseDefectCNN AP | Siamese Precision / Recall / F1 | Gain in AP |
|---|---:|---:|---:|---:|---:|
| copper | 464 | 0.781 | **0.857** | 0.941 / 0.892 / 0.916 | +0.076 |
| short | 478 | 0.657 | **0.837** | 0.924 / 0.845 / 0.883 | +0.180 |
| pin-hole | 470 | 0.427 | **0.716** | 0.955 / 0.728 / 0.826 | **+0.289** |
| open | 659 | 0.523 | **0.713** | 0.901 / 0.788 / 0.840 | +0.190 |
| spur | 483 | 0.515 | **0.706** | 0.907 / 0.710 / 0.797 | +0.191 |
| mousebite | 586 | 0.430 | **0.677** | 0.804 / 0.701 / 0.749 | **+0.247** |

4. **Why a gap to 98.6% mAP remains (honest failure analysis):** `SiameseDefectCNN` achieves 92.7% precision and 97.2% classification accuracy on proposed candidates, yet overall recall is **0.797** (636 missed defects). Because the upstream classical peak-box proposal stage itself only reaches **0.807** recall, the remaining gap to supervised end-to-end detectors (98.6% mAP) is **dominated by proposal recall**, especially for small `mousebite` (70.1% recall) and `pin-hole` (72.8% recall) defects whose binarised difference signal is suppressed by the 5×5 blur and 48 px suppression radius.

### 5.2 VisA PCB1–PCB4 Normal-Only Results and Ablation

Using all official training normals per category (~904/category, 2×2 tiling, 4,096 random tokens, 3 seeds `[7, 11, 23]`):

| Category | Train Normals | Test (Norm/Anom) | Image AUROC | Image AP | Pixel AUROC | AUPRO (@0.3) | Best Pixel F1 (diag.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pcb1 | 904 | 100 / 100 | 0.880 ± 0.011 | 0.856 ± 0.008 | 0.994 ± 0.001 | 0.902 ± 0.008 | 0.735 ± 0.015 |
| pcb2 | 901 | 100 / 100 | 0.745 ± 0.017 | 0.707 ± 0.026 | 0.932 ± 0.001 | 0.770 ± 0.002 | 0.196 ± 0.018 |
| pcb3 | 905 | 101 / 100 | 0.890 ± 0.005 | 0.901 ± 0.002 | 0.965 ± 0.001 | 0.738 ± 0.005 | 0.362 ± 0.007 |
| pcb4 | 904 | 101 / 100 | 0.975 ± 0.006 | 0.973 ± 0.007 | 0.967 ± 0.001 | 0.845 ± 0.011 | 0.288 ± 0.002 |
| **Mean (ours, all train)** | **903.5** | **402 / 400** | **0.872 ± 0.006** | **0.859 ± 0.010** | **0.965 ± 0.001** | **0.814 ± 0.003** | **0.395 ± 0.006** |

**Controlled 3-Seed VisA Ablation** (`train_limit = 50`, `memory_size = 1,024`, all official test images, `docs/results/visa-ablation.json`):

| Configuration | Image AUROC | Pixel AUROC | AUPRO (@0.3) | Best Pixel F1 (diag.) |
|---|---:|---:|---:|---:|
| `tiles=1`, random subsample | 0.808 ± 0.012 | 0.925 | 0.603 | 0.309 |
| `tiles=2`, random subsample | 0.832 ± 0.014 | 0.949 | 0.774 | 0.333 |
| **`tiles=2`, greedy k-centre coreset** | **0.887 ± 0.009** | **0.959** | **0.798** | **0.407** |
| `tiles=2`, greedy k-centre + 3×3 local avg | 0.824 ± 0.002 | 0.931 | 0.654 | 0.368 |

**Ablation Takeaways & SOTA Context:**
- Increasing spatial resolution (`tiles=1 → 2`) boosts AUPRO by **+17.1 pp** (`0.603 → 0.774`).
- Replacing random subsampling with **greedy k-centre coreset** adds **+5.5 pp Image AUROC** (`0.832 → 0.887`) and **+7.4 pp Best Pixel F1** (`0.333 → 0.407`), surpassing the 4,096-token random baseline even with 50 training images and cutting seed variance (`±0.014 → ±0.009`).
- **Negative result — 3×3 local averaging hurts last-layer ViT tokens (`0.887 → 0.824`):** Unlike mid-level CNN feature maps in PatchCore [Roth et al., CVPR 2022], last-layer DINOv2 ViT tokens already incorporate global self-attention context; applying an additional 3×3 spatial blur over-smooths small PCB defects.
- **Honest SOTA gap:** Published full-precision mid-layer PatchCore achieves ~95.1% mean image AUROC across VisA [Zou et al., ECCV 2022], and recent transformer methods (INP-Former) exceed 96%. Our quantized last-layer ONNX ViT-S/14 (`0.887` with greedy coreset) lacks intermediate-layer multi-scale patch features and native-resolution scoring, explaining the ~6–7 pp gap.

### 5.3 Qualitative Real-Data Visualisation (VisA PCB1–PCB4, CC BY 4.0)

![VisA PCB1-PCB4 real-data qualitative anomalies and DINOv2 kNN overlays](../assets/visa-qualitative-real.png)

*Figure 1: Real anomalous PCB test images from VisA `pcb1`–`pcb4` (left), ground-truth defect masks (centre), and frozen DINOv2 kNN anomaly heatmap overlays (right). Source images/masks: VisA (Visual Anomaly), Amazon Science (Zou et al., ECCV 2022), CC BY 4.0. DeepPCB images are intentionally omitted from redistribution due to research-use-only licensing.*

---

## 6. Limitations and Future Work

1. **Proposal-recall ceiling on DeepPCB:** Replacing the classical peak-box proposal stage with a lightweight end-to-end two-stream FPN or anchor-free detector trained on GPU is the clearest path from 0.751 toward >0.95 mAP.
2. **Mid-layer ViT features on VisA:** Exporting intermediate ViT blocks (e.g., blocks 4, 8, 12 of DINOv2 ViT-S/14) rather than relying on a last-layer quantized ONNX graph should recover fine local texture without over-smoothing.
3. **Domain gap and physical hardware validation:** DeepPCB images are binarised crops with synthetic defects, and no consented real photographed boards, Raspberry Pi latency measurements, or compiled/tested ESP32-CAM hardware runs have been completed yet. These remain the explicit gate for v1.0.0.
4. **Normal-board false-alarm rate on DeepPCB:** Every DeepPCB test image contains defects; factory acceptance requires an independent defect-free board stream.

---

## References

- Defard, T., Setkov, A., Loesch, A., & Audigier, R. (2021). *PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization*. ICPR Workshops.
- Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A., & Dabeer, O. (2023). *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. CVPR.
- Luo, W., et al. (2025). *Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection (INP-Former)*. CVPR.
- Oquab, M., et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision*. TMLR.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*. CVPR.
- Tang, S., He, F., Huang, X., & Yang, J. (2019). *Online PCB Defect Detector on a New PCB Defect Dataset (DeepPCB)*. arXiv:1902.06197.
- Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA)*. ECCV.
