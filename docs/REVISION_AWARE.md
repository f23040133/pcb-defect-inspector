# ECO-Conditioned Bidirectional Revision Verification for PCB Inspection

**Status:** Phases A & B complete (synthetic paired generator, 200-sample board-disjoint pilot, 3 reference-difference baselines vs. ECO-Conditioned Method v1, frozen test evaluation with 1,000-resample 95% bootstrap CIs, and camera-perturbation stress test).  
**Modules:** [`revision.py`](../src/pcb_defect_inspector/revision.py) · [`revision_verifier.py`](../src/pcb_defect_inspector/revision_verifier.py) · **Data Card:** [`REVISION_DATASET_CARD.md`](REVISION_DATASET_CARD.md) · **Result JSONs:** [`revision-eco-pilot-v1-summary.json`](results/revision-eco-pilot-v1-summary.json) · [`revision-phase-b-benchmark.json`](results/revision-phase-b-benchmark.json)

---

## 1. Research Question

Standard reference-based automated optical inspection (AOI) assumes that **every visual difference** between a golden reference board and a board under test is a defect. In real electronics manufacturing and prototyping, however, boards frequently transition across engineering revisions (`Rev-A -> Rev-B`) governed by an **Engineering Change Order (ECO)** — adding bypass capacitors, depopulating (`DNP`) obsolete components, swapping resistor/capacitor values, rerouting copper traces, or updating silkscreen markings.

Naive spatial masking ("ignore differences inside ECO bounding boxes") fails in three critical shop-floor scenarios:

1. **Unapplied or incomplete ECO execution:** the factory forgets an authorised change (`missing_authorised_change`) or executes only half of it (`partial_change`, e.g., updating a silkscreen value plaque while leaving the old component reel populated, or cutting an old trace without completing the new jumper).
2. **Co-located manufacturing defects:** a real soldering defect (`solder_bridge`, `burn_mark`, `scratch`, or knocked-off `missing_component`) occurs *inside* the reworked ECO bounding box (`defect_inside_authorised`). Masking out the ECO box blinds the inspector right where human/rework soldering risk is highest.
3. **Imperfect shop-floor documentation:** an unlogged board modification occurs outside the ECO (`incomplete_note`), or an ECO packet contains stale/erroneous coordinates or non-existent targets (`wrong_note`).

**Core Research Question:**  
> *Given an aligned `(Rev-A, Rev-B)` PCB image pair and a structured/natural-language ECO specification, can a lightweight conditioned verifier perform **bidirectional verification** — confirming that all authorised changes occurred completely while simultaneously localising unauthorised defects (even inside authorised regions) and flagging inconsistent ECO notes?*

---

## 2. Related Work & Research Gap

- **Instruction-Guided Anomaly vs. Benign Change Classification — VELM (2025):** Mokhtar et al., *"Detect, Classify, Act: Categorizing Industrial Anomalies with Multi-Modal Large Language Models"* (CVPR 2025 Workshop on Visual Anomaly and Novelty Detection / VAND, arXiv:2505.02626), pair a single-image anomaly localiser (Vision Expert) with user-defined text rules in a multimodal LLM to classify detected anomalies and separate negligible/admissible variations from critical defects on MVTec-AC and VisA-AC. Related vision-language anomaly systems (AnomalyGPT, MultiADS) similarly use text prompts to characterise single-image anomalies.
- **Reference-Guided & Prototype PCB Inspection:** Classical golden-template subtraction, two-stream Siamese CNNs (such as [`SiameseDefectCNN`](../src/pcb_defect_inspector/deeppcb_cnn.py) on DeepPCB), and normal-only feature memory banks (PatchCore, Roth et al., CVPR 2022; INP-Former, Luo et al., CVPR 2025) treat *all* deviations from the template or normal prototype distribution as defects, offering no mechanism to condition acceptance on an explicit revision specification.

### Our Distinct Gap

| Dimension | Single-Image VLM Filtering (e.g., VELM 2025) | Classical / Siamese Template AOI | **This Pilot (ECO-Conditioned Revision Verification)** |
| :--- | :--- | :--- | :--- |
| **Visual Input** | Single query image + anomaly contour | Aligned `(Template, Test)` pair (static design) | **Paired `(Rev-A, Rev-B)` images across a design revision** |
| **Conditioning Signal** | Static class rules ("scratches < X are admissible") | None (every difference is anomalous) | **Per-revision structured ECO JSON + natural-language note** |
| **Verification Direction** | One-way post-hoc filtering of detected anomalies | One-way difference detection | **Bidirectional:** verifies *presence* of required ECO changes **and** *absence* of unauthorised defects |
| **Co-located Rework Defects** | Not modelled | Flagged, but indistinguishable from valid ECOs | **Explicit `defect_inside_authorised` hard case** |
| **Noisy Documentation** | Assumes user prompt is ground-truth policy | N/A | **Tests `incomplete_note` and `wrong_note` (`wrong_location` / `not_present`)** |

---

## 3. Dataset Taxonomy & Visualisation (Phase A)

<div align="center">
<img src="../assets/revision-pilot-samples.png" alt="7 hard-case categories in the ECO-Conditioned PCB Revision Pilot" width="700">
<br>
<sub><b>Figure 1:</b> Deterministic samples across all 7 hard-case categories (`assets/revision-pilot-samples.png`). Cyan boxes show input ECO bounding boxes; Column 3 overlays `authorised_mask` (emerald), `defect_mask` (crimson), and unmasked pixel differences (amber).</sub>
</div>

### Seven Hard-Case Categories & 200-Sample Pilot Split

Input `eco/*.json` files contain **only** shop-floor ECO claims (`eco_id`, `board_id`, `from_revision`, `to_revision`, `natural_language`, and `entries` with `entry_id`, `change_type`, `designator`, `bbox`, `description`); ground-truth audit labels live exclusively in `labels/*.json`. Splits are strictly board-disjoint (`24` `train` / `8` `validation` / `8` `test` unique base boards).

| `hard_case` | Board Verdict | `eco_compliant` | `has_unauthorised_defect` | Pixel & Mask Invariant | Pilot Count (`train / val / test`) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `correct_change` | `accept` | `True` | `False` | `(Rev-B != Rev-A)` equals `authorised_mask > 0`; `defect_mask == 0` | 30 (`18 / 6 / 6`) |
| `missing_authorised_change` | `reject` | `False` | `False` | Omitted ECO entry has `Rev-B == Rev-A` inside its `bbox` while `authorised_mask > 0` | 29 (`17 / 6 / 6`) |
| `partial_change` | `reject` | `False` | `False` | `(Rev-B != Rev-A)` is a strict subset (`8%–90%`) of `authorised_mask > 0` | 29 (`17 / 6 / 6`) |
| `defect_inside_authorised` | `reject` | `True` | `True` | ECO change applied + physical defect overlapping `authorised_mask` (`> 0` px) | 29 (`17 / 6 / 6`) |
| `defect_outside_authorised` | `reject` | `True` | `True` | ECO change applied + physical defect strictly disjoint from `authorised_mask` (`0` px) | 29 (`17 / 6 / 6`) |
| `incomplete_note` | `reject` | `False` | `False` | Two board changes applied, one omitted from ECO (`(Rev-B != Rev-A)` outside `authorised_mask`) | 27 (`17 / 5 / 5`) |
| `wrong_note` | `reject` | `False` | `False` | ECO lists `wrong_location` (`IoU = 0` with true change) or `not_present` (bare-board target) | 27 (`17 / 5 / 5`) |

---

## 4. Phase B Baselines & ECO-Conditioned Method v1

At inference time, every method receives **only** `(rev_a_image, rev_b_image, eco_dict)`. All trainable parameters of Method v1 are fitted strictly on `train` (`120` samples, `24` boards), and all operating thresholds are selected strictly on `validation` (`40` samples, `8` disjoint boards) by maximising validation balanced accuracy before a single frozen evaluation on `test` (`40` samples, `8` unseen boards).

1. **Baseline 1a — No-Note Reference Difference (`NoNoteReferenceBaseline`):** runs [`inspect_against_reference`](../src/pcb_defect_inspector/detector.py) with `Rev-A` as the golden reference (`validation`-selected `threshold = 0.12`).
2. **Baseline 1b — Simple ECO Masking (`SimpleECOMaskingBaseline`):** zeroes raw RGB differences inside `eco.entries[*].bbox` (padded by `2 px` to prevent `5x5` box-blur edge bleed) and runs the reference detector outside (`validation`-selected `threshold = 0.12`).
3. **Baseline 1c — Masking + Stricter Inside Threshold (`MaskingPlusStrictInsideBaseline`):** adds an unclipped smoothed RMS-difference detector inside ECO boxes with a stricter threshold (`validation`-selected `outside_threshold = 0.12`, `inside_threshold = 0.78`).
4. **Method v1 — ECO-Conditioned Bidirectional Verifier (`ECOConditionedVerifier`):**
   - *Type-conditioned pixel-transition suppression (inside ECO boxes):* represents each changed pixel inside `entry.bbox` by a 17-D transition vector `[RGB_A, RGB_B, dRGB, mean3(RGB_A), mean3(RGB_B), 0.35*u, 0.35*v]` and scores Euclidean distance to a 96-prototype greedy k-centre coreset learned from clean `train` examples of `entry.change_type` (normalised by the 99th-percentile clean distance). Valid authorised transitions are suppressed while co-located physical defects (`burn_mark`, `solder_bridge`, `scratch`, or `missing_component` under `component_value_changed`) produce contiguous high-residual blobs (`validation`-selected `inside_defect_threshold = 1.15`).
   - *Forward per-entry compliance head:* extracts a 22-D spatial-strip, core/ring, and `Rev-A` precondition context descriptor (`bbox +/- 6 px`) interacted with `one_hot(change_type)` (`138` dims) and predicts `{"applied", "missing", "partial", "wrong_note"}` via an inverse-frequency-weighted L2-regularised multinomial logistic classifier (`validation`-selected `applied_prob_threshold = 0.65`).
   - *Outside-ECO detector:* runs the `0.12`-threshold reference detector outside `M_eco` to catch `defect_outside_authorised`, `incomplete_note`, and `wrong_location` changes.

---

## 5. Phase B Results (`docs/results/revision-phase-b-benchmark.json`)

### 5.1 Frozen Board-Disjoint Test Split (`40` Samples, `8` Unseen Boards, 95% Bootstrap CIs)

| Metric | 1a. No-Note Reference | 1b. Simple ECO Masking | 1c. Masking + Strict Inside | **2. Method v1 (`ECOConditionedVerifier`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Balanced Accuracy (95% CI)** | 0.456 (0.400–0.500) | 0.750 (0.662–0.838) | 0.750 (0.662–0.838) | **1.000 (1.000–1.000)** |
| **Board `reject` F1 (95% CI)** | 0.873 (0.788–0.947) | 0.667 (0.500–0.800) | 0.667 (0.500–0.800) | **1.000 (1.000–1.000)** |
| **`correct_change` False-Alarm Rate ↓** | 1.000 (1.000–1.000) | **0.000 (0.000–0.000)** | **0.000 (0.000–0.000)** | **0.000 (0.000–0.000)** |
| **`defect_inside_authorised` Localisation Recall** | 1.000 *(unselective)* | 0.500 (0.167–0.833) | 0.500 (0.167–0.833) | **1.000 (1.000–1.000)** |
| **`defect_inside_authorised` Defect Pixel F1** | 0.544 | 0.169 | 0.169 | **0.855** |
| **`defect_outside_authorised` Localisation Recall** | 1.000 (1.000–1.000) | **1.000 (1.000–1.000)** | **1.000 (1.000–1.000)** | **1.000 (1.000–1.000)** |
| **`defect_outside_authorised` Defect Pixel F1** | 0.479 | **0.839** | **0.839** | **0.839** |
| **Missing / Partial Change Detection Rate** | 0.917 *(via other entry)* | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | **1.000 (1.000–1.000)** |
| **`incomplete_note` Detection Rate** | 1.000 (1.000–1.000) | **1.000 (1.000–1.000)** | **1.000 (1.000–1.000)** | **1.000 (1.000–1.000)** |
| **`wrong_note` Detection Rate** | 0.600 (0.200–1.000) | 0.600 (0.200–1.000) | 0.600 (0.200–1.000) | **1.000 (1.000–1.000)** |
| **Mean Latency (ms / pair, CPU)** | 49.6 ms | **26.4 ms** | 32.5 ms | 62.6 ms |

### 5.2 Camera & Lighting Perturbation Stress Test (`+/-6%` Brightness, `0.94` Contrast, `sigma=3.2` Noise, `+/-2 px` Shift, `+/-0.7°` Rotation + Integer Phase Alignment)

| Method | Balanced Accuracy | `correct_change` FAR ↓ | `defect_inside` Localisation Recall | `defect_inside` Pixel F1 | `defect_outside` Localisation Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1a. No-Note Reference | 0.500 | 1.000 | 1.000 *(flags whole board)* | 0.095 | 0.667 |
| 1b. Simple ECO Masking | 0.500 | 1.000 | 0.500 | 0.010 | 0.667 |
| 1c. Masking + Strict Inside | 0.500 | 1.000 | 0.500 | 0.010 | 0.667 |
| **2. Method v1 (`ECOConditionedVerifier`)** | 0.500 | 1.000 | **0.833** | 0.082 | 0.667 |

---

## 6. Honest Failure Analysis, Kill-Criteria Audit & Conference Viability

1. **Why Simple Masking (`1b`) reached `0.500` (not `0.000`) on `defect_inside_authorised`, yet only `0.169` Pixel F1:**  
   Because Phase A ECO bounding boxes tightly enclose the authorised change footprint (e.g., a `24x11` silkscreen plaque or `comp_box`), 3 of the 6 inside-ECO test defects (`burn_mark`, `missing_component` pad tips) spilled a thin outer rim outside `bbox + 2 px`. Simple masking detected that outer spillover (yielding `0.169` defect pixel F1 because the core defect was masked out) and missed all 3 defects (`solder_bridge`, `scratch`) contained wholly inside `bbox`. Method v1 caught `6/6` (`1.000`) and raised inside-defect pixel F1 from **`0.169` to `0.855` (+68.6 pp)**.
2. **Why Strict Inside Thresholding (`1c`) collapsed onto Simple Masking (`1b`):**  
   In the validation sweep, lowering `inside_threshold` to `0.62` recovered `1.000` inside-defect recall, **but dropped validation balanced accuracy to `0.574`** because legitimate `component_added`, `component_removed`, and `silkscreen_changed` edits already create scalar RGB deltas of `0.65–0.76` (larger than a `burn_mark` at `~0.32` or `solder_bridge` at `~0.55`). Validation tuning therefore pushed `inside_threshold` to `0.78` to protect `correct_change` specificity, eliminating any gain over `1b`. Furthermore, no upper difference threshold can detect **absence** of change (`0.000` on `missing_authorised_change`, `partial_change`, and `wrong_note: not_present`).
3. **Where Method v1 Wins — and Where It Loses (Stress-Test Failure Mode):**  
   - **Wins (aligned boards, Kill Criterion 2 PASSED):** Conditioning pixel-transition prototypes and spatial compliance on `change_type` beats simple masking by **`+25.0 pp` balanced accuracy**, **`+33.3 pp` reject F1**, **`+100.0 pp` on missing/partial changes**, **`+50.0 pp` recall (`+68.6 pp` pixel F1) on co-located inside-ECO defects**, and **`+40.0 pp` on `wrong_note`** (catching `not_present` bare-board claims that leave `Rev-A == Rev-B`).
   - **Loses (rotational/photometric jitter, Kill Criterion 1 & 3 warning):** Under just `+/-0.7°` board rotation and `+/-6%` lighting shift, integer translation-only `align_to_reference` leaves `~3.9 px` rotational edge displacement at board corners (`320 * sin(0.7°)`). Those high-contrast component/via edge residuals exceed `outside_threshold = 0.12` on every board, driving **`correct_change` false-alarm rate to `1.000`** for *all* pixel-difference methods (including Method v1, which also fires false inside-ECO defect alarms along unaligned pin edges and is `2.4x` slower than simple masking at `62.6 ms` vs. `26.4 ms`).
4. **Conference-Paper Pilot Viability Verdict:**  
   - **Formulation & hard-case taxonomy: VIABLE.** Paired `(Rev-A, Rev-B, ECO)` bidirectional verification exposes a clear structural failure of both single-image VLM filtering (VELM 2025) and spatial masking (`0.750` balanced accuracy ceiling).
   - **Current pixel-space synthetic implementation alone: NOT YET PUBLISHABLE.** Submitting a clean-2D-only `1.000` result would fail peer review immediately because `+/-0.7°` rotation breaks pixel-level subtraction. To turn this pilot into a credible workshop/conference submission (e.g., CVPRW VAND, IEEE CASE, WACV), Phase C must: (a) replace integer translation with **4-fiducial homography/affine registration**, (b) move conditioning from raw RGB pixels to **shift-tolerant multi-scale patch embeddings** (frozen `DINOv2` or an augmentation-trained Siamese CNN) that keep `correct_change` FAR `< 0.10` on the perturbed stress test, and (c) validate on **30–50 real photographed multi-revision / reworked PCB pairs**.

---

## 7. Reproduction Commands

```bash
# 1. Export the 200-sample board-disjoint Phase A pilot locally (gitignored)
pcb-inspector export-revision-pilot \
  --output data/exported/revision-eco-pilot-v1 \
  --train-samples 120 --validation-samples 40 --test-samples 40 \
  --summary-output docs/results/revision-eco-pilot-v1-summary.json

# 2. Run Phase B validation tuning, frozen test benchmark (1,000-bootstrap CIs) & stress test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pcb-inspector benchmark-revision-pilot \
  --root data/exported/revision-eco-pilot-v1 \
  --output docs/results/revision-phase-b-benchmark.json
```
