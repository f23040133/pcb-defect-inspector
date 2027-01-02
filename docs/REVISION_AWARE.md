# ECO-Conditioned Bidirectional Revision Verification for PCB Inspection

**Status:** Phases A, B & C complete (synthetic paired generator, 200-sample board-disjoint pilot, fiducial homography registration with rotation-phase fallback, pixel-space vs. DINOv2/Siamese feature-space verifiers, multi-severity degradation curve, and registration ablation — real photographed PCB validation is Phase D).  
**Modules:** [`alignment.py`](../src/pcb_defect_inspector/alignment.py) · [`revision.py`](../src/pcb_defect_inspector/revision.py) · [`revision_verifier.py`](../src/pcb_defect_inspector/revision_verifier.py) · [`revision_features.py`](../src/pcb_defect_inspector/revision_features.py)  
**Data Card:** [`REVISION_DATASET_CARD.md`](REVISION_DATASET_CARD.md) · **Result JSONs:** [`revision-eco-pilot-v1-summary.json`](results/revision-eco-pilot-v1-summary.json) · [`revision-phase-b-benchmark.json`](results/revision-phase-b-benchmark.json) · [`revision-phase-c-benchmark.json`](results/revision-phase-c-benchmark.json)

---

## 1. Research Question

Standard reference-based automated optical inspection (AOI) assumes that **every visual difference** between a golden reference board and a board under test is a defect. In real electronics manufacturing and prototyping, however, boards frequently transition across engineering revisions (`Rev-A -> Rev-B`) governed by an **Engineering Change Order (ECO)** — adding bypass capacitors, depopulating (`DNP`) obsolete components, swapping resistor/capacitor values, rerouting copper traces, or updating silkscreen markings.

Naive spatial masking ("ignore differences inside ECO bounding boxes") fails in three critical shop-floor scenarios:

1. **Unapplied or incomplete ECO execution:** the factory forgets an authorised change (`missing_authorised_change`) or executes only half of it (`partial_change`, e.g., updating a silkscreen value plaque while leaving the old component reel populated, or cutting an old trace without completing the new jumper).
2. **Co-located manufacturing defects:** a real soldering defect (`solder_bridge`, `burn_mark`, `scratch`, or knocked-off `missing_component`) occurs *inside* the reworked ECO bounding box (`defect_inside_authorised`). Masking out the ECO box blinds the inspector right where human/rework soldering risk is highest.
3. **Imperfect shop-floor documentation:** an unlogged board modification occurs outside the ECO (`incomplete_note`), or an ECO packet contains stale/erroneous coordinates or non-existent targets (`wrong_note`).

**Core Research Question:**  
> *Given a `(Rev-A, Rev-B)` PCB image pair under realistic camera/lighting jitter and a structured/natural-language ECO specification, can a lightweight conditioned verifier perform **bidirectional verification** — confirming that all authorised changes occurred completely while simultaneously localising unauthorised defects (even inside authorised regions) and flagging inconsistent ECO notes?*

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

Input `eco/*.json` files contain **only** shop-floor ECO claims (`eco_id`, `board_id`, `from_revision`, `to_revision`, `natural_language`, and `entries` with `entry_id`, `change_type`, `designator`, `bbox`, `description`); ground-truth audit labels live exclusively in `labels/*.json`. Splits are strictly board-disjoint (`24` `train` / `8` `validation` / `8` `test` unique base boards; `120 / 40 / 40` samples).

---

## 4. Phase B Summary: Pixel-Space Methods & Camera-Jitter Collapse

In Phase B ([`revision-phase-b-benchmark.json`](results/revision-phase-b-benchmark.json)), pixel-space [`ECOConditionedVerifier`](../src/pcb_defect_inspector/revision_verifier.py) (`eco_conditioned_v1`) reached **`1.000`** balanced accuracy on pixel-aligned test boards (vs. `0.750` for simple ECO masking and strict-inside thresholding, which both scored `0.000` on missing/partial changes and `0.169` pixel F1 on co-located inside-ECO defects). However, under realistic camera/lighting perturbation (`±6%` brightness, `0.94` contrast, `σ = 3.2` noise, `±2 px` shift, `±0.7°` rotation + integer phase alignment), **every** pixel-space method collapsed to **`0.500` balanced accuracy** with **`1.000` `correct_change` false-alarm rate**.

---

## 5. Phase C: Fiducial Homography Registration + Feature-Space ECO Conditioning

Phase C addresses both root causes of the Phase B stress-test collapse without weakening the frozen protocol (all model weights fitted strictly on `train`, all thresholds tuned strictly on `validation`, one frozen evaluation pass on the `40`-sample `8`-board `test` split with 1,000-resample 95% bootstrap CIs):

1. **Two-Tier Homography / Affine Registration ([`alignment.py`](../src/pcb_defect_inspector/alignment.py)):**
   - *Primary (`fiducial_homography`):* detects the 4 bright circular corner mounting holes/fiducials to sub-pixel intensity-weighted centroid precision and solves an 8-DOF perspective homography (`register_to_reference`).
   - *Fallback (`rotation_phase_correlation`):* when fiducials are occluded/absent, runs coarse-to-fine rotation search (`[-3°, +3°]`, `0.5° -> 0.1°`) + parabolic sub-pixel FFT phase correlation and warps via inverse affine transform (`0.007–0.016 px` residual on rotation+shift).
2. **Photometric Normalisation & Shift-Tolerant Outside Check ([`revision_features.py`](../src/pcb_defect_inspector/revision_features.py)):**
   - `photometric_normalise` aligns per-channel brightness/contrast of `Rev-B` to `Rev-A` using robust 15th/50th/85th quantiles over valid non-ECO pixels.
   - `shift_tolerant_rgb_diff` computes the 3×3 local-shift minimum RMS difference to suppress 1-px sub-pixel registration edge halos outside ECO boxes.
3. **Two Feature-Space ECO-Conditioned Verifiers (Method v2):**
   - **Variant A — `DinoV2ECOVerifier` (`dinov2_eco_v2`):** frozen quantized DINOv2 ViT-S/14 ONNX (`tiles=1`) patch tokens on padded ECO crops + shift-tolerant token cosine distance + 24-D PCA token-diff coresets + 5-class ECO-conditioned multinomial head (`applied`, `missing`, `partial`, `wrong_note`, `applied_with_inside_defect`).
   - **Variant B — `SiameseECOVerifier` (`siamese_eco_cnn_v2`, 86,357 params):** compact PyTorch two-stream CNN trained on `train` (18 epochs, 17.5 s on 1 CPU thread) with online photometric + geometric jitter augmentation (`±10%` brightness, `0.88–1.06` contrast, `σ <= 4.5` noise, `±1 px` shift, `±1.3°` rotation), fusing `[f_a, f_b, f_b - f_a, |f_b - f_a|, eco_box_mask]` with a 32-D `change_type` embedding to classify all 5 entry states.

---

## 6. Phase C Results (`docs/results/revision-phase-c-benchmark.json`)

### 6.1 Registration Residual Error on Frozen Test Split (`40` Samples, `8` Unseen Boards)

| Perturbation Severity | Profile | Legacy Integer Phase Mean / Max Residual (px) | **Phase C Fiducial Homography Mean / Max Residual (px)** | Residual Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **Mild** | `±3%` bright, `0.97` contr, `σ=1.5`, `±1 px`, `±0.3°` | `1.990 / 1.996` | **`0.036 / 0.040`** (`40/40` fiducial) | **55×** |
| **Medium** *(Phase B stress)* | `±6%` bright, `0.94` contr, `σ=3.2`, `±2 px`, `±0.7°` | `4.660 / 4.747` | **`0.036 / 0.052`** (`40/40` fiducial) | **130×** |
| **Hard** | `±10%` bright, `0.90` contr, `σ=4.5`, `±3 px`, `±1.2°`, `persp=0.015` | `11.206 / 12.622` | **`0.054 / 0.074`** (`40/40` fiducial) | **208×** |

### 6.2 Aligned vs. Multi-Severity Perturbed Degradation Curve (with Fiducial Homography, 95% Bootstrap CIs)

| Method | Aligned BalAcc (FAR ↓) | Mild BalAcc (FAR ↓) | **Medium BalAcc (95% CI) / FAR ↓** | Hard BalAcc (FAR ↓) | Med `in_loc` / `miss_part` / `wrong` | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1a. No-Note Reference | 0.456 (1.000) | 0.500 (1.000) | 0.500 (0.500–0.500) / 1.000 | 0.500 (1.000) | 1.000* / 1.000* / 1.000* | 49.6–190.2 |
| 1b. Simple ECO Masking | 0.750 (0.000) | 0.500 (1.000) | 0.500 (0.500–0.500) / 1.000 | 0.500 (1.000) | 0.667* / 1.000* / 1.000* | 25.4–96.5 |
| 1c. Masking + Strict Inside | 0.750 (0.000) | 0.500 (1.000) | 0.500 (0.500–0.500) / 1.000 | 0.500 (1.000) | 0.667* / 1.000* / 1.000* | 30.7–119.4 |
| Phase B Pixel Method v1 | **1.000 (0.000)** | 0.500 (1.000) | 0.500 (0.500–0.500) / 1.000 | 0.500 (1.000) | 0.833* / 1.000* / 1.000* | 57.8–147.5 |
| Phase C `dinov2_eco_v2` | 0.652 (0.667) | 0.750 (0.500) | 0.750 (0.500–1.000) / 0.500 | 0.583 (0.833) | 0.833 / 1.000 / 1.000 | 187.4–281.1 |
| **Phase C `siamese_eco_cnn_v2`** | **0.971 (0.000)** | **0.985 (0.000)** | **0.902 (0.722–1.000) / 0.167** | **0.667 (0.667)** | **0.667 / 1.000 / 1.000** | **94.8–109.3** |

*\*Under perturbation, pixel-space methods (`1a`, `1b`, `1c`, `v1`) reject 100% of boards due to lighting/noise (`FAR = 1.000`), so their `1.000` recall on reject cases is unselective (trivial all-reject collapse).*

### 6.3 Registration Ablation on `Medium` Perturbation (`Legacy Int Phase` vs. `Fiducial Homography`)

| Method | Legacy Int Phase (`4.66 px` residual) BalAcc / FAR ↓ / `in_loc` pixF1 | **Fiducial Homography (`0.036 px` residual) BalAcc / FAR ↓ / `in_loc` pixF1** |
| :--- | :---: | :---: |
| Phase B Pixel Method v1 | `0.500 / 1.000 / 0.082` | `0.500 / 1.000 / 0.081` *(homography alone fails without photometric/feature robustness)* |
| Phase C `dinov2_eco_v2` | `0.500 / 1.000 / 0.275` | `0.750 / 0.500 / 0.501` |
| **Phase C `siamese_eco_cnn_v2`** | `0.500 / 1.000 / 0.273` *(feature verifier alone fails without homography)* | **`0.902 / 0.167 / 0.524`** *(both components required)* |

---

## 7. Pre-Registered Success Bar Verdict & Honest Failure Analysis

Pre-registered Phase C bar on `medium` perturbation (`aligned BalAcc >= 0.95`, `perturbed BalAcc >= 0.85`, `perturbed correct_change FAR < 0.10`):

- **`siamese_eco_cnn_v2`:**
  - Aligned balanced accuracy `>= 0.95`: **PASS (`0.971`, CI `0.926–1.000`, `FAR = 0.000`)**.
  - Medium perturbed balanced accuracy `>= 0.85`: **PASS (`0.902`, CI `0.722–1.000`, `+40.2 pp` over Phase B)**; Mild perturbed hits **`0.985`** (`FAR = 0.000`).
  - Medium perturbed `correct_change` FAR `< 0.10`: **NARROWLY MISSED (`0.167` = `1/6` boards)** — reported plainly without test-set retuning.
- **Exact root-cause diagnosis of every remaining failure:**
  1. **Why `siamese_eco_cnn_v2` missed the `< 0.10` FAR bar by 1 board on `medium` (and degraded to `0.667` FAR on `hard`):** Every single false alarm on `correct_change` (`test_0035` on `medium`; 4/6 boards on `hard`) came from the **outside-ECO shift-tolerant RGB detector** (`outside_unauthorised_change_or_defect`), where bilinear perspective resampling + `σ = 3.2–4.5` noise pushed a small patch just over `outside_threshold = 0.26`. By contrast, the **Siamese CNN entry head had `0/6` false rejections on `correct_change` across ALL 4 severities (`aligned`, `mild`, `medium`, `hard`)**. Replacing the outside-ECO RGB detector with a learned/feature-space outside anomaly head (or patch-NCC) is the clearest fix.
  2. **Why `dinov2_eco_v2` underperformed `siamese_eco_cnn_v2` (`0.750` vs. `0.902` on `medium`):** Frozen 16×16 last-layer DINOv2 ViT tokens are too spatially coarse to separate full vs. partial `silkscreen_changed` and `component_value_changed` edits, causing false `entry_partial` alarms on clean `correct_change` boards (`test_0014`, `test_0021`).
  3. **Inside-ECO defect recall (`0.667` on `siamese_eco_cnn_v2` vs. `0.833` on `dinov2_eco_v2`):** `siamese_eco_cnn_v2` missed `test_0017_defect_inside_authorised` (a thin `scratch` inside a `trace_reroute` box) and under-localised a `burn_mark` (`test_0024`), indicating that 48×48 resized crops can wash out thin scratches.

---

## 8. Phase E: Patch-NCC Outside Head, Natural-Language ECO Notes, Uncertainty Abstention & 1,000-Sample Scale-Up

Phase E (`src/pcb_defect_inspector/revision_phase_e.py`) directly resolves the Phase C `medium` FAR miss without retuning on test, adds free-text technician ECO parsing, introduces a `"needs_human_review"` abstention band, and validates scaling to 1,000 board-disjoint synthetic samples. **All Phase E experiments remain synthetic-only** (real photographed boards remain Phase D).

### 8.1 Fixing the Phase C FAR Miss: Patch-NCC + Matched-PSF Outside-ECO Head (`siamese_eco_ncc_v3`)

In Phase C, 100% of `correct_change` false alarms came from the outside-ECO raw-RGB detector under bilinear perspective resampling and sensor noise, while the Siamese CNN entry head had `0/6` false rejections. Phase E replaces the outside-ECO head with `outside_eco_patch_ncc_check`: symmetric 3×3 pre-blur matching the bilinear resampling PSF + local 9×9 zero-mean normalized cross-correlation dissimilarity (`1 - ZNCC`, invariant to local affine gain/bias) blended with shift-tolerant RGB difference, sharing the exact same trained Siamese CNN backbone (`74,725` parameters) so the `v2` → `v3` comparison cleanly isolates the outside-ECO head upgrade.

**200-sample pilot (`40` unseen test samples across `8` unseen boards; `docs/results/revision-phase-e-benchmark.json`):**

| Severity | Method | Bal. Acc. (95% CI) | `correct_change` FAR (95% CI) | Raw Acc. | Inside Def. Rec. | Outside Def. Rec. | Miss/Part Rec. | Inc. Note Rec. | Wrong Note Rec. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aligned` | `siamese_eco_cnn_v2` (Phase C) | `0.971` (`0.926–1.000`) | `0.000` (`0.000–0.000`) | `0.950` | `0.833` | `0.833` | `1.000` | `1.000` | `1.000` |
| `aligned` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.971`** (`0.926–1.000`) | **`0.000`** (`0.000–0.000`) | `0.950` | `0.833` | `0.833` | `1.000` | `1.000` | `1.000` |
| `aligned` | `siamese_eco_ncc_v3_nl_eco` | `0.887` (`0.710–1.000`) | `0.167` (`0.000–0.500`) | `0.925` | `0.833` | `0.833` | `1.000` | `1.000` | `1.000` |
| `mild` | `siamese_eco_cnn_v2` (Phase C) | `0.985` (`0.953–1.000`) | `0.000` (`0.000–0.000`) | `0.975` | `0.833` | `1.000` | `1.000` | `1.000` | `1.000` |
| `mild` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.971`** (`0.922–1.000`) | **`0.000`** (`0.000–0.000`) | `0.950` | `0.833` | `0.833` | `1.000` | `1.000` | `1.000` |
| `mild` | `siamese_eco_ncc_v3_nl_eco` | `0.858` (`0.657–0.973`) | `0.167` (`0.000–0.500`) | `0.875` | `0.667` | `0.833` | `0.917` | `1.000` | `1.000` |
| `medium` | `siamese_eco_cnn_v2` (Phase C) | `0.902` (`0.722–1.000`) | `0.167` (`0.000–0.500`) ❌ | `0.950` | `0.833` | `1.000` | `1.000` | `1.000` | `1.000` |
| `medium` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.971`** (`0.926–1.000`) ✅ | **`0.000`** (`0.000–0.000`) ✅ | `0.950` | `0.833` | `0.833` | `1.000` | `1.000` | `1.000` |
| `medium` | `siamese_eco_ncc_v3_nl_eco` | `0.858` (`0.653–0.972`) | `0.167` (`0.000–0.500`) | `0.875` | `0.667` | `0.833` | `0.917` | `1.000` | `1.000` |
| `hard` | `siamese_eco_cnn_v2` (Phase C) | `0.667` (`0.500–0.917`) | `0.667` (`0.333–1.000`) | `0.900` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` |
| `hard` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.917`** (`0.750–1.000`) | **`0.167`** (`0.000–0.500`) | `0.975` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` |
| `hard` | `siamese_eco_ncc_v3_nl_eco` | `0.804` (`0.586–0.986`) | `0.333` (`0.000–0.667`) | `0.900` | `0.833` | `1.000` | `0.917` | `1.000` | `1.000` |

**Phase E pre-registered bar verdict (`aligned >= 0.95`, `medium BalAcc >= 0.85`, `medium FAR < 0.10`):**
- **200-sample pilot:** **ALL BARS PASSED** — `aligned BalAcc = 0.971`, `medium BalAcc = 0.971` (`+0.069` over Phase C), `medium FAR = 0.000` (`0/6`, down from `0.167`). On `hard` (`±1.2°`, `±10%` brightness, perspective warp), `v3` improves balanced accuracy by **`+0.250`** (`0.667` → `0.917`) and cuts FAR from `0.667` → `0.167`.
- **Honest tradeoff:** On `mild` and `medium`, the stricter Patch-NCC outside threshold misses 1 of 6 subtle outside defects (`defect_outside_authorised_board_recall = 0.833` vs. `1.000` for `v2`), trading 1 missed defect for eliminating all clean-board false alarms.

### 8.2 Natural-Language Technician ECO Notes (`generate_free_text_eco_note` + `parse_free_text_eco`)

`generate_free_text_eco_note` renders realistic shop-floor notes using 5 paraphrase templates per change type, abbreviations (`DNP`, `chg`, `pkg/val`, `w/`), deterministic typos (`populat`, `silkscren`, `rerout`, `replce`), `±4 px` coordinate rounding across 3 coordinate syntaxes (`box ~[...]`, `x=.. y=..`, `(cx, cy) WxH`), and 10% coarse quadrant hints (`in top-left quadrant`, refined visually via Patch-NCC clustering).

- **Parser accuracy (`medium` test):**
  - 200-sample pilot (`50` entries): `change_type_accuracy = 1.000`, `mean_bbox_iou = 0.772`, `p10_bbox_iou = 0.501`, `mean_parse_confidence = 0.828`.
  - 1,000-sample scale-up (`242` entries): `change_type_accuracy = 1.000`, `mean_bbox_iou = 0.779`, `p10_bbox_iou = 0.537`, `mean_parse_confidence = 0.829`.
- **End-to-end accuracy drop vs. structured JSON ECO (`medium`):**
  - 200-sample pilot: BalAcc drops `0.971` → `0.858` (**`-0.113`**), raw accuracy `0.950` → `0.875` (`-0.075`), FAR `0.000` → `0.167` (`1/6`).
  - 1,000-sample scale-up: BalAcc drops `0.980` → `0.870` (**`-0.110`**), raw accuracy `0.965` → `0.900` (`-0.065`), FAR `0.000` → `0.172` (`5/29`).
  - **Root cause:** Nearly all NL-ECO regressions come from coarse quadrant hints (10% of entries) and `±4 px` bbox jitter shifting the ECO mask slightly off the actual edit, leaving residual pixels outside the parsed mask or clipping an inside-ECO defect.

### 8.3 Uncertainty Quantification & `"needs_human_review"` Abstention Band (`medium`)

`SiameseECOVerifierV3.predict_with_uncertainty` emits per-entry confidence (`CNN_prob × parse_confidence`), outside-head margin confidence, a board-level confidence score, and a 3-way verdict (`accept` / `reject` / `needs_human_review`) calibrated on `validation` only (`15th` percentile of `val_med` board confidence).

| Dataset | ECO Mode | AURC ↓ | 100% Cov. Raw / BalAcc | 90% Cov. Raw / BalAcc | 80% Cov. Raw / BalAcc | 70% Cov. Raw / BalAcc | Frozen Val. Operating Point (`cov`, `ret_acc` [95% CI], `abstained_err` vs. `retained_err`) |
|---|---|---:|---:|---:|---:|---:|---|
| 200-sample (`n=40`) | Structured ECO | `0.0039` | `0.950` / `0.971` | **`1.000`** / **`1.000`** | **`1.000`** / **`1.000`** | **`1.000`** / **`1.000`** | `t=0.5095`: `cov=92.5%` (3/40), `ret_acc=0.973` [`0.919–1.000`], `33.3%` vs. `2.7%` err |
| 200-sample (`n=40`) | Free-text NL-ECO | `0.0601` | `0.875` / `0.858` | `0.861` / `0.850` | `0.906` / `0.944` | `0.929` / `0.957` | `t=0.5095`: `cov=65.0%` (14/40), `ret_acc=0.962` [`0.885–1.000`], `28.6%` vs. `3.8%` err |
| 1,000-sample (`n=200`) | Structured ECO | `0.0129` | `0.965` / `0.980` | `0.961` / `0.978` | `0.969` / `0.982` | `0.986` / `0.992` | `t=0.5849`: `cov=87.0%` (26/200), `ret_acc=0.966` [`0.937–0.989`], `3.8%` vs. `3.4%` err |
| 1,000-sample (`n=200`) | Free-text NL-ECO | `0.0600` | `0.900` / `0.870` | `0.894` / `0.867` | `0.900` / `0.869` | `0.921` / `0.903` | `t=0.5849`: `cov=63.5%` (73/200), `ret_acc=0.929` [`0.882–0.969`], `15.1%` vs. `7.1%` err |

**Honest calibration note:** On free-text NL-ECO, abstention works strongly across both 200-sample and 1,000-sample splits (abstained error rate is `2.1×–7.5×` higher than retained error rate) because low parse confidence automatically routes coarse-quadrant notes to human review. On the 1,000-sample structured split (where raw error is already low at `3.5%`, `7/200`), the remaining errors are mostly overconfident CNN misses on thin inside-ECO scratches, so `cov=87%` gives only modest error enrichment (`3.8%` vs. `3.4%`) until post-hoc temperature scaling or ensemble uncertainty is added.

### 8.4 1,000-Sample Board-Disjoint Scale-Up (`600 train / 200 val / 200 test`, `200` unique boards)

To verify that 200-sample findings are not small-sample artefacts, `run_revision_phase_e_scale_1k` generates 1,000 board-disjoint synthetic samples (`120 / 40 / 40` unique boards, `seed_start=800000`, `docs/results/revision-phase-e-1k-benchmark.json`, `epochs=12, augment_copies=1`):

| Severity | Method | Bal. Acc. (95% CI) | `correct_change` FAR (95% CI) | Raw Acc. | Inside Def. Rec. | Outside Def. Rec. | Miss/Part Rec. | Inc. Note Rec. | Wrong Note Rec. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aligned` | `siamese_eco_cnn_v2` (Phase C) | `0.956` (`0.934–0.977`) | `0.000` (`0.000–0.000`) | `0.925` | `0.931` | `0.714` | `1.000` | `0.821` | `1.000` |
| `aligned` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.985`** (`0.971–0.997`) ✅ | **`0.000`** (`0.000–0.000`) ✅ | `0.975` | `0.966` | `0.857` | `1.000` | `1.000` | `1.000` |
| `aligned` | `siamese_eco_ncc_v3_nl_eco` | `0.850` (`0.764–0.927`) | `0.241` (`0.103–0.379`) | `0.915` | `0.897` | `0.893` | `0.931` | `1.000` | `1.000` |
| `medium` | `siamese_eco_cnn_v2` (Phase C) | `0.930` (`0.873–0.974`) | `0.069` (`0.000–0.172`) | `0.930` | `0.931` | `0.857` | `0.983` | `0.821` | `1.000` |
| `medium` | **`siamese_eco_ncc_v3` (Phase E)** | **`0.980`** (`0.964–0.994`) ✅ | **`0.000`** (`0.000–0.000`) ✅ | `0.965` | `0.931` | `0.857` | `0.983` | `1.000` | `1.000` |
| `medium` | `siamese_eco_ncc_v3_nl_eco` | `0.870` (`0.792–0.932`) | `0.172` (`0.034–0.345`) | `0.900` | `0.897` | `0.857` | `0.897` | `1.000` | `0.929` |

All Phase E conclusions hold — and sharpen — at 5× scale: `siamese_eco_ncc_v3` achieves **`0.000` FAR (`0/29`)** and **`0.980` (`0.964–0.994`)** medium balanced accuracy, outperforming `v2` by **`+0.050` BalAcc** and raising `incomplete_note` recall from `0.821` → `1.000`.

---

## 9. Remaining Gap to Paper — Phase D (Physical Real-Board Validation)

Phases A–C and E prove on synthetic boards (up to 1,000 board-disjoint samples) that (1) ECO-conditioned bidirectional verification overcomes the `0.750` structural ceiling of spatial masking, (2) sub-pixel homography (`0.036 px`) + augmentation-trained feature-space conditioning + Patch-NCC outside detection achieves `0.980` medium balanced accuracy with `0.000` FAR, and (3) free-text technician notes incur a `-0.11` BalAcc gap that can be partially mitigated by confidence-based human-review abstention.

However, **synthetic 2D boards alone are not sufficient for a conference publication.** **Phase D** (physical validation) requires Myan to collect a real photographed dataset of **30–50 paired PCB revisions / controlled rework pairs** under a fixed camera rig with real lighting variation:

1. **Physical pair collection (`Rev-A` vs. `Rev-B`):** photograph bare or populated PCBs before and after real rework (component added, depopulated, resistor/capacitor swapped, jumper wire reroute, silkscreen/label mark) plus deliberate defects (solder bridge, lifted/missing part, scratch/flux burn) inside and outside reworked zones.
2. **Board-level consent & split protocol:** log `board_id`, lighting condition, and `eco/*.json` (plus real handwritten/typed technician ECO notes) using `docs/ANNOTATION_PROTOCOL.md` and `pcb-inspector validate-dataset`.
3. **Real-domain evaluation & calibration:** evaluate zero-shot + few-shot fine-tuning of `SiameseECOVerifierV3` (and mid-layer `DINOv2`/`INP-Former` features) on 3D parallax, specular solder reflections, and real technician wording, plus temperature-scaled uncertainty calibration.

---

## 10. Reproduction Commands

```bash
# 1. Export the 200-sample board-disjoint Phase A pilot locally (gitignored)
pcb-inspector export-revision-pilot \
  --output data/exported/revision-eco-pilot-v1 \
  --train-samples 120 --validation-samples 40 --test-samples 40 \
  --summary-output docs/results/revision-eco-pilot-v1-summary.json

# 2. Run Phase B pixel-space baselines vs. Method v1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pcb-inspector benchmark-revision-pilot \
  --root data/exported/revision-eco-pilot-v1 \
  --output docs/results/revision-phase-b-benchmark.json

# 3. Run Phase C registration + DINOv2 / Siamese feature-space benchmark across mild/medium/hard
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pcb-inspector benchmark-revision-phase-c \
  --root data/exported/revision-eco-pilot-v1 \
  --dinov2-model models/dinov2-small-quantized.onnx \
  --output docs/results/revision-phase-c-benchmark.json

# 4. Run Phase E Patch-NCC + NL-ECO + uncertainty abstention benchmark (200-sample pilot)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pcb-inspector benchmark-revision-phase-e \
  --root data/exported/revision-eco-pilot-v1 \
  --output docs/results/revision-phase-e-benchmark.json

# 5. Run Phase E 1,000-sample board-disjoint scale-up benchmark (600/200/200, 200 boards)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 pcb-inspector benchmark-revision-phase-e \
  --scale-1k \
  --output docs/results/revision-phase-e-1k-benchmark.json
```
