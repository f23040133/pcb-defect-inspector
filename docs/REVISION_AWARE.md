# ECO-Conditioned Bidirectional Revision Verification for PCB Inspection

**Status:** Phase A complete (synthetic generator, 200-sample local pilot, unit-tested invariants, no learned model trained yet).  
**Module:** [`src/pcb_defect_inspector/revision.py`](../src/pcb_defect_inspector/revision.py) · **Data Card:** [`docs/REVISION_DATASET_CARD.md`](REVISION_DATASET_CARD.md) · **Pilot Summary:** [`docs/results/revision-eco-pilot-v1-summary.json`](results/revision-eco-pilot-v1-summary.json)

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

## 3. Phase A Taxonomy & Visualisation

<div align="center">
<img src="../assets/revision-pilot-samples.png" alt="7 hard-case categories in the ECO-Conditioned PCB Revision Pilot" width="700">
<br>
<sub><b>Figure 1:</b> Deterministic samples across all 7 hard-case categories (`assets/revision-pilot-samples.png`). Cyan boxes show input ECO bounding boxes; Column 3 overlays `authorised_mask` (emerald), `defect_mask` (crimson), and unmasked pixel differences (amber).</sub>
</div>

### 3.1 Five Authorised ECO Change Types

| `change_type` | `Rev-A` Precondition | Full `Rev-B` Execution | Partial `Rev-B` Failure (`partial_change`) |
| :--- | :--- | :--- | :--- |
| `component_added` | Unpopulated copper SMD pads | Courtyard, label, tinned pins, and package body mounted | Tinned pins and courtyard present; IC package body unmounted |
| `component_removed` | Populated SMD component | Body and pins removed; clean pads marked `DNP` | Body sheared off; residual pins/courtyard left without `DNP` |
| `component_value_changed` | Populated component (`val_a`, `color_a`) | Upgraded package (`color_b`, end-bands) + updated silkscreen `val_b` | Silkscreen updated to `val_b`, but old `color_a` package left mounted |
| `trace_reroute` | Upper copper trace connecting cell pads | Old upper trace etched out + new lower Manhattan channel & via | Old upper trace cut/etched, new lower jumper path omitted (open) |
| `silkscreen_changed` | Revision/net callout `silk_a` + baseline bar | Updated text `silk_b` + filled polarity/revision block | Polarity block updated while old `silk_a` text left unchanged |

### 3.2 Seven Hard-Case Categories & Mask Invariants

To prevent label leakage, input `eco/*.json` files contain **only** `eco_id`, `board_id`, `from_revision`, `to_revision`, `natural_language`, and `entries` (`entry_id`, `change_type`, `designator`, `bbox`, `description`). Ground-truth audit verdicts live exclusively in `labels/*.json`.

| `hard_case` | Board Verdict | `eco_compliant` | `has_unauthorised_defect` | Pixel & Mask Invariant | Pilot Count (`200` total) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `correct_change` | `accept` | `True` | `False` | `(Rev-B != Rev-A)` equals `authorised_mask > 0`; `defect_mask == 0` | 30 (`18 / 6 / 6`) |
| `missing_authorised_change` | `reject` | `False` | `False` | Omitted ECO entry has `Rev-B == Rev-A` inside its `bbox` while `authorised_mask > 0` | 29 (`17 / 6 / 6`) |
| `partial_change` | `reject` | `False` | `False` | `(Rev-B != Rev-A)` is a strict subset (`8%–90%`) of `authorised_mask > 0` | 29 (`17 / 6 / 6`) |
| `defect_inside_authorised` | `reject` | `True` | `True` | ECO change applied + physical defect overlapping `authorised_mask` (`> 0` px) | 29 (`17 / 6 / 6`) |
| `defect_outside_authorised` | `reject` | `True` | `True` | ECO change applied + physical defect strictly disjoint from `authorised_mask` (`0` px) | 29 (`17 / 6 / 6`) |
| `incomplete_note` | `reject` | `False` | `False` | Two board changes applied, one omitted from ECO (`(Rev-B != Rev-A)` outside `authorised_mask`) | 27 (`17 / 5 / 5`) |
| `wrong_note` | `reject` | `False` | `False` | ECO lists `wrong_location` (`IoU = 0` with true change) or `not_present` (bare-board target) | 27 (`17 / 5 / 5`) |

---

## 4. Phase B Experimental Protocol (Planned — Not Yet Run)

1. **Board-Disjoint Splits:** `train` (`120` samples across `24` unique base boards, seeds `500000–500023`), `validation` (`40` samples across `8` unique base boards, seeds `600000–600007`), and `test` (`40` samples across `8` unique base boards, seeds `700000–700007`). Hyperparameters and thresholds must be selected strictly on `validation`.
2. **Baseline Ladder Required in Phase B:**
   - **B0 — Unconditioned Template Difference:** flags any `(Rev-B != Rev-A)` change (expected `0%` specificity on `correct_change`).
   - **B1 — Naive Spatial ECO-Box Masking:** suppresses all pixel differences inside `eco.entries[*].bbox` and flags differences outside (expected to fail completely on `missing_authorised_change`, `partial_change`, `defect_inside_authorised`, and `wrong_note: not_present`).
   - **B2 — Bidirectional Rule/Feature Baseline:** checks both non-zero change energy inside each ECO box and zero change energy outside ECO boxes (expected to catch `missing_authorised_change` and `incomplete_note`, but still fail on `partial_change`, `defect_inside_authorised`, and `wrong_note: not_present` vs `missing`).
   - **B3 — Learned ECO-Conditioned Siamese Verifier:** crop- and board-level encoder conditioned on `(Rev-A, Rev-B, change_type_embedding, spatial_eco_mask)`.
3. **Evaluation Metrics:**
   - Board-level `accept` / `reject` balanced accuracy, precision, recall, and F1 (with 1,000-resample 95% bootstrap CIs).
   - 7-class hard-case macro-F1 and per-category recall (specifically tracking **`defect_inside_authorised` recall** and **`partial_change` recall**).
   - Pixel-level AUROC and F1 on `defect_mask` and `authorised_mask`.

---

## 5. Pre-Registered Kill Criteria for the Pilot

To maintain research discipline and avoid sunk-cost modelling on an uninformative synthetic task, this pilot enforces three explicit kill/pivot criteria:

1. **Benchmark Triviality Kill Criterion (Gate before scaling deep models):**  
   If simple non-learned heuristics (**B2**: thresholding `|Rev-B - Rev-A|` pixel ratios inside and outside ECO boxes without learned visual representations) already achieve **`>= 0.90` 7-class macro-F1** on `validation`, the 2D synthetic rendering is too simplistic. **Action:** freeze model work and inject sub-pixel alignment jitter, photometric/exposure shifts, and complex multi-component CAD crops before claiming learned-model value.
2. **Conditioning Value Kill Criterion (Phase B model gate):**  
   If the learned ECO-conditioned verifier (**B3**) does not outperform naive ECO-box suppression (**B1**) and simple bidirectional pixel-ratio rules (**B2**) by at least **`+15` percentage points macro-F1** (and achieve **`>= 0.80` recall on `defect_inside_authorised` and `partial_change`** while keeping **`correct_change` acceptance `>= 0.85`**) on the frozen `test` split, the conditioning mechanism is insufficient. **Action:** terminate or redesign the conditioning head rather than publishing weak gains.
3. **Real-Board Transfer Kill Criterion (Phase C physical gate):**  
   Synthetic results alone cannot support factory or publication claims. When evaluated on a small physical pilot of photographed reworked/multi-revision PCBs (even 20–30 real pairs), if `accept`/`reject` balanced accuracy drops below **`0.65`** due to 3D component parallax and solder specular highlights, synthetic-only training must be abandoned in favour of frozen foundation-feature (`DINOv2` / `INP-Former`) adaptation.

---

## 6. Reproduction Commands

```bash
# Export the 200-sample board-disjoint pilot locally (gitignored under data/exported/)
pcb-inspector export-revision-pilot \
  --output data/exported/revision-eco-pilot-v1 \
  --train-samples 120 --validation-samples 40 --test-samples 40 \
  --summary-output docs/results/revision-eco-pilot-v1-summary.json

# Regenerate the 7-category contact sheet figure
pcb-inspector revision-figure --output assets/revision-pilot-samples.png
```
