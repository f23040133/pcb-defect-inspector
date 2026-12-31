# Dataset Card — ECO-Conditioned PCB Revision Pilot (`revision-eco-pilot-v1`)

## 1. Overview

- **Dataset identifier:** `revision-eco-pilot-v1`
- **Generator module:** [`src/pcb_defect_inspector/revision.py`](../src/pcb_defect_inspector/revision.py)
- **Research protocol:** [`docs/REVISION_AWARE.md`](REVISION_AWARE.md)
- **Pilot summary JSON:** [`docs/results/revision-eco-pilot-v1-summary.json`](results/revision-eco-pilot-v1-summary.json)
- **Default pilot size:** `200` paired samples (`120` `train`, `40` `validation`, `40` `test`) across `40` unique base board designs (`24` `train`, `8` `validation`, `8` `test`), resolution `640x480` RGB.
- **Redistribution policy:** generated deterministically on demand into gitignored `data/exported/revision-eco-pilot-v1/` (binary dataset archive is never committed to git).

---

## 2. Generation Process & Anti-Leakage Guarantees

1. **Cell-Isolated Deterministic Board Layout (`_plan_board`):**  
   Each `board_seed` deterministically plans a green solder-mask PCB with mounting holes, inter-cell bus traces/vias, and an isolated interior cell grid (`4x3 = 12` cells at `640x480`; `3x2 = 6` cells at `320x240`), reserving `1` bare solder-mask cell, `2` unpopulated SMD-pad cells, and `9` (or `3`) populated component cells with local copper trace channels and silkscreen callouts.
2. **Board-Disjoint Splits (`plan_revision_dataset_samples`):**  
   Splits draw from strictly disjoint `board_id` and `board_seed` pools (`train`: `500000+`, `validation`: `600000+`, `test`: `700000+`). Zero base board layouts cross split boundaries (`board_disjoint_across_splits = true`).
3. **Strict Separation of Input ECO Notes and Ground-Truth Audit Labels:**  
   - `<split>/eco/<sample_id>.json` contains **only** the shop-floor engineering change specification (`eco_id`, `board_id`, `from_revision`, `to_revision`, `natural_language`, and `entries` with `entry_id`, `change_type`, `designator`, `bbox`, `description`).
   - `<split>/labels/<sample_id>.json` stores ground-truth audit fields (`hard_case`, `verdict`, `eco_compliant`, `has_unauthorised_defect`, `defect_type`, `defect_bbox`, `defect_inside_authorised`, `wrong_note_subtype`, `applied_changes`, and `eco_entry_audit`).
4. **Universal Pixel-Mask Definitions:**
   - `authorised_masks/<sample_id>.png` (`uint8` in `{0, 255}`): union of expected full pixel footprints of legitimate, precondition-valid ECO entries at their specified locations.
   - `defect_masks/<sample_id>.png` (`uint8` in `{0, 255}`): exact pixel footprint of unauthorised manufacturing defects (`missing_component`, `solder_bridge`, `scratch`, `burn_mark`).

---

## 3. Exported Directory Schema

```text
data/exported/revision-eco-pilot-v1/
├── manifest.csv                 # Per-sample metadata + 6 SHA-256 file checksums per row
├── dataset_summary.json         # Split, board, hard-case, change-type, defect counts + provenance
├── DATASET_CARD.md              # Self-contained card written alongside exported data
└── <train|validation|test>/
    ├── rev_a/<sample_id>.png
    ├── rev_b/<sample_id>.png
    ├── authorised_masks/<sample_id>.png
    ├── defect_masks/<sample_id>.png
    ├── eco/<sample_id>.json
    └── labels/<sample_id>.json
```

---

## 4. Verified 200-Sample Pilot Distribution

| Category / Dimension | Total (`200`) | `train` (`120`) | `validation` (`40`) | `test` (`40`) |
| :--- | :---: | :---: | :---: | :---: |
| Unique base boards | 40 | 24 | 8 | 8 |
| `correct_change` (`accept`) | 30 | 18 | 6 | 6 |
| `missing_authorised_change` (`reject`) | 29 | 17 | 6 | 6 |
| `partial_change` (`reject`) | 29 | 17 | 6 | 6 |
| `defect_inside_authorised` (`reject`) | 29 | 17 | 6 | 6 |
| `defect_outside_authorised` (`reject`) | 29 | 17 | 6 | 6 |
| `incomplete_note` (`reject`) | 27 | 17 | 5 | 5 |
| `wrong_note` (`reject`) | 27 | 17 | 5 | 5 |

- **ECO entry change-type counts (245 total entries across 200 samples):** `component_value_changed` (`56`), `component_removed` (`50`), `silkscreen_changed` (`50`), `component_added` (`48`), `trace_reroute` (`41`).
- **Unauthorised physical defect counts (58 defective samples):** `missing_component` (`18`), `solder_bridge` (`16`), `scratch` (`12`), `burn_mark` (`12`).

---

## 5. Limitations

- **2D synthetic rendering:** Pillow primitives do not capture 3D package parallax, metallic solder specular reflections, shadow shifts, or lens distortion; `Rev-A` and `Rev-B` in Phase A are pixel-aligned without camera pose jitter.
- **Templated ECO text:** natural-language ECO sentences are generated from deterministic grammar templates rather than noisy OCR scans or unstructured free-form technician notes.
- **Not real factory evidence:** performance on `revision-eco-pilot-v1` tests algorithmic conditioning logic for Phase B and must never be reported as real PCB AOI accuracy.
