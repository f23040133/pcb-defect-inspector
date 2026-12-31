# DeepPCB Benchmark Protocol

DeepPCB is the first public real-image benchmark for PCB Defect Inspector. It
contains aligned defect-free template and tested PCB image pairs with bounding
boxes for six defect classes: open, short, mousebite, spur, copper, and
pin-hole.

## Licence and data handling

The DeepPCB authors state that the dataset may be used for research purposes.
This project does not bundle or redistribute DeepPCB images. Download it from
the authors' repository and keep it outside this repository:

```bash
git clone https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB
```

## Official split group overlap

DeepPCB organises images into board-design group folders (`groupXXXXX`).
Inspection of the official `trainval.txt` (1,000 images) and `test.txt`
(500 images) reveals:

- **Official `trainval` groups (7):** `group00041`, `group13000`, `group20085`,
  `group44000`, `group50600`, `group77000`, `group92000`.
- **Official `test` groups (11):** all **7** `trainval` groups plus **4 unseen
  groups** (`group12000`, `group12100`, `group12300`, `group90100`).

To avoid board-design leakage during parameter/threshold selection, all
internal validation splits in this repository partition `trainval` **by whole
group folder** (`protocol.split_by_group`), holding out `group77000` and
`group92000` (211 images) from the 5 training groups (789 images).

## Peak-parameter validation sweep (committed code + JSON)

```bash
pcb-inspector sweep-deeppcb-peaks \
  --root data/DeepPCB \
  --output docs/results/deeppcb-peak-sweep.json
```

Sweeping `peak_threshold ∈ {0.80, 0.85, 0.90, 0.95}` and
`box_size ∈ {32, 48, 64}` on the held-out group validation split (`group77000`,
`group92000`; 211 images, 1,135 GT boxes) selects `peak_threshold = 0.95`,
`box_size = 48`, `suppression_radius = 48` (validation class-agnostic box F1
`0.781`, precision `0.657`, recall `0.964`).

## Classical reference baseline — official test split

```bash
pcb-inspector benchmark-deeppcb \
  --root data/DeepPCB --split test \
  --output docs/results/deeppcb-test-full.json
```

- Official 500-image test split (3,140 GT boxes), supervision: **template**:
  - Class-agnostic box @ IoU 0.33: precision `0.489` (95% CI `0.460–0.522`),
    recall `0.807` (95% CI `0.786–0.830`), **F1 `0.609` (95% CI `0.582–0.639`)**.
  - Class-agnostic box @ IoU 0.50: precision `0.278`, recall `0.459`,
    F1 `0.346` (95% CI `0.326–0.368`).
  - Per-class recall @ IoU 0.33 ranged from `0.719` (`pin-hole`) to `0.900` (`short`).

## Defect classifier false-positive filter

A lightweight, interpretable NumPy multinomial logistic classifier (~8 KB
`.npz` weights) is trained on aligned candidate crops + GT-centred crops from
the 5 training groups (789 images, 14,789 training candidates) and validated on
the 2 disjoint validation groups (`group77000`, `group92000`; 211 images,
1,666 **detector-only** candidates — ground-truth-centred oracle crops are
excluded from validation and reported separately).

- Validation crop accuracy (detector-only): `0.818` (oracle GT-centred crops
  reported separately: `0.748`).
- Validation class-agnostic box F1 @ IoU 0.33: `0.781` unfiltered → **`0.936`**
  at **`keep_threshold = 0.50`** (chosen automatically by the committed 13-point
  sweep `0.10–0.90` and stored inside the `.npz`).

### Frozen official test result (500 images, 95% bootstrap CIs)

| Method | Supervision | Precision | Recall | Class-agnostic box F1 @ IoU 0.33 (95% CI) |
|---|---|---:|---:|---:|
| Classical reference | template | 0.489 | 0.807 | 0.609 (0.582–0.639) |
| DINOv2 template feature difference | template | 0.630 | 0.693 | 0.660 |
| **Reference + classifier filter** | **template + labelled** | **0.828** | **0.793** | **0.810 (0.789–0.831)** |

- False-positive boxes fell **2,654 → 517**.
- Matched-box defect-class accuracy @ IoU 0.33: **`85.3%` (95% CI `83.8%–86.8%`)**.
- Class-agnostic box F1 @ IoU 0.50: `0.346` → **`0.463` (95% CI `0.441–0.484`)**.

## Official class-aware DeepPCB evaluation (IoU 0.33)

Predictions are exported in DeepPCB's `x1,y1,x2,y2,confidence,type` format
(`--export-predictions`, writing 500 per-image `.txt` files + `submit.zip`) and
evaluated under the exact class-aware matching and AP rules of
`data/DeepPCB/evaluation/script.py` (which itself requires legacy Python 2.7 +
`Polygon2`, unavailable on Ubuntu 24.04).

Framed honestly as a **lightweight, interpretable NumPy baseline** (no GPU, no
deep detector):

| Metric (IoU 0.33, class-aware) | Reference + NumPy classifier (ours) | DeepPCB authors' supervised deep detector |
|---|---:|---:|
| **6-class mAP** (mean per-class AP) | **0.556** (global AP `0.562`) | **0.986** |
| **Class-aware F-score (hmean)** | **0.692 (95% CI `0.671–0.714`)** | **0.982** |
| Class-aware Precision / Recall | 0.707 / 0.677 | — |

Per-class official evaluation (`docs/results/deeppcb-classifier-test-full.json`):

| Class | GT boxes | Predicted | TP | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| copper | 464 | 416 | 390 | 0.938 | 0.841 | 0.886 | 0.781 |
| short | 478 | 552 | 368 | 0.667 | 0.770 | 0.715 | 0.657 |
| open | 659 | 578 | 411 | 0.711 | 0.624 | 0.665 | 0.523 |
| spur | 483 | 424 | 304 | 0.717 | 0.629 | 0.670 | 0.515 |
| mousebite | 586 | 585 | 348 | 0.595 | 0.594 | 0.594 | 0.430 |
| pin-hole | 470 | 453 | 306 | 0.675 | 0.651 | 0.663 | 0.427 |

## Reproduce

```bash
pcb-inspector sweep-deeppcb-peaks --root data/DeepPCB \
  --output docs/results/deeppcb-peak-sweep.json
pcb-inspector benchmark-deeppcb --root data/DeepPCB --split test \
  --output docs/results/deeppcb-test-full.json
pcb-inspector train-deeppcb-classifier --root data/DeepPCB \
  --output models/deeppcb-classifier.npz \
  --report-output docs/results/deeppcb-classifier-training.json
pcb-inspector benchmark-deeppcb-classifier --root data/DeepPCB \
  --model models/deeppcb-classifier.npz --split test \
  --export-predictions outputs/deeppcb-preds \
  --output docs/results/deeppcb-classifier-test-full.json
```

Machine-readable reports (each with git SHA, command, package versions, dataset info, and seed):

- [`results/deeppcb-peak-sweep.json`](results/deeppcb-peak-sweep.json)
- [`results/deeppcb-test-full.json`](results/deeppcb-test-full.json)
- [`results/deeppcb-classifier-training.json`](results/deeppcb-classifier-training.json)
- [`results/deeppcb-classifier-test-full.json`](results/deeppcb-classifier-test-full.json)

## Limitations

- Trained classifier weights are not redistributed (derived from research-use DeepPCB data).
- Many DeepPCB defects were artificially added to binarised, aligned PCB crops.
- All test images contain defects, so normal-board false-positive rate is not measured by DeepPCB.
- Fixed 48×48 candidate boxes limit IoU 0.50 and small-defect (`mousebite`, `pin-hole`) AP.
- Not factory performance.
