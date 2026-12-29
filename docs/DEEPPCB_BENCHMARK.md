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

## Run

```bash
pcb-inspector benchmark-deeppcb \
  --root data/DeepPCB \
  --split test \
  --threshold 0.18 \
  --output outputs/deeppcb-benchmark.json
```

Use `--limit 50` for a quick smoke run. The official test split is the default
reporting split; do not tune the threshold on the test split and then present
the result as unbiased.

## Metrics

- Image detection rate
- Class-agnostic box precision/recall/F1 at IoU 0.33 and 0.50
- Per-class recall at IoU 0.33
- Mean box-mask pixel precision/recall/F1/IoU
- Mean latency per image

IoU 0.33 follows the DeepPCB benchmark convention. The current detector does
not classify defect type, so these results are not official class-aware mAP.

## Results — 2026-12-30

Method: phase-correlation alignment, reference-difference heatmap, and
local-mean-ranked peak boxes. Peak parameters (threshold 0.95, 48-pixel box,
48-pixel suppression radius, maximum 20 boxes) were selected using the first
200 trainval images, then frozen for the official test split.

| Split | Images | GT boxes | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Trainval calibration subset | 200 | 1,535 | 0.570 | 0.893 | 0.696 |
| Official test | 500 | 3,140 | 0.489 | 0.807 | 0.609 |

Box metrics above use class-agnostic matching at IoU 0.33. On the full test
split, IoU 0.50 precision/recall/F1 were 0.278/0.459/0.346, image detection
rate was 1.000, and mean latency was 252.9 ms/image in the development
environment. Per-class recall at IoU 0.33 ranged from 0.719 (pin-hole) to
0.900 (short).

Machine-readable reports:

- [`results/deeppcb-trainval-200.json`](results/deeppcb-trainval-200.json)
- [`results/deeppcb-test-full.json`](results/deeppcb-test-full.json)

Interpretation: the classical reference baseline localizes most annotated
defects, but roughly half of its predicted boxes are false positives. A
learned feature model and defect classifier are needed for official
class-aware mAP and production-level precision.

## Limitations

- Many defects were artificially added to real PCB imagery.
- Images are binarised, aligned crops, not raw factory camera frames.
- Annotation boxes are not pixel-level defect masks.
- Benchmark images contain defects, so normal-board false-positive rate needs
  a separate normal-image protocol.
- Results must be reported with the exact split, sample count, and threshold.
