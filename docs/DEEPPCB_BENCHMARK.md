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

IoU 0.33 follows the DeepPCB benchmark convention. Because the box metrics
below are **class-agnostic box F1 at IoU 0.33**, they are not directly
comparable to official class-aware mAP. For context, the DeepPCB authors report
**98.6% mAP and 98.2% class-aware F-score** at IoU 0.33 with supervised
detectors ([tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB)).

## Results — 2026-12-30

Method: phase-correlation alignment, reference-difference heatmap, and
local-mean-ranked peak boxes (supervision: **template**). Peak parameters
(threshold 0.95, 48-pixel box, 48-pixel suppression radius, maximum 20 boxes)
were selected using the first 200 trainval images, then frozen for the official
test split.

| Split | Supervision | Images | GT boxes | Precision | Recall | Class-agnostic box F1 @ IoU 0.33 |
|---|---|---:|---:|---:|---:|---:|
| Trainval calibration subset | template | 200 | 1,535 | 0.570 | 0.893 | 0.696 |
| Official test | template | 500 | 3,140 | 0.489 | 0.807 | 0.609 |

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

## Defect classifier false-positive filter

A NumPy-only multinomial logistic classifier was trained on aligned candidate crops from 800 DeepPCB trainval images and calibrated on the remaining deterministic 200-image trainval validation split. It predicts background plus the six DeepPCB defect classes from signed/absolute template-difference, gradient, spatial-bin, and heatmap features.

- Training candidates: 14,203
- Validation candidates: 3,387
- Validation crop accuracy: 0.845
- Selected keep threshold: 0.70 defect probability, chosen on validation
- Validation class-agnostic box F1 at IoU 0.33: 0.673 before filtering, 0.859 after filtering

Frozen official test result (**class-agnostic box F1 at IoU 0.33**; DeepPCB authors' supervised detectors reach 98.6% mAP / 98.2% class-aware F-score at IoU 0.33):

| Method | Supervision | Precision | Recall | Class-agnostic box F1 @ IoU 0.33 |
|---|---|---:|---:|---:|
| Reference peak boxes | template | 0.489 | 0.807 | 0.609 |
| DINOv2 template feature difference | template | 0.630 | 0.693 | 0.660 |
| Reference + classifier filter | template + labelled | **0.872** | 0.786 | **0.827** |

False-positive boxes fell from 2,654 to 362. Matched-box defect-class accuracy was 0.857. At IoU 0.50, class-agnostic box F1 improved from 0.346 to 0.475. Latency was 306 ms/image in the development environment.

Train and evaluate:

```bash
pcb-inspector train-deeppcb-classifier \
  --root data/DeepPCB \
  --output outputs/deeppcb-classifier.npz \
  --report-output outputs/deeppcb-classifier-training.json
pcb-inspector benchmark-deeppcb-classifier \
  --root data/DeepPCB \
  --model outputs/deeppcb-classifier.npz \
  --split test --keep-threshold 0.7 \
  --output outputs/deeppcb-classifier-test-full.json
```

The trained weights are not redistributed because they were derived from research-use DeepPCB data. Box metrics remain class-agnostic for direct comparison; this is not official class-aware mAP or factory performance.
