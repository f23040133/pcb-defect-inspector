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

## Limitations

- Many defects were artificially added to real PCB imagery.
- Images are binarised, aligned crops, not raw factory camera frames.
- Annotation boxes are not pixel-level defect masks.
- Benchmark images contain defects, so normal-board false-positive rate needs
  a separate normal-image protocol.
- Results must be reported with the exact split, sample count, and threshold.
