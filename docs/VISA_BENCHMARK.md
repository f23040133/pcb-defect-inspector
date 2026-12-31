# VisA PCB Benchmark Protocol

## Dataset

VisA (Visual Anomaly) by Amazon Science, released under **CC BY 4.0**
(Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly
Detection and Segmentation*, ECCV 2022). Official source:
https://github.com/amazon-science/spot-diff

The four PCB categories (`pcb1`–`pcb4`) each contain about 900 normal training
images and 200–201 official test images (100–101 normal + 100 anomalous with
pixel-level defect masks). Unlike DeepPCB, there is no aligned template image,
so this benchmark tests **normal-only (unsupervised)** anomaly detection rather
than reference differencing.

The dataset is not bundled with this repository. Download it from the
official source and point the tools at the local copy:

```bash
pcb-inspector inspect-visa --root data/VisA
```

Both the original Amazon layout (`pcb1/Data/Images/Normal|Anomaly` with
`split_csv/1cls.csv`) and the reorganised one-class layout (`pcb1/train/good`,
`pcb1/test/good|bad`, `pcb1/ground_truth/bad`) are supported by the loader.
Original-layout splits are keyed by root-relative path from `split_csv/1cls.csv`
and fail loudly if any on-disk image is unmapped or any anomaly mask is missing.

## Protocol

- **Method:** DINOv2 kNN patch memory (frozen quantized DINOv2 ViT-S/14 ONNX,
  2x2 tiling, L2-normalised last-layer patch tokens, seeded random subsample of
  4,096 normal tokens per category, cosine distance to nearest memory token,
  top-16 patch mean for image score). This is a kNN patch-memory baseline, not
  a faithful PatchCore reproduction (no greedy k-centre coreset and no
  mid-level local neighbourhood aggregation).
- **Supervision:** none (normal-only). Uses **all official training normals**
  per category (`pcb1`: 904, `pcb2`: 901, `pcb3`: 905, `pcb4`: 904).
- **Pixel metrics:** computed over **all official test images** (normal test
  images contribute all-zero masks, so their false positives count). Heatmaps
  are resized bilinearly and masks with `NEAREST` to 128x128 (not native mask
  resolution).
- **AUPRO:** MVTec AD convention up to max FPR 0.3, 256 quantile thresholds,
  monotone PRO envelope, linear interpolation at FPR = 0.3.
- **Seeds:** 3 seeds (`7, 11, 23`) over the random 4,096-token subsample;
  reported as `mean ± std`.
- **Diagnostic metric:** best pixel F1 selects its threshold on the evaluated
  set and is reported as a diagnostic only.
- Attribute VisA (CC BY 4.0) in every report that uses it.

## Results (2026-12-31, fixed protocol)

Dataset layout: `original Amazon layout + split_csv/1cls.csv`
(SHA-256 `a48557e6...`). All official training normals and all official test
images (`200`–`201` per category) included in both image and pixel metrics.

| Category | Supervision | Train normals | Test (norm/anom) | Image AUROC | Image AP | Pixel AUROC | AUPRO (@0.3) | Best pixel F1 (diag.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pcb1 | none | 904 | 100 / 100 | 0.880 ± 0.011 | 0.856 ± 0.008 | 0.994 ± 0.001 | 0.902 ± 0.008 | 0.735 ± 0.015 |
| pcb2 | none | 901 | 100 / 100 | 0.745 ± 0.017 | 0.707 ± 0.026 | 0.932 ± 0.001 | 0.770 ± 0.002 | 0.196 ± 0.018 |
| pcb3 | none | 905 | 101 / 100 | 0.890 ± 0.005 | 0.901 ± 0.002 | 0.965 ± 0.001 | 0.738 ± 0.005 | 0.362 ± 0.007 |
| pcb4 | none | 904 | 101 / 100 | 0.975 ± 0.006 | 0.973 ± 0.007 | 0.967 ± 0.001 | 0.845 ± 0.011 | 0.288 ± 0.002 |
| **Mean** | **none** | **903.5** | **402 / 400** | **0.872 ± 0.006** | **0.859 ± 0.010** | **0.965 ± 0.001** | **0.814 ± 0.003** | **0.395 ± 0.006** |

Mean inference latency was ~334 ms/image on CPU in the development environment
(2x2 tiles, quantized ONNX). `pcb2` remains the hardest category for this
configuration. Full machine-readable JSON with per-seed results and provenance:
[`docs/results/visa-benchmark.json`](results/visa-benchmark.json).

## 3-Seed Ablation: Tiling, Greedy k-Centre Coreset, and Local Aggregation

Controlled 3-seed ablation (`train_limit = 50`, `memory_size = 1,024`, all
official test images, `seeds = [7, 11, 23]`; full JSON:
[`docs/results/visa-ablation.json`](results/visa-ablation.json)):

| Configuration | Image AUROC | Pixel AUROC | AUPRO (@0.3) | Best pixel F1 (diag.) |
|---|---:|---:|---:|---:|
| `tiles=1`, random subsample | 0.808 ± 0.012 | 0.925 | 0.603 | 0.309 |
| `tiles=2`, random subsample | 0.832 ± 0.014 | 0.949 | 0.774 | 0.333 |
| **`tiles=2`, greedy k-centre coreset** | **0.887 ± 0.009** | **0.959** | **0.798** | **0.407** |
| `tiles=2`, greedy k-centre + 3×3 local avg | 0.824 ± 0.002 | 0.931 | 0.654 | 0.368 |

**Takeaways & Published SOTA Context:**

- Increasing resolution (`tiles=1 → 2`) boosts AUPRO by **+17.1 pp** (`0.603 → 0.774`).
- **Greedy k-centre coreset** outperforms random subsampling by **+5.5 pp Image AUROC** (`0.832 → 0.887`) and **+7.4 pp Best Pixel F1** (`0.333 → 0.407`), surpassing the 4,096-token full-train random baseline even with 50 training images.
- **Negative result:** PatchCore-style 3×3 local spatial averaging degrades last-layer DINOv2 ViT tokens (`0.887 → 0.824` Image AUROC, `0.798 → 0.654` AUPRO) because ViT self-attention already aggregates global context, so extra spatial blurring over-smooths small PCB defects.
- **SOTA context:** Full-precision mid-layer PatchCore [Roth et al., CVPR 2022] reaches ~95.1% mean image AUROC on VisA [Zou et al., ECCV 2022], and recent transformer methods (INP-Former [Luo et al., CVPR 2025]) exceed 96%. The remaining ~6–7 pp gap reflects our quantized last-layer ONNX ViT-S/14 lacking multi-scale mid-layer features.

### Reproduce

```bash
pcb-inspector benchmark-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx \
  --tiles 2 --seeds 7 11 23 \
  --output docs/results/visa-benchmark.json

pcb-inspector ablate-visa --root data/VisA \
  --model models/dinov2-small-quantized.onnx \
  --train-limit 50 --memory-size 1024 --seeds 7 11 23 \
  --output docs/results/visa-ablation.json
```

For long CPU runs, pass `--checkpoint-dir <dir>` to save and resume completed
categories automatically. VisA is CC BY 4.0 (Amazon Science); attribute it in
any reuse.
