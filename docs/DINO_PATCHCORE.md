# DINOv2 Template Feature Difference (DeepPCB)

## Method

The project includes a frozen **DINOv2 ViT-S/14** feature extractor through a quantized ONNX model (Apache-2.0 weights, downloaded by the user and not bundled in this repository). Each 640x640 DeepPCB image is split into a 2x2 tile grid; every tile is resized to 224x224 and produces a 16x16 grid of 384-dimensional patch tokens, giving a 32x32 token grid (1,024 tokens) for the full board.

Two modes are supported:

- `template` (**DINOv2 template feature difference**, reported below): each test patch is scored by cosine distance to its nearest patch in that board's own aligned defect-free template (1,024 reference tokens per image). There is no cross-board memory bank, no greedy k-centre coreset, and no mid-level local neighbourhood aggregation, so this is a template feature-difference baseline rather than PatchCore.
- `global` (**DINOv2 kNN patch memory (global)**): defect-free templates from DeepPCB trainval form one shared greedy-coreset memory bank.

The global mode performed poorly in a 50-image smoke benchmark (class-agnostic box F1 0.173 at IoU 0.33) because DeepPCB contains many different board designs; a shared memory bank confuses design variation with defects. Template mode is therefore the reported configuration.

## Reproduce

```bash
pip install -e '.[onnx]'
pcb-inspector download-dinov2 --output models/dinov2-small-quantized.onnx
pcb-inspector benchmark-dino-patchcore \
  --root data/DeepPCB \
  --model models/dinov2-small-quantized.onnx \
  --mode template --tiles 2 --validation-limit 100 \
  --output outputs/dino-patchcore-test-full.json
```

Peak parameters were selected on 100 held-out trainval validation images (percentile 99.9, peak threshold 0.65, box size 48; validation class-agnostic box F1 0.661 at IoU 0.33), then frozen for the official test split.

## Official DeepPCB test result

500 images, **class-agnostic box F1 at IoU 0.33** (for context, the DeepPCB authors report **98.6% mAP / 98.2% class-aware F-score** at IoU 0.33 using supervised object detectors — see [DeepPCB](https://github.com/tangsanli5201/DeepPCB)):

| Method | Supervision | Precision | Recall | Class-agnostic box F1 @ IoU 0.33 | F1 @ IoU 0.50 |
|---|---|---:|---:|---:|---:|
| Classical reference | template | 0.489 | 0.807 | 0.609 | 0.346 |
| DINOv2 template feature difference | template | 0.630 | 0.693 | **0.660** | 0.334 |
| Reference + defect classifier | template + labelled | **0.828** | **0.793** | **0.810** | **0.463** |

DINOv2 template feature difference latency was 1,171 ms/image in the development environment, versus about 306 ms/image for the classifier pipeline.

## Interpretation

Frozen DINOv2 features improve over the raw classical reference but do not beat the supervised candidate classifier on DeepPCB. The likely reasons are the 224x224 tile resize losing small-defect detail, binarised DeepPCB imagery differing from DINOv2 pretraining data, and box extraction from a coarse 32x32 token grid. The value of this module is a reproducible foundation-feature baseline. It is not factory performance or official class-aware mAP.
