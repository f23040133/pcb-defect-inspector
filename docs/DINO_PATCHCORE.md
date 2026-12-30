# DINOv2 PatchCore

## Method

The project includes a frozen **DINOv2 ViT-S/14** feature extractor through a quantized ONNX model (Apache-2.0 weights, downloaded by the user and not bundled in this repository). Each 640x640 DeepPCB image is split into a 2x2 tile grid; every tile is resized to 224x224 and produces a 16x16 grid of 384-dimensional patch tokens, giving a 32x32 token grid for the full board.

Two memory-bank modes are supported:

- `template`: each board's aligned defect-free template forms its own 1,024-token PatchCore memory bank. A test patch is scored by cosine distance to its nearest template patch.
- `global`: defect-free templates from DeepPCB trainval form one shared coreset memory bank.

The global mode performed poorly in a 50-image smoke benchmark (F1 0.173 at IoU 0.33) because DeepPCB contains many different board designs; a shared memory bank confuses design variation with defects. Template mode is therefore the reported configuration.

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

Peak parameters were selected on 100 held-out trainval validation images (percentile 99.9, peak threshold 0.65, box size 48; validation F1 0.661), then frozen for the official test split.

## Official DeepPCB test result

500 images, class-agnostic boxes:

| Method | Precision | Recall | F1 @ IoU 0.33 | F1 @ IoU 0.50 |
|---|---:|---:|---:|---:|
| Classical reference | 0.489 | 0.807 | 0.609 | 0.346 |
| DINOv2 PatchCore (template) | 0.630 | 0.693 | **0.660** | 0.334 |
| Reference + defect classifier | **0.872** | 0.786 | **0.827** | **0.475** |

DINO PatchCore latency was 1,171 ms/image in the development environment, versus about 306 ms/image for the classifier pipeline.

## Interpretation

DINOv2 features improve over the raw classical reference but do not beat the supervised candidate classifier on DeepPCB. The likely reasons are the 224x224 tile resize losing small-defect detail, binarised DeepPCB imagery differing from DINOv2 pretraining data, and box extraction from a coarse 32x32 token grid. The value of this module is a reproducible foundation-feature baseline and a memory-bank route for normal-only inspection when labelled defects are unavailable. It is not factory performance or official class-aware mAP.
