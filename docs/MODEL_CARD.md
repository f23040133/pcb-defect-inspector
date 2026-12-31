# Model Card

## Models

PCB Defect Inspector provides four transparent baselines:

1. **Reference difference** — aligned normal-reference comparison.
2. **PatchCore-lite** — greedy-coreset patch memory bank.
3. **PaDiM** — per-position regularised Gaussian patch model.
4. **Prototype residual** — INP-inspired normal-prototype reconstruction residual.

An optional frozen ViT feature adapter can replace handcrafted patch descriptors in the normal-only baselines when PyTorch/timm are installed.

## Intended use

- Research and portfolio demonstration
- Synthetic experiment design
- Baseline comparison before real-data collection
- Prototype camera/API/edge workflow development

## Out of scope

- Safety-critical quality decisions
- Factory acceptance without real-board validation
- Claims about unseen PCB products, lighting rigs, or defect types
- Automated rejection machinery without independent safety engineering

## Training data

The software-complete release is evaluated on deterministic synthetic PCB images. Normal-only baselines train on normal examples only. No real industrial images are included.

## Evaluation

See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for protocol, metrics, robustness, latency, and limitations. Synthetic image AUROC values (1.000) are pipeline sanity checks under a controlled same-product protocol, not indicators of real-world difficulty.

## Limitations and risks

- Synthetic components, traces, silkscreen, and defects are simplified.
- Reference and PaDiM methods require alignment and a stable board layout.
- Handcrafted patch features may not transfer to photographed boards.
- Thresholds calibrated on synthetic data must be recalibrated on validation images from the target camera.
- Small defects, reflective solder, shadows, and occlusion require dedicated real-data failure analysis.

## Owner

Myan Uddin.

## DINOv2 baselines

- **DINOv2 template feature difference** (DeepPCB): frozen DINOv2 ViT-S/14 quantized ONNX features, 2x2 tiling, nearest-patch cosine distance against each board's aligned template (supervision: template). DeepPCB official test: precision 0.630, recall 0.693, class-agnostic box F1 0.660 at IoU 0.33.
- **DINOv2 kNN patch memory** (VisA): frozen DINOv2 ViT-S/14 quantized ONNX features, 2x2 tiling, seeded random subsample of 4,096 normal patch tokens per category (supervision: none / normal-only). See [VISA_BENCHMARK.md](VISA_BENCHMARK.md).

Weights are Apache-2.0 and downloaded separately; they are not bundled with this repository.
