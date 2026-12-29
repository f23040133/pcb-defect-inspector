# Synthetic-to-Real Domain-Gap Study Design

This study is designed and ready to run when consented real PCB photographs are available. No real-world result is claimed in the software-complete release.

## Research questions

1. How much does performance drop from synthetic to photographed boards?
2. Which defect types transfer worst?
3. Does synthetic pretraining or augmentation improve real validation performance?
4. Which failure modes are caused by alignment, lighting, reflectance, or defect appearance?
5. What latency/accuracy trade-off is achievable on Raspberry Pi and ESP32-CAM workflows?

## Experimental arms

- Synthetic-only training, real test
- Real normal-only training, real test
- Synthetic plus real normal training, real test
- Reference difference with and without alignment
- Handcrafted patch features versus frozen ViT features

## Controls

- Same physical-board test split for every method
- Thresholds selected on validation data only
- Fixed camera/lighting protocol
- Per-defect image AUROC/AP and pixel AUPRO/F1
- Failure gallery grouped by cause
- End-to-end latency measured on target hardware

## Required artefacts

- Dataset card and consent record
- Capture-session metadata
- Model card update
- Benchmark JSON for every run
- Failure gallery
- Short decision note: deploy, collect more data, or redesign
