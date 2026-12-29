# Project Charter

## Mission

Build a reproducible, research-grade computer-vision system for printed-circuit-board defect inspection that progresses from controlled synthetic experiments to real-board validation and edge deployment.

## Owner

**Myan Uddin** — computer-vision researcher working on industrial visual anomaly detection, Vision Transformers, and embedded inspection systems.

## Primary audiences

- Master's supervisors and research collaborators evaluating Myan's technical depth
- Computer-vision and industrial-inspection employers
- Students and engineers learning anomaly detection through a concrete PCB use case
- Future contributors interested in synthetic data, benchmarking, and edge AI

## Product principles

1. **Evidence before claims.** Synthetic, validation, and real-world results are always labelled separately.
2. **Reproducibility by default.** Experiments record seeds, configuration, data version, metrics, and failure cases.
3. **Small verified increments.** Every change should be understandable, tested, documented, and independently useful.
4. **Research and engineering together.** Model ideas must eventually meet latency, robustness, and deployment constraints.
5. **No artificial activity.** Commits represent completed work, not activity for its own sake.

## Scope

- Synthetic PCB and defect generation with exact masks
- Classical and learning-based anomaly-detection baselines
- Robustness studies under lighting, alignment, camera, and domain shift
- Real PCB image collection and annotation protocol
- Interactive inspection dashboard
- ONNX and edge-device deployment benchmarks

## Non-goals for the current phase

- Claiming factory readiness from synthetic results
- Collecting or publishing private industrial data
- Training a large foundation model from scratch
- Supporting every PCB type before validating a narrow, measurable workflow

## Version plan

| Version | Theme | Exit criteria |
|---|---|---|
| `v0.1.0` | Synthetic MVP | Generator, reference detector, CLI, tests, evaluation, CI |
| `v0.2.0` | Dataset & robustness | Versioned dataset export, augmentation, misalignment/lighting benchmark |
| `v0.3.0` | Learning baselines | PatchCore-lite and prototype-based comparison with reproducible metrics |
| `v0.4.0` | Real-board validation | Consented real images, annotation protocol, synthetic-to-real gap report |
| `v0.5.0` | Interactive product | Inspection dashboard and inference API |
| `v1.0.0` | Edge-ready system | ONNX export, device latency report, model card, documented limitations |

## Success criteria

The project is successful when an external reviewer can clone the repository, reproduce the headline experiment, understand what the results do and do not prove, inspect failure cases, and see a credible path from synthetic research to a deployable inspection system.
