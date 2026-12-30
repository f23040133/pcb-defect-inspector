"""Reproducible model, robustness, failure, and latency benchmarks."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .alignment import align_to_reference
from .detector import inspect_against_reference
from .metrics import aupro, average_precision, best_f1_threshold, pixel_metrics, roc_auc
from .models import build_baselines
from .synthetic import DEFECT_TYPES, generate_pcb
from .transforms import AugmentationConfig, augment_pair
from .visualize import create_overlay


def _round(value: float) -> float:
    return round(float(value), 6)


def benchmark_models(
    train_normal: int = 12,
    test_per_class: int = 8,
    seed_start: int = 30_000,
    width: int = 320,
    height: int = 240,
    patch_size: int = 16,
) -> dict[str, object]:
    """Compare normal-only baselines on disjoint synthetic seeds."""

    if min(train_normal, test_per_class) < 2:
        raise ValueError("Benchmark counts must be at least 2")
    # Normal-only industrial inspection normally models one board product.
    # Training therefore uses camera/lighting variants of one normal layout;
    # unseen-layout generalisation is a separate, harder study.
    base = generate_pcb(seed=seed_start, width=width, height=height)
    train_images = []
    for index in range(train_normal):
        image, _ = augment_pair(
            base.image,
            base.mask,
            AugmentationConfig(
                brightness=1.0 + ((index % 3) - 1) * 0.05,
                contrast=1.0 + (index % 2) * 0.04,
                noise_std=1.5,
                blur_radius=0.4 if index % 4 == 0 else 0.0,
                seed=seed_start + index,
            ),
        )
        train_images.append(image)
    test_cases: list[dict[str, Any]] = []
    for index in range(test_per_class):
        config = AugmentationConfig(
            brightness=1.0 + ((index % 3) - 1) * 0.06,
            contrast=1.0 + ((index + 1) % 2) * 0.05,
            noise_std=2.0,
            seed=seed_start + 10_000 + index,
        )
        normal_image, normal_mask = augment_pair(base.image, base.mask, config)
        test_cases.append(
            {"label": 0, "defect": "normal", "seed": seed_start, "image": normal_image, "mask": normal_mask}
        )
        for defect in DEFECT_TYPES:
            sample = generate_pcb(seed=seed_start, width=width, height=height, defect=defect)
            image, mask = augment_pair(sample.image, sample.mask, config)
            test_cases.append(
                {
                    "label": 1,
                    "defect": defect,
                    "seed": seed_start,
                    "image": image,
                    "mask": mask,
                }
            )

    results: dict[str, object] = {}
    for name, model in build_baselines(patch_size=patch_size).items():
        started = time.perf_counter()
        model.fit(train_images)
        fit_seconds = time.perf_counter() - started
        labels, scores, heatmaps, masks = [], [], [], []
        started = time.perf_counter()
        for case in test_cases:
            result = model.inspect(case["image"])
            labels.append(case["label"])
            scores.append(result.score)
            if case["label"]:
                heatmaps.append(result.heatmap)
                masks.append(case["mask"])
        inference_seconds = time.perf_counter() - started
        best = best_f1_threshold(heatmaps, masks)
        pixel_heat = np.concatenate([heat.ravel() for heat in heatmaps])
        pixel_mask = np.concatenate([(mask > 0).ravel() for mask in masks])
        results[name] = {
            "image_auroc": _round(roc_auc(np.asarray(labels), np.asarray(scores))),
            "image_average_precision": _round(
                average_precision(np.asarray(labels), np.asarray(scores))
            ),
            "pixel_auroc_defective_only": _round(roc_auc(pixel_mask, pixel_heat)),
            "pixel_aupro_defective_only": _round(aupro(heatmaps, masks)),
            "best_pixel_f1": _round(best["f1"]),
            "best_f1_threshold": _round(best["threshold"]),
            "calibrated_threshold": _round(model.threshold_ or 0.0),
            "fit_seconds": _round(fit_seconds),
            "mean_inference_ms": _round(inference_seconds / len(test_cases) * 1000),
        }

    return {
        "benchmark": "synthetic-normal-only-model-comparison",
        "protocol": {
            "train_normal": train_normal,
            "test_per_class": test_per_class,
            "test_images": len(test_cases),
            "image_size": [width, height],
            "patch_size": patch_size,
            "seed_start": seed_start,
            "split_rule": "same board product; disjoint camera/lighting augmentation seeds",
        },
        "models": results,
        "warning": "Synthetic benchmark only; do not interpret as real PCB performance.",
    }


def robustness_benchmark(
    samples_per_defect: int = 6,
    seed_start: int = 40_000,
    width: int = 320,
    height: int = 240,
    threshold: float = 0.18,
) -> dict[str, object]:
    """Measure reference-detector degradation under camera perturbations."""

    conditions: dict[str, AugmentationConfig] = {
        "clean": AugmentationConfig(),
        "lighting": AugmentationConfig(brightness=1.18, contrast=0.9, gamma=1.12),
        "noise": AugmentationConfig(noise_std=7.0, seed=7),
        "blur": AugmentationConfig(blur_radius=1.4),
        "shift_6px": AugmentationConfig(translate_x=6, translate_y=-4),
        "rotation_2deg": AugmentationConfig(rotation_degrees=2.0),
        "perspective": AugmentationConfig(perspective=0.035),
    }
    rows: dict[str, object] = {}
    for condition, config in conditions.items():
        detections = 0
        total = 0
        f1_values: list[float] = []
        scores: list[float] = []
        for offset in range(samples_per_defect):
            seed = seed_start + offset
            reference = generate_pcb(seed=seed, width=width, height=height)
            for defect in DEFECT_TYPES:
                sample = generate_pcb(seed=seed, width=width, height=height, defect=defect)
                image, mask = augment_pair(sample.image, sample.mask, config)
                result = inspect_against_reference(image, reference.image, threshold=threshold)
                detections += int(result.verdict == "defect")
                total += 1
                scores.append(result.score)
                f1_values.append(
                    pixel_metrics(result.heatmap >= threshold, mask > 0)["f1"]
                )
        rows[condition] = {
            "detection_rate": _round(detections / total),
            "mean_pixel_f1": _round(float(np.mean(f1_values))),
            "mean_score": _round(float(np.mean(scores))),
        }

    # Alignment recovery is reported separately because it changes the method.
    detections = 0
    total = 0
    f1_values = []
    config = conditions["shift_6px"]
    for offset in range(samples_per_defect):
        seed = seed_start + offset
        reference = generate_pcb(seed=seed, width=width, height=height)
        for defect in DEFECT_TYPES:
            sample = generate_pcb(seed=seed, width=width, height=height, defect=defect)
            image, mask = augment_pair(sample.image, sample.mask, config)
            aligned, _ = align_to_reference(image, reference.image)
            result = inspect_against_reference(aligned, reference.image, threshold=threshold)
            detections += int(result.verdict == "defect")
            total += 1
            f1_values.append(pixel_metrics(result.heatmap >= threshold, mask > 0)["f1"])
    rows["shift_6px_aligned"] = {
        "detection_rate": _round(detections / total),
        "mean_pixel_f1": _round(float(np.mean(f1_values))),
        "note": "Phase-correlation alignment applied before inspection; "
        "mask remains in shifted coordinates for a conservative F1.",
    }
    return {
        "benchmark": "synthetic-reference-robustness",
        "samples_per_defect": samples_per_defect,
        "image_size": [width, height],
        "threshold": threshold,
        "conditions": rows,
        "warning": "Controlled synthetic perturbations, not a camera qualification test.",
    }


def create_failure_gallery(
    output_path: Path,
    samples_per_defect: int = 8,
    seed_start: int = 50_000,
    width: int = 320,
    height: int = 240,
    threshold: float = 0.18,
    columns: int = 4,
) -> dict[str, object]:
    """Save the lowest-F1 reference-detector cases as a labelled contact sheet."""

    cases: list[dict[str, Any]] = []
    for offset in range(samples_per_defect):
        seed = seed_start + offset
        reference = generate_pcb(seed=seed, width=width, height=height)
        for defect in DEFECT_TYPES:
            sample = generate_pcb(seed=seed, width=width, height=height, defect=defect)
            # A shifted camera view creates informative, reproducible failures.
            image, mask = augment_pair(
                sample.image,
                sample.mask,
                AugmentationConfig(translate_x=5, translate_y=3, brightness=1.08),
            )
            result = inspect_against_reference(image, reference.image, threshold=threshold)
            metrics = pixel_metrics(result.heatmap >= threshold, mask > 0)
            cases.append(
                {
                    "seed": seed,
                    "defect": defect,
                    "score": result.score,
                    "verdict": result.verdict,
                    "f1": metrics["f1"],
                    "overlay": create_overlay(image, result),
                }
            )
    cases.sort(key=lambda case: (case["f1"], case["score"]))
    selected = cases[: columns * 2]
    label_height = 28
    rows = int(np.ceil(len(selected) / columns))
    sheet = Image.new("RGB", (columns * width, rows * (height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, case in enumerate(selected):
        x = (index % columns) * width
        y = (index // columns) * (height + label_height)
        sheet.paste(Image.fromarray(case["overlay"]), (x, y + label_height))
        draw.text(
            (x + 8, y + 7),
            f"{case['defect']} seed={case['seed']} F1={case['f1']:.3f} {case['verdict']}",
            fill=(20, 20, 20),
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    summary: dict[str, object] = {
        "gallery": str(output_path),
        "condition": "5px/3px camera shift plus brighter lighting",
        "cases": [
            {key: case[key] for key in ("seed", "defect", "score", "verdict", "f1")}
            for case in selected
        ],
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def benchmark_latency(
    functions: dict[str, Callable[[], Any]],
    warmup: int = 3,
    repeats: int = 30,
) -> dict[str, object]:
    """Measure latency percentiles for named callables on the current device."""

    if repeats <= 0 or warmup < 0:
        raise ValueError("repeats must be positive and warmup non-negative")
    results: dict[str, object] = {}
    for name, function in functions.items():
        for _ in range(warmup):
            function()
        timings = []
        for _ in range(repeats):
            started = time.perf_counter()
            function()
            timings.append((time.perf_counter() - started) * 1000)
        results[name] = {
            "mean_ms": _round(statistics.mean(timings)),
            "p50_ms": _round(statistics.median(timings)),
            "p95_ms": _round(float(np.percentile(timings, 95))),
            "fps_at_mean": _round(1000 / statistics.mean(timings)),
            "repeats": repeats,
        }
    return {"device": "current execution environment", "results": results}
