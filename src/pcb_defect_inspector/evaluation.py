"""Synthetic evaluation for the reference-based baseline."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .detector import inspect_against_reference
from .synthetic import DEFECT_TYPES, generate_pcb


def _pixel_metrics(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def evaluate_synthetic(
    samples_per_defect: int = 10,
    seed_start: int = 1000,
    threshold: float = 0.18,
) -> dict[str, object]:
    """Evaluate normal/defective synthetic boards.

    This is a pipeline sanity benchmark. Because the reference and defective
    boards share an exact synthetic layout, scores are expected to be much
    higher than performance on photographed PCBs.
    """

    if samples_per_defect <= 0:
        raise ValueError("samples_per_defect must be positive")

    per_defect: dict[str, list[dict[str, float]]] = defaultdict(list)
    normal_false_positives = 0
    defect_detections = 0
    defect_total = 0

    for offset in range(samples_per_defect):
        seed = seed_start + offset
        reference = generate_pcb(seed=seed)
        normal_result = inspect_against_reference(
            reference.image, reference.image, threshold=threshold
        )
        if normal_result.verdict != "normal":
            normal_false_positives += 1

        for defect in DEFECT_TYPES:
            sample = generate_pcb(seed=seed, defect=defect)
            result = inspect_against_reference(
                sample.image, reference.image, threshold=threshold
            )
            predicted = result.heatmap >= threshold
            actual = sample.mask > 0
            per_defect[defect].append(_pixel_metrics(predicted, actual))
            defect_total += 1
            if result.verdict == "defect":
                defect_detections += 1

    summary: dict[str, dict[str, float]] = {}
    for defect_name, rows in per_defect.items():
        summary[defect_name] = {
            metric: round(float(np.mean([row[metric] for row in rows])), 6)
            for metric in ("precision", "recall", "f1", "iou")
        }

    return {
        "benchmark": "synthetic-reference-sanity-check",
        "samples_per_defect": samples_per_defect,
        "normal_boards": samples_per_defect,
        "normal_false_positives": normal_false_positives,
        "defective_boards": defect_total,
        "defect_detection_rate": round(defect_detections / defect_total, 6),
        "threshold": threshold,
        "per_defect": summary,
        "warning": "Synthetic aligned-reference results do not estimate real factory performance.",
    }
