"""Shared benchmark protocol utilities: box matching, group splits, and CIs.

Public helpers used across DeepPCB, classifier, and DINOv2 benchmarks so no
module imports private underscore functions from another module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from PIL import Image

T = TypeVar("T")


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an image from disk as an HxWx3 uint8 RGB NumPy array."""

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def box_iou(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """Compute inclusive-pixel Intersection-over-Union between two boxes."""

    x_min = max(int(a["x_min"]), int(b["x_min"]))
    y_min = max(int(a["y_min"]), int(b["y_min"]))
    x_max = min(int(a["x_max"]), int(b["x_max"]))
    y_max = min(int(a["y_max"]), int(b["y_max"]))
    intersection = max(0, x_max - x_min + 1) * max(0, y_max - y_min + 1)
    area_a = (int(a["x_max"]) - int(a["x_min"]) + 1) * (
        int(a["y_max"]) - int(a["y_min"]) + 1
    )
    area_b = (int(b["x_max"]) - int(b["x_min"]) + 1) * (
        int(b["y_max"]) - int(b["y_min"]) + 1
    )
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_box_pairs(
    predicted: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one box matching sorted by descending IoU.

    Returns ``(pred_index, actual_index, iou)`` triples for every matched pair
    whose IoU is at least ``iou_threshold``.
    """

    pairs: list[tuple[float, int, int]] = []
    for pred_index, pred in enumerate(predicted):
        for actual_index, truth in enumerate(actual):
            iou = box_iou(pred, truth)
            if iou >= iou_threshold:
                pairs.append((iou, pred_index, actual_index))
    used_pred: set[int] = set()
    used_actual: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for iou, pred_index, actual_index in sorted(pairs, reverse=True):
        if pred_index not in used_pred and actual_index not in used_actual:
            used_pred.add(pred_index)
            used_actual.add(actual_index)
            matched.append((pred_index, actual_index, iou))
    return matched


def match_boxes(
    predicted: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
    iou_threshold: float,
) -> tuple[int, set[int]]:
    """Return ``(true_positive_count, matched_actual_indices)`` at ``iou_threshold``."""

    pairs = match_box_pairs(predicted, actual, iou_threshold)
    matched_actual = {actual_index for _, actual_index, _ in pairs}
    return len(matched_actual), matched_actual


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute precision, recall, and F1 from TP/FP/FN counts."""

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def deeppcb_group_id(path: Path) -> str:
    """Extract the DeepPCB group folder name (e.g. ``group00041``) from a sample path.

    Falls back to the parent directory name if no ``group*`` component exists.
    """

    for part in Path(path).parts:
        if part.lower().startswith("group"):
            return part
    return Path(path).parent.name


def split_by_group(
    samples: Sequence[T],
    *,
    group_key: Callable[[T], str],
    val_fraction: float = 0.2,
) -> tuple[list[T], list[T]]:
    """Deterministically partition samples into ``(train, validation)`` by group.

    Whole groups are assigned together so no board-design group appears in both
    training and validation. Groups are sorted by name and selected greedily
    from the end until the validation fraction is reached (always leaving at
    least one group in training when >= 2 groups exist). If only 1 group exists,
    falls back to taking the trailing ``val_fraction`` of samples so tiny
    single-group unit-test fixtures still work.
    """

    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    if not samples:
        return [], []
    by_group: dict[str, list[T]] = {}
    for sample in samples:
        by_group.setdefault(group_key(sample), []).append(sample)
    groups = sorted(by_group)
    if len(groups) == 1:
        only = by_group[groups[0]]
        val_count = max(1, int(round(len(only) * val_fraction)))
        if val_count >= len(only):
            val_count = max(0, len(only) - 1)
        return only[:-val_count] if val_count else list(only), only[-val_count:] if val_count else []

    target_val = max(1, int(round(len(samples) * val_fraction)))
    val_groups: set[str] = set()
    val_count = 0
    for group in reversed(groups):
        if len(groups) - len(val_groups) <= 1:
            break
        if val_count >= target_val:
            break
        val_groups.add(group)
        val_count += len(by_group[group])

    train = [s for s in samples if group_key(s) not in val_groups]
    val = [s for s in samples if group_key(s) in val_groups]
    return train, val


def deeppcb_group_overlap(
    trainval_paths: Sequence[Path], test_paths: Sequence[Path]
) -> dict[str, Any]:
    """Quantify DeepPCB group folder overlap between official trainval and test splits."""

    train_groups = sorted({deeppcb_group_id(p) for p in trainval_paths})
    test_groups = sorted({deeppcb_group_id(p) for p in test_paths})
    shared = sorted(set(train_groups) & set(test_groups))
    return {
        "trainval_groups": train_groups,
        "test_groups": test_groups,
        "shared_groups": shared,
        "trainval_group_count": len(train_groups),
        "test_group_count": len(test_groups),
        "shared_group_count": len(shared),
        "all_test_groups_seen_in_trainval": set(test_groups).issubset(set(train_groups)),
    }


def bootstrap_ci(
    per_image_rows: Sequence[T],
    metric_fn: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval by resampling images with replacement."""

    if not per_image_rows:
        raise ValueError("per_image_rows must be non-empty")
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10")
    point = float(metric_fn(per_image_rows))
    n = len(per_image_rows)
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=np.float64)
    for idx in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        sample = [per_image_rows[int(i)] for i in indices]
        estimates[idx] = float(metric_fn(sample))
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    return {
        "point": round(point, 6),
        "ci_low": round(float(low), 6),
        "ci_high": round(float(high), 6),
        "n_resamples": n_resamples,
        "confidence": confidence,
    }


def bootstrap_box_metrics_ci(
    per_image_counts: Sequence[tuple[int, int, int]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap 95% CIs for pooled precision, recall, and F1 over per-image (tp, fp, fn)."""

    arr = np.asarray(per_image_counts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError("per_image_counts must be a non-empty sequence of (tp, fp, fn)")
    n = len(arr)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    sums = arr[indices].sum(axis=1)  # (n_resamples, 3)
    tp, fp, fn = sums[:, 0], sums[:, 1], sums[:, 2]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1 = np.where(prec + rec > 0, 2.0 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)

    tot_tp, tot_fp, tot_fn = arr.sum(axis=0)
    point = precision_recall_f1(int(tot_tp), int(tot_fp), int(tot_fn))
    out: dict[str, dict[str, float]] = {}
    for key, values in (("precision", prec), ("recall", rec), ("f1", f1)):
        lo, hi = np.quantile(values, [0.025, 0.975])
        out[key] = {
            "point": point[key],
            "ci_low": round(float(lo), 6),
            "ci_high": round(float(hi), 6),
        }
    return out
