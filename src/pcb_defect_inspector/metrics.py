"""Anomaly-detection metrics with explicit, testable definitions."""

from __future__ import annotations

from collections import deque

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC AUC with average ranks for tied scores."""

    labels = np.asarray(labels).astype(bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != scores.shape or labels.size == 0:
        raise ValueError("labels and scores must be non-empty arrays of equal shape")
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires both positive and negative examples")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts, dtype=np.float64)
    avg_ranks = cum - (counts - 1) / 2.0
    pos_rank_sum = float(avg_ranks[inverse[labels]].sum())
    return float((pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute step-wise average precision."""

    labels = np.asarray(labels).astype(bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != scores.shape or not labels.any():
        raise ValueError("Average precision requires positive examples")
    order = np.argsort(-scores, kind="mergesort")
    ordered_labels = labels[order]
    true_positives = np.cumsum(ordered_labels)
    precision = true_positives / np.arange(1, labels.size + 1)
    return float(precision[ordered_labels].sum() / labels.sum())


def pixel_metrics(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1, and IoU for binary pixel masks."""

    predicted = np.asarray(predicted).astype(bool)
    actual = np.asarray(actual).astype(bool)
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def threshold_sweep(
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Evaluate pooled pixel metrics over a threshold grid."""

    if len(heatmaps) != len(masks) or not heatmaps:
        raise ValueError("heatmaps and masks must be non-empty and aligned")
    thresholds = (
        np.linspace(0.05, 0.95, 19) if thresholds is None else np.asarray(thresholds)
    )
    rows = []
    for threshold in thresholds:
        predicted = np.concatenate([(heat >= threshold).ravel() for heat in heatmaps])
        actual = np.concatenate([(mask > 0).ravel() for mask in masks])
        rows.append(
            {"threshold": float(threshold), **pixel_metrics(predicted, actual)}
        )
    return rows


def best_f1_threshold(
    heatmaps: list[np.ndarray], masks: list[np.ndarray]
) -> dict[str, float]:
    """Return the validation threshold with maximum pooled pixel F1."""

    return max(threshold_sweep(heatmaps, masks), key=lambda row: row["f1"])


def _connected_regions(mask: np.ndarray) -> list[np.ndarray]:
    visited = np.zeros(mask.shape, dtype=bool)
    regions: list[np.ndarray] = []
    height, width = mask.shape
    for start_y, start_x in zip(*np.where(mask & ~visited), strict=False):
        if visited[start_y, start_x]:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        points: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            points.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        regions.append(np.asarray(points, dtype=int))
    return regions


def _fraction_at_or_above(sorted_values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Fraction of ``sorted_values`` that are >= each threshold."""

    if sorted_values.size == 0:
        return np.zeros(len(thresholds), dtype=np.float64)
    below = np.searchsorted(sorted_values, thresholds, side="left")
    return 1.0 - below / sorted_values.size


def pro_curve(
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
    threshold_count: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (FPR, PRO) curve sorted by FPR, including (0, 0) and (1, 1).

    FPR is pooled over every ground-truth-negative pixel of every image, so
    normal images (all-zero masks) contribute false positives. PRO is the mean
    overlap over connected ground-truth regions, each region weighted equally.
    Thresholds are ``threshold_count`` quantiles of the pooled scores.
    """

    if len(heatmaps) != len(masks) or not heatmaps:
        raise ValueError("heatmaps and masks must be non-empty and aligned")
    if threshold_count < 2:
        raise ValueError("threshold_count must be at least 2")
    region_scores: list[np.ndarray] = []
    negative_scores: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    for heatmap, mask in zip(heatmaps, masks, strict=True):
        heat = np.asarray(heatmap, dtype=np.float64)
        binary = np.asarray(mask) > 0
        if heat.shape != binary.shape:
            raise ValueError(f"heatmap shape {heat.shape} differs from mask shape {binary.shape}")
        all_scores.append(heat.ravel())
        negative_scores.append(heat[~binary])
        for points in _connected_regions(binary):
            region_scores.append(np.sort(heat[points[:, 0], points[:, 1]]))
    negatives = np.sort(np.concatenate(negative_scores))
    if not region_scores or negatives.size == 0:
        raise ValueError("AUPRO requires anomalous regions and normal pixels")

    pooled = np.concatenate(all_scores)
    thresholds = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, threshold_count)))
    fpr = _fraction_at_or_above(negatives, thresholds)
    pro = np.mean(
        np.stack([_fraction_at_or_above(scores, thresholds) for scores in region_scores]),
        axis=0,
    )
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    pro = np.concatenate([[0.0], pro, [1.0]])
    order = np.lexsort((pro, fpr))
    return fpr[order], pro[order]


def aupro(
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
    max_fpr: float = 0.3,
    threshold_count: int = 256,
) -> float:
    """Normalised area under the per-region-overlap curve up to ``max_fpr``.

    Follows the MVTec AD convention: integrate PRO against pooled pixel FPR
    from 0 to ``max_fpr`` and divide by ``max_fpr``. The curve is made
    monotone (best PRO reached at or below each FPR) and the PRO value at
    exactly ``max_fpr`` is obtained by linear interpolation between the two
    neighbouring curve points, so no point beyond ``max_fpr`` leaks into the
    area. Random scores give PRO ≈ FPR, so the normalised area is about
    ``max_fpr / 2`` (0.15 for the default ``max_fpr = 0.3``).
    """

    if not 0.0 < max_fpr <= 1.0:
        raise ValueError("max_fpr must be in (0, 1]")
    if threshold_count < 200:
        raise ValueError("Use at least 200 thresholds for a stable AUPRO estimate")
    fpr, pro = pro_curve(heatmaps, masks, threshold_count=threshold_count)
    pro = np.maximum.accumulate(pro)
    # Collapse duplicate FPR values, keeping the best (last) PRO for each.
    unique_fpr, first_index = np.unique(fpr, return_index=True)
    last_index = np.append(first_index[1:] - 1, len(fpr) - 1)
    unique_pro = pro[last_index]
    pro_at_limit = float(np.interp(max_fpr, unique_fpr, unique_pro))
    inside = unique_fpr < max_fpr
    xs = np.append(unique_fpr[inside], max_fpr)
    ys = np.append(unique_pro[inside], pro_at_limit)
    area = float(np.sum(np.diff(xs) * (ys[1:] + ys[:-1]) / 2.0))
    return area / max_fpr
