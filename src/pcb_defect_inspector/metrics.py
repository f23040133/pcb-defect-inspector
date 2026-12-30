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
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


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


def aupro(
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
    max_fpr: float = 0.3,
    threshold_count: int = 64,
) -> float:
    """Approximate area under the per-region overlap curve.

    PRO is averaged equally over connected ground-truth regions. The curve is
    integrated against pooled false-positive rate up to ``max_fpr`` and
    normalised to [0, 1]. This implementation is intended for transparent
    project benchmarking; the exact protocol is documented with results.
    """

    if len(heatmaps) != len(masks) or not heatmaps:
        raise ValueError("heatmaps and masks must be non-empty and aligned")
    regions: list[tuple[int, np.ndarray]] = []
    negative_scores: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    for index, (heatmap, mask) in enumerate(zip(heatmaps, masks, strict=False)):
        binary = np.asarray(mask) > 0
        all_scores.append(np.asarray(heatmap, dtype=np.float32).ravel())
        negative_scores.append(np.asarray(heatmap, dtype=np.float32)[~binary])
        for points in _connected_regions(binary):
            regions.append((index, points))
    if not regions or not any(scores.size for scores in negative_scores):
        raise ValueError("AUPRO requires anomalous regions and normal pixels")

    pooled = np.concatenate(all_scores)
    thresholds = np.unique(
        np.quantile(pooled, np.linspace(0, 1, threshold_count + 2)[1:-1])
    )[::-1]
    negatives = np.concatenate(negative_scores)
    curve: list[tuple[float, float]] = [(0.0, 0.0)]
    for threshold in thresholds:
        fpr = float(np.mean(negatives >= threshold))
        overlaps = []
        for index, points in regions:
            values = np.asarray(heatmaps[index])[points[:, 0], points[:, 1]]
            overlaps.append(float(np.mean(values >= threshold)))
        curve.append((fpr, float(np.mean(overlaps))))
    curve.append((1.0, 1.0))
    curve.sort()
    # Keep the best PRO observed at each FPR and integrate to max_fpr.
    xs: list[float] = []
    ys: list[float] = []
    best = 0.0
    for x, y in curve:
        best = max(best, y)
        if x <= max_fpr:
            xs.append(x)
            ys.append(best)
    if not xs or xs[-1] < max_fpr:
        xs.append(max_fpr)
        ys.append(best)
    area = float(np.sum((np.asarray(xs[1:]) - np.asarray(xs[:-1])) * (np.asarray(ys[1:]) + np.asarray(ys[:-1])) / 2))
    return area / max_fpr
