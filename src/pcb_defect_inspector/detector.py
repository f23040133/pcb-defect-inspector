"""Classical anomaly-detection baselines.

The first baseline is deliberately transparent: compare a board with an
aligned normal reference, smooth the colour difference, and localize regions
above a threshold. Later milestones will compare this with feature-memory and
prototype-based deep-learning methods.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InspectionResult:
    """Result of inspecting one board image."""

    score: float
    verdict: str
    heatmap: np.ndarray
    boxes: list[dict[str, int | float]]
    threshold: float

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(float(self.score), 6),
            "verdict": self.verdict,
            "threshold": self.threshold,
            "boxes": self.boxes,
            "heatmap_shape": list(self.heatmap.shape),
        }


def _as_rgb_float(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("Expected an HxW or HxWx3 image array")
    return array[..., :3].astype(np.float32) / 255.0


def _box_blur(values: np.ndarray, radius: int = 2) -> np.ndarray:
    """Small separable box blur implemented with cumulative sums."""

    if radius <= 0:
        return values.copy()

    def blur_axis(array: np.ndarray, axis: int) -> np.ndarray:
        pad_width = [(0, 0)] * array.ndim
        pad_width[axis] = (radius, radius)
        padded = np.pad(array, pad_width, mode="edge")
        cumulative = np.cumsum(padded, axis=axis, dtype=np.float32)
        cumulative = np.pad(
            cumulative,
            [(1, 0) if i == axis else (0, 0) for i in range(array.ndim)],
            mode="constant",
        )
        window = 2 * radius + 1
        upper = [slice(None)] * array.ndim
        lower = [slice(None)] * array.ndim
        upper[axis] = slice(window, window + array.shape[axis])
        lower[axis] = slice(0, array.shape[axis])
        return (cumulative[tuple(upper)] - cumulative[tuple(lower)]) / window

    return blur_axis(blur_axis(values, axis=0), axis=1)


def connected_boxes(
    binary: np.ndarray,
    heatmap: np.ndarray,
    min_area: int = 40,
    max_boxes: int = 12,
    max_components: int = 2000,
    max_foreground_pixels: int = 1_000_000,
) -> list[dict[str, int | float]]:
    """Extract bounding boxes from a binary anomaly map.

    Uses ``scipy.ndimage.label`` when available for fast C-level 4-connected
    labelling, with a NumPy run-length / union-find fallback so large images
    never stall in a per-pixel Python BFS loop. Caps extreme foreground counts
    (e.g. completely mismatched images) to keep API latency bounded.
    """

    mask = np.asarray(binary, dtype=bool)
    heat = np.asarray(heatmap, dtype=np.float32)
    fg_count = int(np.count_nonzero(mask))
    if fg_count < min_area:
        return []
    if fg_count > max_foreground_pixels:
        ys, xs = np.where(mask)
        return [
            {
                "x_min": int(xs.min()),
                "y_min": int(ys.min()),
                "x_max": int(xs.max()),
                "y_max": int(ys.max()),
                "area": fg_count,
                "peak_score": round(float(heat[mask].max()), 6),
            }
        ]

    labels, num_features = _label_4connected(mask)
    if num_features == 0:
        return []

    flat_labels = labels.ravel()
    counts = np.bincount(flat_labels, minlength=num_features + 1)
    keep_ids = np.flatnonzero(counts[1:] >= min_area) + 1
    if keep_ids.size == 0:
        return []
    if keep_ids.size > max_components:
        # Keep the largest components up to max_components.
        top_idx = np.argpartition(counts[keep_ids], -max_components)[-max_components:]
        keep_ids = keep_ids[top_idx]

    # Compute bounding boxes and peak scores in a single pass over foreground pixels.
    ys, xs = np.nonzero(labels)
    lbls = labels[ys, xs]
    vals = heat[ys, xs]

    keep_mask = np.zeros(num_features + 1, dtype=bool)
    keep_mask[keep_ids] = True
    sel = keep_mask[lbls]
    ys, xs, lbls, vals = ys[sel], xs[sel], lbls[sel], vals[sel]

    # Remap kept label IDs to 0..K-1 for fast np.minimum.at / np.maximum.at.
    remap = np.full(num_features + 1, -1, dtype=np.int32)
    remap[keep_ids] = np.arange(keep_ids.size, dtype=np.int32)
    idx = remap[lbls]

    k = keep_ids.size
    height, width = mask.shape
    min_x = np.full(k, width, dtype=np.int32)
    max_x = np.full(k, -1, dtype=np.int32)
    min_y = np.full(k, height, dtype=np.int32)
    max_y = np.full(k, -1, dtype=np.int32)
    peaks = np.full(k, -np.inf, dtype=np.float32)

    np.minimum.at(min_x, idx, xs)
    np.maximum.at(max_x, idx, xs)
    np.minimum.at(min_y, idx, ys)
    np.maximum.at(max_y, idx, ys)
    np.maximum.at(peaks, idx, vals)
    areas = counts[keep_ids]

    boxes: list[dict[str, int | float]] = [
        {
            "x_min": int(min_x[i]),
            "y_min": int(min_y[i]),
            "x_max": int(max_x[i]),
            "y_max": int(max_y[i]),
            "area": int(areas[i]),
            "peak_score": round(float(peaks[i]), 6),
        }
        for i in range(k)
    ]
    boxes.sort(key=lambda box: float(box["peak_score"]), reverse=True)
    return boxes[:max_boxes]


def _label_4connected(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labelling using scipy if available, else row-run union-find."""

    try:
        from scipy.ndimage import label as scipy_label  # type: ignore[import-untyped]

        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labelled, count = scipy_label(mask, structure=structure)
        return np.asarray(labelled, dtype=np.int32), int(count)
    except ImportError:
        pass

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent: list[int] = [0]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for y in range(height):
        row = mask[y]
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        prev_row = labels[y - 1] if y > 0 else None
        for s, e in zip(starts, ends, strict=True):
            lbl = len(parent)
            parent.append(lbl)
            labels[y, s:e] = lbl
            if prev_row is not None:
                above = prev_row[s:e]
                nz = above[above > 0]
                if nz.size:
                    for neighbor in np.unique(nz):
                        union(lbl, int(neighbor))

    if len(parent) == 1:
        return labels, 0
    mapping = np.zeros(len(parent), dtype=np.int32)
    next_id = 0
    for i in range(1, len(parent)):
        root = find(i)
        if mapping[root] == 0:
            next_id += 1
            mapping[root] = next_id
        mapping[i] = mapping[root]
    return mapping[labels], next_id


def topk_score(heatmap: np.ndarray, k: int = 256) -> float:
    flat = heatmap.ravel()
    count = min(k, flat.size)
    strongest = np.partition(flat, flat.size - count)[-count:]
    return float(np.mean(strongest))


def inspect_against_reference(
    image: np.ndarray,
    reference: np.ndarray,
    threshold: float = 0.18,
) -> InspectionResult:
    """Inspect a board against an aligned normal reference.

    The score is the mean of the 256 strongest pixels in the smoothed
    colour-difference map. This is more stable than a single-pixel maximum
    while remaining sensitive to defects covering far less than 0.5% of a
    board, where a fixed percentile can miss the defect entirely.
    """

    inspected = _as_rgb_float(image)
    expected = _as_rgb_float(reference)
    if inspected.shape != expected.shape:
        raise ValueError(
            f"Image and reference shapes differ: {inspected.shape} vs {expected.shape}"
        )

    difference = np.sqrt(np.mean((inspected - expected) ** 2, axis=2))
    heatmap = np.clip(_box_blur(difference, radius=2) * 1.8, 0, 1)
    score = topk_score(heatmap)
    boxes = connected_boxes(heatmap >= threshold, heatmap)
    verdict = "defect" if boxes and score >= threshold else "normal"
    return InspectionResult(
        score=score,
        verdict=verdict,
        heatmap=heatmap.astype(np.float32),
        boxes=boxes,
        threshold=threshold,
    )


def inspect_image(image: np.ndarray, threshold: float = 0.42) -> InspectionResult:
    """Single-image local-contrast baseline.

    This is a weak exploratory baseline for images without a reference. It is
    useful for visualization, but the reference-based method is the current
    benchmark because normal PCB components also create strong local contrast.
    """

    rgb = _as_rgb_float(image)
    luminance = rgb.mean(axis=2)
    local_mean = _box_blur(luminance, radius=7)
    heatmap = np.clip(np.abs(luminance - local_mean) * 3.2, 0, 1)
    score = topk_score(heatmap)
    boxes = connected_boxes(heatmap >= threshold, heatmap, min_area=80)
    verdict = "review" if boxes and score >= threshold else "normal"
    return InspectionResult(
        score=score,
        verdict=verdict,
        heatmap=heatmap.astype(np.float32),
        boxes=boxes,
        threshold=threshold,
    )


# Backwards-compatible private aliases for early project code.
_connected_boxes = connected_boxes
_topk_score = topk_score
