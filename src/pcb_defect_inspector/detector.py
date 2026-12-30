"""Classical anomaly-detection baselines.

The first baseline is deliberately transparent: compare a board with an
aligned normal reference, smooth the colour difference, and localize regions
above a threshold. Later milestones will compare this with feature-memory and
prototype-based deep-learning methods.
"""

from __future__ import annotations

from collections import deque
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
) -> list[dict[str, int | float]]:
    """Extract bounding boxes from a binary anomaly map."""

    visited = np.zeros(binary.shape, dtype=bool)
    boxes: list[dict[str, int | float]] = []
    height, width = binary.shape

    for start_y, start_x in zip(*np.where(binary & ~visited), strict=False):
        if visited[start_y, start_x]:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        min_x = max_x = int(start_x)
        min_y = max_y = int(start_y)
        area = 0
        peak = 0.0

        while queue:
            y, x = queue.popleft()
            area += 1
            peak = max(peak, float(heatmap[y, x]))
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and binary[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        if area >= min_area:
            boxes.append(
                {
                    "x_min": min_x,
                    "y_min": min_y,
                    "x_max": max_x,
                    "y_max": max_y,
                    "area": area,
                    "peak_score": round(peak, 6),
                }
            )

    boxes.sort(key=lambda box: float(box["peak_score"]), reverse=True)
    return boxes[:max_boxes]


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
