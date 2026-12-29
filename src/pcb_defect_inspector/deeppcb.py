"""DeepPCB dataset loader and reference-detector benchmark.

DeepPCB is distributed for research use. This module only reads a local copy
supplied by the user; the dataset itself is not bundled with this project.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .alignment import align_to_reference
from .detector import inspect_against_reference
from .metrics import pixel_metrics

DEEPPCB_CLASSES = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",
    6: "pin-hole",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class DeepPCBSample:
    sample_id: str
    test_image: Path
    template_image: Path
    annotation: Path
    boxes: tuple[dict[str, int | str], ...]


def parse_deeppcb_annotation(path: Path) -> tuple[dict[str, int | str], ...]:
    """Parse comma- or whitespace-separated DeepPCB box annotations."""

    boxes: list[dict[str, int | str]] = []
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = [part for part in re.split(r"[\s,]+", line) if part]
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected x1,y1,x2,y2,type")
        try:
            x_min, y_min, x_max, y_max, class_id = (int(float(part)) for part in parts)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: non-numeric annotation") from exc
        if class_id not in DEEPPCB_CLASSES:
            raise ValueError(f"{path}:{line_number}: unknown DeepPCB class {class_id}")
        boxes.append(
            {
                "x_min": min(x_min, x_max),
                "y_min": min(y_min, y_max),
                "x_max": max(x_min, x_max),
                "y_max": max(y_min, y_max),
                "class_id": class_id,
                "class_name": DEEPPCB_CLASSES[class_id],
            }
        )
    return tuple(boxes)


def _dataset_root(root: Path) -> Path:
    root = Path(root)
    if (root / "PCBData").is_dir():
        return root / "PCBData"
    return root


def _split_tokens(root: Path, split: str) -> set[str] | None:
    names = {
        "train": ("trainval.txt", "train.txt"),
        "trainval": ("trainval.txt", "train.txt"),
        "test": ("test.txt",),
        "all": (),
    }
    if split not in names:
        raise ValueError("split must be train, trainval, test, or all")
    if split == "all":
        return None
    for name in names[split]:
        path = root / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            return {token.strip().replace("\\", "/") for token in re.split(r"\s+", text) if token}
    return None


def _matches_split(sample_id: str, test_image: Path, root: Path, tokens: set[str] | None) -> bool:
    if tokens is None:
        return True
    relative = test_image.relative_to(root).as_posix()
    candidates = {
        sample_id,
        test_image.name,
        test_image.stem,
        relative,
        relative.replace("_test.jpg", ".jpg"),
        relative.replace("_test.jpeg", ".jpeg"),
        relative.replace("_test.png", ".png"),
        relative.removesuffix("_test.jpg"),
        relative.removesuffix("_test.jpeg"),
        relative.removesuffix("_test.png"),
    }
    return bool(candidates & tokens) or any(
        token.endswith("/" + sample_id) or token.endswith("/" + test_image.name)
        for token in tokens
    )


def discover_deeppcb_samples(
    root: Path, *, split: str = "test", limit: int | None = None
) -> list[DeepPCBSample]:
    """Discover aligned DeepPCB test/template/annotation triples."""

    data_root = _dataset_root(Path(root))
    if not data_root.is_dir():
        raise ValueError(f"DeepPCB directory does not exist: {root}")
    tokens = _split_tokens(data_root, split)
    samples: list[DeepPCBSample] = []

    test_images = sorted(
        path
        for path in data_root.rglob("*_test.*")
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    for test_image in test_images:
        sample_id = test_image.stem.removesuffix("_test")
        if not _matches_split(sample_id, test_image, data_root, tokens):
            continue
        template_image = test_image.with_name(f"{sample_id}_temp{test_image.suffix}")
        if not template_image.is_file():
            alternatives = [
                test_image.with_name(f"{sample_id}_temp{suffix}")
                for suffix in IMAGE_SUFFIXES
            ]
            template_image = next((path for path in alternatives if path.is_file()), template_image)
        annotation_candidates = [
            test_image.with_name(f"{sample_id}.txt"),
            test_image.parent.parent / f"{test_image.parent.name}_not" / f"{sample_id}.txt",
        ]
        annotation = next(
            (path for path in annotation_candidates if path.is_file()),
            annotation_candidates[0],
        )
        if not template_image.is_file() or not annotation.is_file():
            continue
        samples.append(
            DeepPCBSample(
                sample_id=sample_id,
                test_image=test_image,
                template_image=template_image,
                annotation=annotation,
                boxes=parse_deeppcb_annotation(annotation),
            )
        )
        if limit is not None and len(samples) >= limit:
            break

    if not samples:
        raise ValueError(
            f"No complete DeepPCB samples found for split={split!r} under {data_root}"
        )
    return samples


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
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


def _match_boxes(
    predicted: list[dict[str, Any]],
    actual: tuple[dict[str, int | str], ...],
    iou_threshold: float,
) -> tuple[int, set[int]]:
    pairs = []
    for pred_index, pred in enumerate(predicted):
        for actual_index, truth in enumerate(actual):
            iou = _box_iou(pred, truth)
            if iou >= iou_threshold:
                pairs.append((iou, pred_index, actual_index))
    used_pred: set[int] = set()
    used_actual: set[int] = set()
    for _, pred_index, actual_index in sorted(pairs, reverse=True):
        if pred_index not in used_pred and actual_index not in used_actual:
            used_pred.add(pred_index)
            used_actual.add(actual_index)
    return len(used_actual), used_actual


def _precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def peak_boxes(
    heatmap: np.ndarray,
    *,
    peak_threshold: float = 0.95,
    box_size: int = 48,
    suppression_radius: int = 48,
    max_boxes: int = 20,
) -> list[dict[str, int | float]]:
    """Extract fixed-size boxes around separated heatmap peaks.

    Connected components on binarised DeepPCB images often merge long trace
    edges into oversized boxes. Peak extraction with spatial suppression is a
    transparent classical alternative; its parameters were selected on the
    trainval split, not the test split.
    """

    original = np.asarray(heatmap, dtype=np.float32)
    # Rank peaks by local mean so a flat saturated defect plateau selects a
    # central point rather than its first corner pixel.
    radius = max(4, box_size // 4)
    padded = np.pad(original, radius, mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")
    window = 2 * radius + 1
    local_sum = (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )
    work = (local_sum / (window * window)).astype(np.float32)
    boxes: list[dict[str, int | float]] = []
    half = box_size // 2
    attempts = 0
    while len(boxes) < max_boxes and attempts < max_boxes * 50:
        attempts += 1
        y, x = np.unravel_index(int(np.argmax(work)), work.shape)
        if float(work[y, x]) <= 0:
            break
        peak = float(original[y, x])
        if peak < peak_threshold:
            work[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = 0
            continue
        boxes.append(
            {
                "x_min": max(0, int(x) - half),
                "y_min": max(0, int(y) - half),
                "x_max": min(work.shape[1] - 1, int(x) + half),
                "y_max": min(work.shape[0] - 1, int(y) + half),
                "peak_score": round(peak, 6),
            }
        )
        work[
            max(0, y - suppression_radius) : y + suppression_radius + 1,
            max(0, x - suppression_radius) : x + suppression_radius + 1,
        ] = 0
    return boxes


def benchmark_deeppcb(
    root: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    threshold: float = 0.18,
    align: bool = True,
    box_method: str = "peak",
    peak_threshold: float = 0.95,
    box_size: int = 48,
    suppression_radius: int = 48,
    max_boxes: int = 20,
) -> dict[str, Any]:
    """Benchmark the reference detector on a local DeepPCB copy.

    The detector is class-agnostic, so box matching is class-agnostic. Pixel
    metrics use filled ground-truth boxes as a proxy because DeepPCB provides
    boxes, not pixel masks.
    """

    samples = discover_deeppcb_samples(root, split=split, limit=limit)
    totals = {0.33: [0, 0, 0], 0.5: [0, 0, 0]}  # tp, fp, fn
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # matched, total
    pixel_rows: list[dict[str, float]] = []
    detected_images = 0
    scores: list[float] = []
    started = time.perf_counter()

    for sample in samples:
        image = _load_image(sample.test_image)
        template = _load_image(sample.template_image)
        if image.shape != template.shape:
            template = np.asarray(
                Image.fromarray(template).resize(
                    (image.shape[1], image.shape[0]), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
        if align:
            image, _shift = align_to_reference(image, template)
        result = inspect_against_reference(image, template, threshold=threshold)
        if box_method == "peak":
            predicted_boxes = peak_boxes(
                result.heatmap,
                peak_threshold=peak_threshold,
                box_size=box_size,
                suppression_radius=suppression_radius,
                max_boxes=max_boxes,
            )
        elif box_method == "connected":
            predicted_boxes = result.boxes
        else:
            raise ValueError("box_method must be 'peak' or 'connected'")
        scores.append(result.score)
        if predicted_boxes and result.score >= threshold:
            detected_images += 1

        for iou_threshold, counts in totals.items():
            tp, matched = _match_boxes(predicted_boxes, sample.boxes, iou_threshold)
            counts[0] += tp
            counts[1] += len(predicted_boxes) - tp
            counts[2] += len(sample.boxes) - tp
            if iou_threshold == 0.33:
                for index, truth in enumerate(sample.boxes):
                    class_totals[str(truth["class_name"])][1] += 1
                    if index in matched:
                        class_totals[str(truth["class_name"])][0] += 1

        box_mask = np.zeros(image.shape[:2], dtype=bool)
        for truth in sample.boxes:
            x_min = max(0, int(truth["x_min"]))
            y_min = max(0, int(truth["y_min"]))
            x_max = min(image.shape[1] - 1, int(truth["x_max"]))
            y_max = min(image.shape[0] - 1, int(truth["y_max"]))
            box_mask[y_min : y_max + 1, x_min : x_max + 1] = True
        pixel_rows.append(pixel_metrics(result.heatmap >= threshold, box_mask))

    elapsed = time.perf_counter() - started
    return {
        "benchmark": "DeepPCB reference-difference",
        "dataset": "DeepPCB",
        "split": split,
        "samples": len(samples),
        "ground_truth_boxes": sum(len(sample.boxes) for sample in samples),
        "threshold": threshold,
        "alignment": align,
        "box_method": box_method,
        "peak_threshold": peak_threshold if box_method == "peak" else None,
        "box_size": box_size if box_method == "peak" else None,
        "suppression_radius": suppression_radius if box_method == "peak" else None,
        "max_boxes": max_boxes if box_method == "peak" else None,
        "image_detection_rate": round(detected_images / len(samples), 6),
        "mean_score": round(float(np.mean(scores)), 6),
        "box_metrics": {
            f"iou_{iou:.2f}": {
                "true_positives": counts[0],
                "false_positives": counts[1],
                "false_negatives": counts[2],
                **_precision_recall_f1(*counts),
            }
            for iou, counts in totals.items()
        },
        "per_class_recall_iou_0.33": {
            name: {
                "matched": matched,
                "total": total,
                "recall": round(matched / total, 6) if total else 0.0,
            }
            for name, (matched, total) in sorted(class_totals.items())
        },
        "box_mask_pixel_metrics": {
            metric: round(float(np.mean([row[metric] for row in pixel_rows])), 6)
            for metric in ("precision", "recall", "f1", "iou")
        },
        "latency_ms_per_image": round(elapsed * 1000 / len(samples), 3),
        "limitations": [
            "DeepPCB is research-use data and is not redistributed with this project.",
            "Many DeepPCB defects were artificially added to real PCB imagery.",
            "The detector is class-agnostic; this is not the official class-aware mAP protocol.",
            "Pixel metrics use filled annotation boxes, not true defect masks.",
            "All benchmark images contain defects, so this run does not estimate normal-board false-positive rate.",
        ],
    }
