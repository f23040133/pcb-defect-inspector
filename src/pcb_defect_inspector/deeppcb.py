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
from .protocol import (
    bootstrap_box_metrics_ci,
    deeppcb_group_id,
    deeppcb_group_overlap,
    load_rgb_image,
    match_boxes,
    precision_recall_f1,
    split_by_group,
)
from .provenance import provenance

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


def _load_aligned_pair(
    sample: DeepPCBSample, *, align: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    image = load_rgb_image(sample.test_image)
    template = load_rgb_image(sample.template_image)
    if image.shape != template.shape:
        template = np.asarray(
            Image.fromarray(template).resize(
                (image.shape[1], image.shape[0]), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    if align:
        image, _shift = align_to_reference(image, template)
    return image, template


def sweep_deeppcb_peak_parameters(
    root: Path,
    *,
    limit: int | None = None,
    threshold: float = 0.18,
    align: bool = True,
    val_fraction: float = 0.2,
    peak_thresholds: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95),
    box_sizes: tuple[int, ...] = (32, 48, 64),
    max_boxes: int = 20,
) -> dict[str, Any]:
    """Sweep peak-box parameters on a held-out group-split validation subset of trainval."""

    trainval = discover_deeppcb_samples(root, split="trainval")
    train_samples, val_samples = split_by_group(
        trainval, group_key=lambda s: deeppcb_group_id(s.test_image), val_fraction=val_fraction
    )
    if limit is not None:
        val_samples = val_samples[:limit]
    cached = []
    for sample in val_samples:
        image, template = _load_aligned_pair(sample, align=align)
        result = inspect_against_reference(image, template, threshold=threshold)
        cached.append((sample, result.heatmap))

    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for peak_threshold in peak_thresholds:
        for box_size in box_sizes:
            tp = fp = fn = 0
            for sample, heatmap in cached:
                predicted = peak_boxes(
                    heatmap,
                    peak_threshold=peak_threshold,
                    box_size=box_size,
                    suppression_radius=box_size,
                    max_boxes=max_boxes,
                )
                matched, _ = match_boxes(predicted, sample.boxes, 0.33)
                tp += matched
                fp += len(predicted) - matched
                fn += len(sample.boxes) - matched
            row = {
                "peak_threshold": peak_threshold,
                "box_size": box_size,
                "suppression_radius": box_size,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                **precision_recall_f1(tp, fp, fn),
            }
            rows.append(row)
            if best is None or row["f1"] > best["f1"]:
                best = row
    assert best is not None
    return {
        "benchmark": "DeepPCB peak-parameter validation sweep",
        "dataset": "DeepPCB",
        "split": "trainval (held-out group validation split)",
        "train_groups": sorted({deeppcb_group_id(s.test_image) for s in train_samples}),
        "validation_groups": sorted({deeppcb_group_id(s.test_image) for s in val_samples}),
        "validation_images": len(val_samples),
        "ground_truth_boxes": sum(len(s.boxes) for s in val_samples),
        "selected": best,
        "sweep": rows,
        "provenance": provenance(
            {
                "root": root,
                "limit": limit,
                "threshold": threshold,
                "align": align,
                "val_fraction": val_fraction,
                "peak_thresholds": list(peak_thresholds),
                "box_sizes": list(box_sizes),
                "max_boxes": max_boxes,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
        ),
    }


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
    per_image_counts: dict[float, list[tuple[int, int, int]]] = {0.33: [], 0.5: []}
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # matched, total
    pixel_rows: list[dict[str, float]] = []
    detected_images = 0
    scores: list[float] = []
    started = time.perf_counter()

    for sample in samples:
        image, template = _load_aligned_pair(sample, align=align)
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
            tp, matched = match_boxes(predicted_boxes, sample.boxes, iou_threshold)
            fp_i = len(predicted_boxes) - tp
            fn_i = len(sample.boxes) - tp
            counts[0] += tp
            counts[1] += fp_i
            counts[2] += fn_i
            per_image_counts[iou_threshold].append((tp, fp_i, fn_i))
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
    overlap = None
    if split == "test":
        try:
            tv = discover_deeppcb_samples(root, split="trainval")
            overlap = deeppcb_group_overlap(
                [s.test_image for s in tv], [s.test_image for s in samples]
            )
        except ValueError:
            overlap = None

    return {
        "benchmark": "DeepPCB reference-difference",
        "supervision": "template",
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
                **precision_recall_f1(*counts),
                "bootstrap_95_ci": bootstrap_box_metrics_ci(per_image_counts[iou]),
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
        "group_overlap": overlap,
        "latency_ms_per_image": round(elapsed * 1000 / len(samples), 3),
        "limitations": [
            "DeepPCB is research-use data and is not redistributed with this project.",
            "Many DeepPCB defects were artificially added to real PCB imagery.",
            "The detector is class-agnostic; this is not the official class-aware mAP protocol.",
            "Pixel metrics use filled annotation boxes, not true defect masks.",
            "All benchmark images contain defects, so this run does not estimate normal-board false-positive rate.",
        ],
        "provenance": provenance(
            {
                "root": root,
                "split": split,
                "limit": limit,
                "threshold": threshold,
                "align": align,
                "box_method": box_method,
                "peak_threshold": peak_threshold,
                "box_size": box_size,
                "suppression_radius": suppression_radius,
                "max_boxes": max_boxes,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
            seed=42,
        ),
    }
