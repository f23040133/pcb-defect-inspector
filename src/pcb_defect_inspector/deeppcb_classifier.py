"""Train/evaluate the DeepPCB candidate classifier and filtered detector."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .alignment import align_to_reference
from .classifier import (
    CLASS_NAMES,
    SoftmaxClassifier,
    classifier_report,
    crop_features,
    train_softmax_classifier,
)
from .deeppcb import (
    DeepPCBSample,
    _box_iou,
    _load_image,
    _match_boxes,
    _precision_recall_f1,
    discover_deeppcb_samples,
    peak_boxes,
)
from .detector import inspect_against_reference


def _is_validation(sample: DeepPCBSample) -> bool:
    return int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8], 16) % 5 == 0


def _candidates(sample: DeepPCBSample):
    template = _load_image(sample.template_image)
    image, _shift = align_to_reference(_load_image(sample.test_image), template)
    result = inspect_against_reference(image, template, threshold=0.18)
    return image, template, result, peak_boxes(result.heatmap)


def extract_classifier_data(
    samples: list[DeepPCBSample], *, include_ground_truth: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    for sample in samples:
        image, template, result, predicted = _candidates(sample)
        for box in predicted:
            best_iou, best_index = max(
                ((_box_iou(box, truth), index) for index, truth in enumerate(sample.boxes)),
                default=(0.0, -1),
            )
            label = int(sample.boxes[best_index]["class_id"]) if best_iou >= 0.33 else 0
            features.append(crop_features(image, template, box, result.heatmap))
            labels.append(label)
        if include_ground_truth:
            for truth in sample.boxes:
                cx = (int(truth["x_min"]) + int(truth["x_max"])) // 2
                cy = (int(truth["y_min"]) + int(truth["y_max"])) // 2
                box = {
                    "x_min": max(0, cx - 24),
                    "y_min": max(0, cy - 24),
                    "x_max": min(image.shape[1] - 1, cx + 24),
                    "y_max": min(image.shape[0] - 1, cy + 24),
                }
                features.append(crop_features(image, template, box, result.heatmap))
                labels.append(int(truth["class_id"]))
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=int)


def train_deeppcb_classifier(
    root: Path,
    output: Path,
    *,
    epochs: int = 600,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
) -> dict[str, Any]:
    samples = discover_deeppcb_samples(root, split="trainval")
    train_samples = [sample for sample in samples if not _is_validation(sample)]
    val_samples = [sample for sample in samples if _is_validation(sample)]
    x_train, y_train = extract_classifier_data(train_samples)
    x_val, y_val = extract_classifier_data(val_samples)
    classifier = train_softmax_classifier(
        x_train, y_train, epochs=epochs, learning_rate=learning_rate, l2=l2
    )
    classifier.save(output)

    probs = classifier.predict_proba(x_val)
    defect_score = 1.0 - probs[:, 0]
    threshold_rows = []
    for threshold in (0.3, 0.5, 0.7, 0.9):
        keep = defect_score >= threshold
        threshold_rows.append(
            {
                "threshold": threshold,
                "defect_keep_rate": round(float(keep[y_val > 0].mean()), 6),
                "background_rejection_rate": round(float((~keep[y_val == 0]).mean()), 6),
            }
        )
    return {
        "model": str(output),
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "train_candidates": int(len(y_train)),
        "validation_candidates": int(len(y_val)),
        "train_label_counts": {
            name: int(np.sum(y_train == index)) for index, name in enumerate(CLASS_NAMES)
        },
        "validation": classifier_report(classifier, x_val, y_val),
        "background_filter_thresholds": threshold_rows,
        "note": "Validation images are a deterministic hash split of DeepPCB trainval; "
        "official test images are not used for training or threshold selection.",
    }


def benchmark_deeppcb_classifier(
    root: Path,
    model: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    keep_threshold: float = 0.5,
) -> dict[str, Any]:
    classifier = SoftmaxClassifier.load(model)
    samples = discover_deeppcb_samples(root, split=split, limit=limit)
    totals = {0.33: [0, 0, 0], 0.5: [0, 0, 0]}
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    predicted_class_correct = 0
    matched_total = 0
    kept_boxes = 0
    candidate_boxes = 0
    detected_images = 0
    started = time.perf_counter()

    for sample in samples:
        image, template, result, predicted = _candidates(sample)
        candidate_boxes += len(predicted)
        if predicted:
            features = np.asarray(
                [crop_features(image, template, box, result.heatmap) for box in predicted],
                dtype=np.float32,
            )
            probs = classifier.predict_proba(features)
            defect_scores = 1.0 - probs[:, 0]
            kept = []
            for box, prob, score in zip(predicted, probs, defect_scores, strict=False):
                if score < keep_threshold:
                    continue
                class_id = int(np.argmax(prob[1:]) + 1)
                kept.append(
                    {
                        **box,
                        "class_id": class_id,
                        "class_name": CLASS_NAMES[class_id],
                        "confidence": round(float(score), 6),
                        "class_probability": round(float(prob[class_id]), 6),
                    }
                )
        else:
            kept = []
        kept_boxes += len(kept)
        if kept:
            detected_images += 1

        for iou_threshold, counts in totals.items():
            tp, matched = _match_boxes(kept, sample.boxes, iou_threshold)
            counts[0] += tp
            counts[1] += len(kept) - tp
            counts[2] += len(sample.boxes) - tp
            if iou_threshold == 0.33:
                matched_total += tp
                # Greedy class check for matched pairs.
                pairs = []
                for pred_index, pred in enumerate(kept):
                    for truth_index, truth in enumerate(sample.boxes):
                        iou = _box_iou(pred, truth)
                        if iou >= 0.33:
                            pairs.append((iou, pred_index, truth_index))
                used_pred: set[int] = set()
                used_truth: set[int] = set()
                for _iou, pred_index, truth_index in sorted(pairs, reverse=True):
                    if pred_index in used_pred or truth_index in used_truth:
                        continue
                    used_pred.add(pred_index)
                    used_truth.add(truth_index)
                    if int(kept[pred_index]["class_id"]) == int(
                        sample.boxes[truth_index]["class_id"]
                    ):
                        predicted_class_correct += 1
                for index, truth in enumerate(sample.boxes):
                    class_totals[str(truth["class_name"])][1] += 1
                    if index in matched:
                        class_totals[str(truth["class_name"])][0] += 1

    elapsed = time.perf_counter() - started
    return {
        "benchmark": "DeepPCB reference + defect classifier",
        "split": split,
        "samples": len(samples),
        "ground_truth_boxes": sum(len(sample.boxes) for sample in samples),
        "candidate_boxes_before_filter": candidate_boxes,
        "kept_boxes": kept_boxes,
        "keep_threshold": keep_threshold,
        "image_detection_rate": round(detected_images / len(samples), 6),
        "box_metrics": {
            f"iou_{iou:.2f}": {
                "true_positives": counts[0],
                "false_positives": counts[1],
                "false_negatives": counts[2],
                **_precision_recall_f1(*counts),
            }
            for iou, counts in totals.items()
        },
        "matched_class_accuracy_iou_0.33": round(
            predicted_class_correct / matched_total, 6
        )
        if matched_total
        else None,
        "per_class_recall_iou_0.33": {
            name: {
                "matched": matched,
                "total": total,
                "recall": round(matched / total, 6) if total else 0.0,
            }
            for name, (matched, total) in sorted(class_totals.items())
        },
        "latency_ms_per_image": round(elapsed * 1000 / len(samples), 3),
        "limitations": [
            "Classifier was trained only on DeepPCB trainval candidates and ground-truth-centred crops.",
            "Box metrics remain class-agnostic for comparability with the classical "
            "baseline; matched class accuracy is reported separately.",
            "DeepPCB is research-use data and is not redistributed with this project.",
            "This is not factory performance or official class-aware mAP.",
        ],
    }
