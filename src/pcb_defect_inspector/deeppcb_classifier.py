"""Train/evaluate the DeepPCB candidate classifier, threshold sweep, and official export."""

from __future__ import annotations

import time
import zipfile
from collections import defaultdict
from collections.abc import Sequence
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
from .deeppcb import DEEPPCB_CLASSES, DeepPCBSample, discover_deeppcb_samples, peak_boxes
from .detector import inspect_against_reference
from .protocol import (
    bootstrap_box_metrics_ci,
    bootstrap_ci,
    box_iou,
    deeppcb_group_id,
    deeppcb_group_overlap,
    load_rgb_image,
    match_box_pairs,
    match_boxes,
    precision_recall_f1,
    split_by_group,
)
from .provenance import provenance

DEFAULT_KEEP_SWEEP = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
)


def _candidates(sample: DeepPCBSample):
    template = load_rgb_image(sample.template_image)
    image, _shift = align_to_reference(load_rgb_image(sample.test_image), template)
    result = inspect_against_reference(image, template, threshold=0.18)
    return image, template, result, peak_boxes(result.heatmap)


def extract_classifier_data(
    samples: list[DeepPCBSample],
    *,
    include_ground_truth: bool = True,
    only_ground_truth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract crop features and labels from DeepPCB samples.

    Validation must set ``include_ground_truth=False`` so ground-truth-centred
    oracle crops never inflate validation metrics.
    """

    features: list[np.ndarray] = []
    labels: list[int] = []
    for sample in samples:
        image, template, result, predicted = _candidates(sample)
        if not only_ground_truth:
            for box in predicted:
                best_iou, best_index = max(
                    ((box_iou(box, truth), index) for index, truth in enumerate(sample.boxes)),
                    default=(0.0, -1),
                )
                label = int(sample.boxes[best_index]["class_id"]) if best_iou >= 0.33 else 0
                features.append(crop_features(image, template, box, result.heatmap))
                labels.append(label)
        if include_ground_truth or only_ground_truth:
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
    seed: int = 42,
    val_fraction: float = 0.2,
    keep_thresholds: tuple[float, ...] = DEFAULT_KEEP_SWEEP,
) -> dict[str, Any]:
    """Train classifier on DeepPCB trainval, sweep keep threshold on group-split val, save .npz."""

    samples = discover_deeppcb_samples(root, split="trainval")
    train_samples, val_samples = split_by_group(
        samples, group_key=lambda s: deeppcb_group_id(s.test_image), val_fraction=val_fraction
    )
    train_groups = sorted({deeppcb_group_id(s.test_image) for s in train_samples})
    val_groups = sorted({deeppcb_group_id(s.test_image) for s in val_samples})

    x_train, y_train = extract_classifier_data(train_samples, include_ground_truth=True)
    classifier = train_softmax_classifier(
        x_train, y_train, epochs=epochs, learning_rate=learning_rate, l2=l2, seed=seed
    )

    # Validation strictly uses detector-proposed candidates (no GT-centred oracle crops).
    val_cached: list[tuple[DeepPCBSample, list[dict[str, Any]], np.ndarray]] = []
    val_features: list[np.ndarray] = []
    val_labels: list[int] = []
    oracle_features: list[np.ndarray] = []
    oracle_labels: list[int] = []
    unfiltered_tp = unfiltered_fp = unfiltered_fn = 0

    for sample in val_samples:
        image, template, result, predicted = _candidates(sample)
        tp0, _ = match_boxes(predicted, sample.boxes, 0.33)
        unfiltered_tp += tp0
        unfiltered_fp += len(predicted) - tp0
        unfiltered_fn += len(sample.boxes) - tp0

        if predicted:
            feats = np.asarray(
                [crop_features(image, template, box, result.heatmap) for box in predicted],
                dtype=np.float32,
            )
            probs = classifier.predict_proba(feats)
            for box, feat in zip(predicted, feats, strict=True):
                best_iou, best_index = max(
                    ((box_iou(box, truth), index) for index, truth in enumerate(sample.boxes)),
                    default=(0.0, -1),
                )
                label = int(sample.boxes[best_index]["class_id"]) if best_iou >= 0.33 else 0
                val_features.append(feat)
                val_labels.append(label)
        else:
            probs = np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
        val_cached.append((sample, predicted, probs))

        # Report GT-centred oracle crops separately for diagnostics only.
        for truth in sample.boxes:
            cx = (int(truth["x_min"]) + int(truth["x_max"])) // 2
            cy = (int(truth["y_min"]) + int(truth["y_max"])) // 2
            box = {
                "x_min": max(0, cx - 24),
                "y_min": max(0, cy - 24),
                "x_max": min(image.shape[1] - 1, cx + 24),
                "y_max": min(image.shape[0] - 1, cy + 24),
            }
            oracle_features.append(crop_features(image, template, box, result.heatmap))
            oracle_labels.append(int(truth["class_id"]))

    x_val = np.asarray(val_features, dtype=np.float32)
    y_val = np.asarray(val_labels, dtype=int)
    x_oracle = np.asarray(oracle_features, dtype=np.float32)
    y_oracle = np.asarray(oracle_labels, dtype=int)

    # Validation box-F1 sweep over keep thresholds at IoU 0.33.
    box_sweep: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    for threshold in keep_thresholds:
        tp = fp = fn = kept_total = 0
        for sample, predicted, probs in val_cached:
            if len(predicted):
                defect_scores = 1.0 - probs[:, 0]
                kept = [
                    box
                    for box, score in zip(predicted, defect_scores, strict=True)
                    if float(score) >= threshold
                ]
            else:
                kept = []
            kept_total += len(kept)
            matched, _ = match_boxes(kept, sample.boxes, 0.33)
            tp += matched
            fp += len(kept) - matched
            fn += len(sample.boxes) - matched
        row = {
            "keep_threshold": threshold,
            "kept_boxes": kept_total,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            **precision_recall_f1(tp, fp, fn),
        }
        box_sweep.append(row)
        if best_row is None or row["f1"] > best_row["f1"]:
            best_row = row

    assert best_row is not None
    classifier.keep_threshold = float(best_row["keep_threshold"])
    classifier.save(output)

    val_probs = classifier.predict_proba(x_val) if len(x_val) else np.zeros((0, len(CLASS_NAMES)))
    defect_score = 1.0 - val_probs[:, 0] if len(x_val) else np.zeros((0,))
    threshold_rows = []
    for threshold in (0.3, 0.5, 0.7, 0.9):
        keep = defect_score >= threshold
        defect_rate = float(keep[y_val > 0].mean()) if np.any(y_val > 0) else 0.0
        bg_rate = float((~keep[y_val == 0]).mean()) if np.any(y_val == 0) else 0.0
        threshold_rows.append(
            {
                "threshold": threshold,
                "defect_keep_rate": round(defect_rate, 6),
                "background_rejection_rate": round(bg_rate, 6),
            }
        )

    return {
        "model": str(output),
        "split_strategy": "DeepPCB group folder split (disjoint train/validation groups)",
        "train_groups": train_groups,
        "validation_groups": val_groups,
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "train_candidates": int(len(y_train)),
        "train_includes_gt_crops": True,
        "validation_candidates": int(len(y_val)),
        "validation_includes_gt_crops": False,
        "train_label_counts": {
            name: int(np.sum(y_train == index)) for index, name in enumerate(CLASS_NAMES)
        },
        "validation": (
            classifier_report(classifier, x_val, y_val)
            if len(x_val)
            else {"samples": 0, "accuracy": 0.0, "per_class": {}}
        ),
        "validation_oracle_gt_crops": (
            classifier_report(classifier, x_oracle, y_oracle)
            if len(x_oracle)
            else {"samples": 0, "accuracy": 0.0, "per_class": {}}
        ),
        "validation_unfiltered_box_iou_0.33": {
            "true_positives": unfiltered_tp,
            "false_positives": unfiltered_fp,
            "false_negatives": unfiltered_fn,
            **precision_recall_f1(unfiltered_tp, unfiltered_fp, unfiltered_fn),
        },
        "validation_box_f1_sweep_iou_0.33": box_sweep,
        "selected_keep_threshold": classifier.keep_threshold,
        "selected_validation_box_iou_0.33": best_row,
        "background_filter_thresholds": threshold_rows,
        "note": (
            "Validation uses a disjoint DeepPCB group-folder split of trainval and "
            "excludes ground-truth-centred oracle crops (reported separately). "
            "Official test images are not used for training or threshold selection."
        ),
        "provenance": provenance(
            {
                "root": root,
                "output": output,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "l2": l2,
                "val_fraction": val_fraction,
                "keep_thresholds": list(keep_thresholds),
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
            seed=seed,
        ),
    }


def _compute_ap_official(
    confidences: list[float], matches: list[bool], num_gt: int
) -> float:
    """Exact AP formula from DeepPCB's evaluation/script.py (compute_ap)."""

    if not confidences or num_gt <= 0:
        return 0.0
    conf_arr = np.asarray(confidences, dtype=np.float64)
    match_arr = np.asarray(matches, dtype=bool)
    order = np.argsort(-conf_arr, kind="mergesort")
    ordered_matches = match_arr[order]
    correct = 0
    ap = 0.0
    for idx, is_match in enumerate(ordered_matches):
        if is_match:
            correct += 1
            ap += float(correct) / float(idx + 1)
    return ap / float(num_gt)


def evaluate_deeppcb_class_aware(
    samples: list[DeepPCBSample],
    predictions_by_sample: dict[str, list[dict[str, Any]]],
    *,
    iou_threshold: float = 0.33,
) -> dict[str, Any]:
    """Class-aware DeepPCB evaluation matching official evaluation/script.py rules.

    Computes both:
    * Official script.py global class-aware precision, recall, F-score (hmean),
      and global AP (matching IoU > iou_threshold and exact class_id match); and
    * Standard 6-class mAP (mean of per-class AP across the six DeepPCB defect
      classes) and per-class precision/recall/F1/AP, with image-level bootstrap
      95% CIs.
    """

    global_conf: list[float] = []
    global_match: list[bool] = []
    per_class_conf: dict[int, list[float]] = {cid: [] for cid in DEEPPCB_CLASSES}
    per_class_match: dict[int, list[bool]] = {cid: [] for cid in DEEPPCB_CLASSES}
    per_class_gt: dict[int, int] = {cid: 0 for cid in DEEPPCB_CLASSES}
    per_class_det: dict[int, int] = {cid: 0 for cid in DEEPPCB_CLASSES}
    per_class_tp: dict[int, int] = {cid: 0 for cid in DEEPPCB_CLASSES}
    per_image_counts: list[tuple[int, int, int]] = []

    total_gt = 0
    total_det = 0
    total_correct = 0

    for sample in samples:
        preds = predictions_by_sample.get(sample.sample_id, [])
        gt_boxes = sample.boxes
        total_gt += len(gt_boxes)
        total_det += len(preds)
        for truth in gt_boxes:
            per_class_gt[int(truth["class_id"])] += 1
        for pred in preds:
            per_class_det[int(pred["class_id"])] += 1

        # Match rules from data/DeepPCB/evaluation/script.py:
        # iterate gtNum then detNum; first unused pair with IoU > iou_threshold
        # claims both boxes, and counts as correct iff class_id matches.
        gt_used = [False] * len(gt_boxes)
        det_used = [False] * len(preds)
        det_correct_set: set[int] = set()
        img_correct = 0
        for gt_idx, truth in enumerate(gt_boxes):
            for det_idx, pred in enumerate(preds):
                if gt_used[gt_idx] or det_used[det_idx]:
                    continue
                if box_iou(pred, truth) > iou_threshold:
                    gt_used[gt_idx] = True
                    det_used[det_idx] = True
                    if int(pred["class_id"]) == int(truth["class_id"]):
                        det_correct_set.add(det_idx)
                        img_correct += 1
                        per_class_tp[int(truth["class_id"])] += 1
                    break

        total_correct += img_correct
        per_image_counts.append(
            (img_correct, len(preds) - img_correct, len(gt_boxes) - img_correct)
        )
        for det_idx, pred in enumerate(preds):
            conf = float(pred["confidence"])
            is_correct = det_idx in det_correct_set
            cid = int(pred["class_id"])
            global_conf.append(conf)
            global_match.append(is_correct)
            per_class_conf[cid].append(conf)
            per_class_match[cid].append(is_correct)

    global_metrics = precision_recall_f1(
        total_correct, total_det - total_correct, total_gt - total_correct
    )
    global_ap = _compute_ap_official(global_conf, global_match, total_gt)

    per_class_summary: dict[str, dict[str, Any]] = {}
    class_aps: list[float] = []
    for cid, name in DEEPPCB_CLASSES.items():
        gt_n = per_class_gt[cid]
        det_n = per_class_det[cid]
        tp_n = per_class_tp[cid]
        ap_c = _compute_ap_official(per_class_conf[cid], per_class_match[cid], gt_n)
        if gt_n > 0:
            class_aps.append(ap_c)
        per_class_summary[name] = {
            "gt_boxes": gt_n,
            "predicted_boxes": det_n,
            "true_positives": tp_n,
            **precision_recall_f1(tp_n, det_n - tp_n, gt_n - tp_n),
            "ap": round(ap_c, 6),
        }

    mean_ap = float(np.mean(class_aps)) if class_aps else 0.0
    return {
        "iou_constraint": iou_threshold,
        "gt_boxes": total_gt,
        "predicted_boxes": total_det,
        "class_aware_true_positives": total_correct,
        "official_script_global": {
            "precision": global_metrics["precision"],
            "recall": global_metrics["recall"],
            "f_score": global_metrics["f1"],
            "ap": round(global_ap, 6),
            "bootstrap_95_ci": bootstrap_box_metrics_ci(per_image_counts),
        },
        "class_aware_map_6class": round(mean_ap, 6),
        "per_class": per_class_summary,
    }


def export_deeppcb_predictions(
    predictions_by_sample: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> Path:
    """Export predictions as ``x1,y1,x2,y2,confidence,type`` files + ``submit.zip``."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "submit.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for sample_id, boxes in sorted(predictions_by_sample.items()):
            lines = [
                f"{int(b['x_min'])},{int(b['y_min'])},{int(b['x_max'])},{int(b['y_max'])},"
                f"{float(b['confidence']):.6f},{int(b['class_id'])}"
                for b in boxes
            ]
            content = "\n".join(lines) + ("\n" if lines else "")
            txt_path = output_dir / f"{sample_id}.txt"
            txt_path.write_text(content, encoding="utf-8")
            archive.writestr(f"{sample_id}.txt", content)
    return zip_path


def benchmark_deeppcb_classifier(
    root: Path,
    model: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    keep_threshold: float | None = None,
    export_predictions_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the classifier-filtered DeepPCB detector with CIs and official class-aware metrics."""

    classifier = SoftmaxClassifier.load(model)
    resolved_threshold = (
        float(keep_threshold) if keep_threshold is not None else float(classifier.keep_threshold)
    )
    samples = discover_deeppcb_samples(root, split=split, limit=limit)
    totals = {0.33: [0, 0, 0], 0.5: [0, 0, 0]}
    per_image_counts: dict[float, list[tuple[int, int, int]]] = {0.33: [], 0.5: []}
    per_image_class_matches: list[tuple[int, int]] = []
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    predictions_by_sample: dict[str, list[dict[str, Any]]] = {}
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
            for box, prob, score in zip(predicted, probs, defect_scores, strict=True):
                if float(score) < resolved_threshold:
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
        predictions_by_sample[sample.sample_id] = kept
        kept_boxes += len(kept)
        if kept:
            detected_images += 1

        for iou_threshold, counts in totals.items():
            pairs = match_box_pairs(kept, sample.boxes, iou_threshold)
            tp = len(pairs)
            matched = {truth_index for _, truth_index, _ in pairs}
            fp_i = len(kept) - tp
            fn_i = len(sample.boxes) - tp
            counts[0] += tp
            counts[1] += fp_i
            counts[2] += fn_i
            per_image_counts[iou_threshold].append((tp, fp_i, fn_i))
            if iou_threshold == 0.33:
                matched_total += tp
                img_cls_correct = 0
                for pred_index, truth_index, _iou in pairs:
                    if int(kept[pred_index]["class_id"]) == int(
                        sample.boxes[truth_index]["class_id"]
                    ):
                        predicted_class_correct += 1
                        img_cls_correct += 1
                per_image_class_matches.append((img_cls_correct, tp))
                for index, truth in enumerate(sample.boxes):
                    class_totals[str(truth["class_name"])][1] += 1
                    if index in matched:
                        class_totals[str(truth["class_name"])][0] += 1

    elapsed = time.perf_counter() - started

    exported_zip: str | None = None
    if export_predictions_dir is not None:
        exported_zip = str(export_deeppcb_predictions(predictions_by_sample, export_predictions_dir))

    official_eval = evaluate_deeppcb_class_aware(
        samples, predictions_by_sample, iou_threshold=0.33
    )

    overlap = None
    if split == "test":
        try:
            tv = discover_deeppcb_samples(root, split="trainval")
            overlap = deeppcb_group_overlap(
                [s.test_image for s in tv], [s.test_image for s in samples]
            )
        except ValueError:
            overlap = None

    def _class_acc_fn(rows: Sequence[tuple[int, int]]) -> float:
        tot = sum(t for _, t in rows)
        return sum(c for c, _ in rows) / tot if tot else 0.0

    matched_class_ci = (
        bootstrap_ci(per_image_class_matches, _class_acc_fn, n_resamples=1000, seed=42)
        if matched_total
        else None
    )

    return {
        "benchmark": "DeepPCB reference + defect classifier",
        "supervision": "template + labelled",
        "split": split,
        "samples": len(samples),
        "ground_truth_boxes": sum(len(sample.boxes) for sample in samples),
        "candidate_boxes_before_filter": candidate_boxes,
        "kept_boxes": kept_boxes,
        "keep_threshold": resolved_threshold,
        "keep_threshold_source": "cli_override" if keep_threshold is not None else "model_npz",
        "image_detection_rate": round(detected_images / len(samples), 6),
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
        "matched_class_accuracy_iou_0.33": (
            round(predicted_class_correct / matched_total, 6) if matched_total else None
        ),
        "matched_class_accuracy_bootstrap_95_ci": matched_class_ci,
        "official_class_aware_eval": official_eval,
        "exported_predictions_zip": exported_zip,
        "group_overlap": overlap,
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
            "Classifier was trained on DeepPCB trainval detector candidates plus "
            "ground-truth-centred crops; validation excluded GT-centred oracle crops "
            "and split by DeepPCB group folder.",
            "Official DeepPCB trainval and test splits share board-design group folders "
            "(documented in group_overlap), so test results reflect within-group generalisation.",
            "Lightweight interpretable baseline (NumPy multinomial logistic regression); "
            "DeepPCB authors report 98.6% mAP / 98.2% class-aware F-score with supervised "
            "deep object detectors.",
            "DeepPCB is research-use data and is not redistributed with this project.",
            "Not factory performance.",
        ],
        "provenance": provenance(
            {
                "root": root,
                "model": model,
                "split": split,
                "limit": limit,
                "keep_threshold": resolved_threshold,
                "export_predictions_dir": export_predictions_dir,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
            seed=42,
        ),
    }
