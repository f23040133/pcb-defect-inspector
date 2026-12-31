"""Two-stream Siamese CNN with joint defect classification and box refinement for DeepPCB.

Why this architecture on CPU?
Training a full 640x640 single-stage detector (e.g. YOLOv8n) from scratch on a
4-core CPU takes hours and discards DeepPCB's strongest inductive bias: the
aligned defect-free template. Instead, this module trains a compact (~245K
parameter) Two-Stream Siamese CNN on aligned 64x64 test/template candidate
crops proposed by the reference-difference detector:

* Shared 4-stage CNN encoder extracts spatial features ``f_test`` and ``f_tpl``.
* Difference fusion concatenates ``[f_test, f_tpl, f_test - f_tpl, |f_test - f_tpl|]``.
* Two heads jointly predict:
  1. 7-class probabilities (background + 6 DeepPCB defect classes); and
  2. 4-D bounding-box refinement ``(dx, dy, dw, dh)`` to tighten fixed 48x48
     candidate boxes toward true defect extents (targeting IoU 0.50 and small
     defects such as mousebite and pin-hole).

No test-split images are ever used for training, augmentation, or threshold
selection. Validation uses a disjoint DeepPCB group-folder split and excludes
ground-truth-centred oracle crops.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .alignment import align_to_reference
from .classifier import CLASS_NAMES
from .deeppcb import DeepPCBSample, discover_deeppcb_samples, peak_boxes
from .deeppcb_classifier import (
    DEFAULT_KEEP_SWEEP,
    evaluate_deeppcb_class_aware,
    export_deeppcb_predictions,
)
from .detector import inspect_against_reference
from .protocol import (
    bootstrap_box_metrics_ci,
    bootstrap_ci,
    box_iou,
    deeppcb_group_id,
    deeppcb_group_overlap,
    load_rgb_image,
    match_box_pairs,
    precision_recall_f1,
    split_by_group,
)
from .provenance import provenance

CROP_SIZE = 32


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for the Two-Stream Siamese CNN. "
            "Install with: pip install 'pcb-defect-inspector[vit]'"
        ) from exc
    return torch, nn


def _crop_gray_pair(
    image: np.ndarray,
    template: np.ndarray,
    box: dict[str, Any],
    size: int = CROP_SIZE,
) -> np.ndarray:
    """Return a 2xHxW float32 array ``[test_gray, template_gray]`` in [0, 1]."""

    h, w = image.shape[:2]
    x_min = max(0, int(box["x_min"]))
    y_min = max(0, int(box["y_min"]))
    x_max = min(w - 1, int(box["x_max"]))
    y_max = min(h - 1, int(box["y_max"]))
    t_patch = image[y_min : y_max + 1, x_min : x_max + 1]
    r_patch = template[y_min : y_max + 1, x_min : x_max + 1]
    if t_patch.size == 0 or r_patch.size == 0:
        return np.zeros((2, size, size), dtype=np.float32)
    t_gray = np.asarray(
        Image.fromarray(t_patch).convert("L").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    r_gray = np.asarray(
        Image.fromarray(r_patch).convert("L").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    return np.stack([t_gray, r_gray], axis=0)


def _encode_box_delta(pred: dict[str, Any], truth: dict[str, Any]) -> np.ndarray:
    """Encode ground-truth box relative to candidate box as ``(dx, dy, dw, dh)``."""

    pw = max(1.0, float(pred["x_max"]) - float(pred["x_min"]) + 1.0)
    ph = max(1.0, float(pred["y_max"]) - float(pred["y_min"]) + 1.0)
    pcx = (float(pred["x_min"]) + float(pred["x_max"])) / 2.0
    pcy = (float(pred["y_min"]) + float(pred["y_max"])) / 2.0

    tw = max(1.0, float(truth["x_max"]) - float(truth["x_min"]) + 1.0)
    th = max(1.0, float(truth["y_max"]) - float(truth["y_min"]) + 1.0)
    tcx = (float(truth["x_min"]) + float(truth["x_max"])) / 2.0
    tcy = (float(truth["y_min"]) + float(truth["y_max"])) / 2.0

    dx = (tcx - pcx) / pw
    dy = (tcy - pcy) / ph
    dw = math.log(tw / pw)
    dh = math.log(th / ph)
    return np.asarray([dx, dy, dw, dh], dtype=np.float32)


def apply_box_delta(
    pred: dict[str, Any], delta: np.ndarray, image_shape: tuple[int, int]
) -> dict[str, Any]:
    """Decode predicted ``(dx, dy, dw, dh)`` into a refined bounding box."""

    h, w = image_shape
    pw = max(1.0, float(pred["x_max"]) - float(pred["x_min"]) + 1.0)
    ph = max(1.0, float(pred["y_max"]) - float(pred["y_min"]) + 1.0)
    pcx = (float(pred["x_min"]) + float(pred["x_max"])) / 2.0
    pcy = (float(pred["y_min"]) + float(pred["y_max"])) / 2.0

    dx = float(np.clip(delta[0], -0.75, 0.75))
    dy = float(np.clip(delta[1], -0.75, 0.75))
    dw = float(np.clip(delta[2], -1.2, 1.2))
    dh = float(np.clip(delta[3], -1.2, 1.2))

    cx = pcx + dx * pw
    cy = pcy + dy * ph
    nw = max(6.0, pw * math.exp(dw))
    nh = max(6.0, ph * math.exp(dh))
    x_min = max(0, min(w - 2, int(round(cx - (nw - 1.0) / 2.0))))
    y_min = max(0, min(h - 2, int(round(cy - (nh - 1.0) / 2.0))))
    x_max = max(x_min + 1, min(w - 1, int(round(cx + (nw - 1.0) / 2.0))))
    y_max = max(y_min + 1, min(h - 1, int(round(cy + (nh - 1.0) / 2.0))))
    return {**pred, "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


def build_siamese_defect_cnn(num_classes: int = len(CLASS_NAMES)) -> Any:
    """Construct the Two-Stream Siamese CNN (~86K params) with cls + box-refinement heads."""

    _require_torch()
    import torch
    import torch.nn as nn

    class SiameseDefectCNN(nn.Module):
        def __init__(self, n_classes: int) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),  # 16x16
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),  # 8x8
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),  # 4x4
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),  # 2x2
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(64 * 4, 96, kernel_size=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.dropout = nn.Dropout(0.2)
            self.cls_head = nn.Linear(96, n_classes)
            self.box_head = nn.Linear(96, 4)

        def forward(self, pair: Any) -> tuple[Any, Any]:
            test_stream = self.encoder(pair[:, 0:1])
            tpl_stream = self.encoder(pair[:, 1:2])
            diff = test_stream - tpl_stream
            fused = torch.cat([test_stream, tpl_stream, diff, diff.abs()], dim=1)
            emb = self.fuse(fused).flatten(1)
            emb = self.dropout(emb)
            return self.cls_head(emb), self.box_head(emb)

    return SiameseDefectCNN(num_classes)


def _sample_candidates(sample: DeepPCBSample):
    template = load_rgb_image(sample.template_image)
    image, _shift = align_to_reference(load_rgb_image(sample.test_image), template)
    result = inspect_against_reference(image, template, threshold=0.18)
    return image, template, peak_boxes(result.heatmap)


def _collect_crops(
    samples: list[DeepPCBSample], *, include_ground_truth: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned ``(crops, labels, box_deltas)`` for training or validation."""

    crops: list[np.ndarray] = []
    labels: list[int] = []
    deltas: list[np.ndarray] = []
    for sample in samples:
        image, template, predicted = _sample_candidates(sample)
        for box in predicted:
            best_iou, best_idx = max(
                ((box_iou(box, truth), idx) for idx, truth in enumerate(sample.boxes)),
                default=(0.0, -1),
            )
            if best_iou >= 0.33:
                truth = sample.boxes[best_idx]
                labels.append(int(truth["class_id"]))
                deltas.append(_encode_box_delta(box, truth))
            else:
                labels.append(0)
                deltas.append(np.zeros(4, dtype=np.float32))
            crops.append(_crop_gray_pair(image, template, box))
        if include_ground_truth:
            h, w = image.shape[:2]
            for truth in sample.boxes:
                cx = (int(truth["x_min"]) + int(truth["x_max"])) // 2
                cy = (int(truth["y_min"]) + int(truth["y_max"])) // 2
                box = {
                    "x_min": max(0, cx - 24),
                    "y_min": max(0, cy - 24),
                    "x_max": min(w - 1, cx + 24),
                    "y_max": min(h - 1, cy + 24),
                }
                crops.append(_crop_gray_pair(image, template, box))
                labels.append(int(truth["class_id"]))
                deltas.append(_encode_box_delta(box, truth))
    if not crops:
        return (
            np.zeros((0, 2, CROP_SIZE, CROP_SIZE), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float32),
        )
    return (
        np.asarray(crops, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(deltas, dtype=np.float32),
    )


def _augment_batch(
    batch_x: Any, batch_deltas: Any, rng: np.random.Generator
) -> tuple[Any, Any]:
    """Random horizontal/vertical flips (exact symmetries for PCB defect crops)."""

    torch, _ = _require_torch()
    x = batch_x.clone()
    d = batch_deltas.clone()
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[3])
        d[:, 0] = -d[:, 0]
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[2])
        d[:, 1] = -d[:, 1]
    return x, d


def _predict_crops(model: Any, crops: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    torch, _ = _require_torch()
    if len(crops) == 0:
        return (
            np.zeros((0, len(CLASS_NAMES)), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
        )
    model.eval()
    all_probs: list[np.ndarray] = []
    all_deltas: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            xb = torch.from_numpy(crops[start : start + batch_size])
            logits, deltas = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_deltas.append(deltas.cpu().numpy())
    return np.concatenate(all_probs, axis=0), np.concatenate(all_deltas, axis=0)


def train_deeppcb_cnn(
    root: Path,
    output: Path,
    *,
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    box_loss_weight: float = 1.0,
    seed: int = 42,
    val_fraction: float = 0.2,
    keep_thresholds: tuple[float, ...] = DEFAULT_KEEP_SWEEP,
    crop_cache: Path | None = None,
) -> dict[str, Any]:
    """Train Two-Stream Siamese CNN on DeepPCB trainval (group-split val) and save .pt."""

    import sys

    torch, nn = _require_torch()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    samples = discover_deeppcb_samples(root, split="trainval")
    train_samples, val_samples = split_by_group(
        samples, group_key=lambda s: deeppcb_group_id(s.test_image), val_fraction=val_fraction
    )
    train_groups = sorted({deeppcb_group_id(s.test_image) for s in train_samples})
    val_groups = sorted({deeppcb_group_id(s.test_image) for s in val_samples})

    started = time.perf_counter()
    cache_path = Path(crop_cache) if crop_cache is not None else None
    val_cached: list[tuple[DeepPCBSample, tuple[int, int], list[dict[str, Any]], np.ndarray]] = []

    if cache_path is not None and cache_path.is_file():
        import json

        with np.load(cache_path, allow_pickle=False) as cached:
            x_train = cached["x_train"]
            y_train = cached["y_train"]
            d_train = cached["d_train"]
            x_val = cached["x_val"]
            y_val = cached["y_val"]
            val_meta = json.loads(str(cached["val_meta"]))
        offset = 0
        for sample, meta in zip(val_samples, val_meta, strict=True):
            count = len(meta["predicted"])
            sample_crops = x_val[offset : offset + count]
            offset += count
            val_cached.append((sample, tuple(meta["shape"]), meta["predicted"], sample_crops))
        print(
            f"[cnn] loaded cached crops ({len(x_train)} train, {len(x_val)} val) from {cache_path}",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(f"[cnn] extracting train crops ({len(train_samples)} images)...", file=sys.stderr, flush=True)
        x_train, y_train, d_train = _collect_crops(train_samples, include_ground_truth=True)

        print(f"[cnn] extracting val crops ({len(val_samples)} images)...", file=sys.stderr, flush=True)
        val_crop_list: list[np.ndarray] = []
        val_label_list: list[int] = []
        val_meta_out: list[dict[str, Any]] = []
        for sample in val_samples:
            image, template, predicted = _sample_candidates(sample)
            sample_crops = (
                np.asarray([_crop_gray_pair(image, template, b) for b in predicted], dtype=np.float32)
                if predicted
                else np.zeros((0, 2, CROP_SIZE, CROP_SIZE), dtype=np.float32)
            )
            for box, crop in zip(predicted, sample_crops, strict=True):
                best_iou, best_idx = max(
                    ((box_iou(box, truth), idx) for idx, truth in enumerate(sample.boxes)),
                    default=(0.0, -1),
                )
                val_label_list.append(
                    int(sample.boxes[best_idx]["class_id"]) if best_iou >= 0.33 else 0
                )
                val_crop_list.append(crop)
            val_cached.append((sample, (image.shape[0], image.shape[1]), predicted, sample_crops))
            val_meta_out.append({"shape": [image.shape[0], image.shape[1]], "predicted": predicted})

        x_val = (
            np.asarray(val_crop_list, dtype=np.float32)
            if val_crop_list
            else np.zeros((0, 2, CROP_SIZE, CROP_SIZE), dtype=np.float32)
        )
        y_val = np.asarray(val_label_list, dtype=np.int64)
        if cache_path is not None:
            import json

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                x_train=x_train,
                y_train=y_train,
                d_train=d_train,
                x_val=x_val,
                y_val=y_val,
                val_meta=np.asarray(json.dumps(val_meta_out)),
            )
            print(f"[cnn] saved crop cache to {cache_path}", file=sys.stderr, flush=True)

    model = build_siamese_defect_cnn(len(CLASS_NAMES))
    param_count = int(sum(p.numel() for p in model.parameters()))

    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
    class_weights = np.where(
        counts > 0, len(y_train) / (len(CLASS_NAMES) * np.maximum(counts, 1.0)), 0.0
    )
    class_weights = class_weights / max(float(class_weights.mean()), 1e-6)
    cls_criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))
    box_criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    epoch_logs: list[dict[str, float]] = []
    best_val_acc = -1.0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_train))
        running_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xb = torch.from_numpy(x_train[idx])
            yb = torch.from_numpy(y_train[idx])
            db = torch.from_numpy(d_train[idx])
            xb, db = _augment_batch(xb, db, rng)

            optimizer.zero_grad()
            logits, pred_deltas = model(xb)
            loss_cls = cls_criterion(logits, yb)
            pos_mask = yb > 0
            if pos_mask.any():
                loss_box = box_criterion(pred_deltas[pos_mask], db[pos_mask])
                loss = loss_cls + box_loss_weight * loss_box
            else:
                loss = loss_cls
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_probs, _ = _predict_crops(model, x_val)
        val_acc = float(np.mean(val_probs.argmax(axis=1) == y_val)) if len(y_val) else 0.0
        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(1, n_batches), 5),
                "val_crop_accuracy": round(val_acc, 5),
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
            }
        )
        import sys

        print(
            f"[cnn] epoch {epoch}/{epochs} loss={epoch_logs[-1]['train_loss']:.4f} "
            f"val_acc={val_acc:.4f}",
            file=sys.stderr,
            flush=True,
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Run inference once on validation samples for keep-threshold box-F1 sweep.
    val_preds_per_sample: list[tuple[DeepPCBSample, list[dict[str, Any]], np.ndarray]] = []
    for sample, shape, predicted, sample_crops in val_cached:
        probs, deltas = _predict_crops(model, sample_crops)
        refined = [
            apply_box_delta(box, delta, shape)
            for box, delta in zip(predicted, deltas, strict=True)
        ]
        val_preds_per_sample.append((sample, refined, probs))

    box_sweep: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    for threshold in keep_thresholds:
        tp = fp = fn = kept_total = 0
        for sample, refined_boxes, probs in val_preds_per_sample:
            if len(refined_boxes):
                scores = 1.0 - probs[:, 0]
                kept = [
                    box
                    for box, score in zip(refined_boxes, scores, strict=True)
                    if float(score) >= threshold
                ]
            else:
                kept = []
            kept_total += len(kept)
            pairs = match_box_pairs(kept, sample.boxes, 0.33)
            matched = len(pairs)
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
    selected_threshold = float(best_row["keep_threshold"])

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "SiameseDefectCNN",
            "num_classes": len(CLASS_NAMES),
            "class_names": list(CLASS_NAMES),
            "crop_size": CROP_SIZE,
            "keep_threshold": selected_threshold,
            "state_dict": model.state_dict(),
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "box_loss_weight": box_loss_weight,
                "seed": seed,
                "val_fraction": val_fraction,
            },
        },
        output,
    )
    elapsed = time.perf_counter() - started
    return {
        "model": str(output),
        "architecture": "Two-Stream SiameseDefectCNN (shared 4-block CNN + difference fusion + box refinement)",
        "parameters": param_count,
        "split_strategy": "DeepPCB group folder split (disjoint train/validation groups)",
        "train_groups": train_groups,
        "validation_groups": val_groups,
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "train_candidates": int(len(y_train)),
        "validation_candidates": int(len(y_val)),
        "validation_includes_gt_crops": False,
        "best_val_crop_accuracy": round(best_val_acc, 6),
        "selected_keep_threshold": selected_threshold,
        "selected_validation_box_iou_0.33": best_row,
        "validation_box_f1_sweep_iou_0.33": box_sweep,
        "epoch_logs": epoch_logs,
        "training_seconds": round(elapsed, 1),
        "provenance": provenance(
            {
                "root": root,
                "output": output,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "box_loss_weight": box_loss_weight,
                "val_fraction": val_fraction,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
            seed=seed,
        ),
    }


def benchmark_deeppcb_cnn(
    root: Path,
    model_path: Path,
    *,
    split: str = "test",
    limit: int | None = None,
    keep_threshold: float | None = None,
    refine_boxes: bool = True,
    export_predictions_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the Two-Stream Siamese CNN on DeepPCB with CIs and official class-aware mAP."""

    torch, _ = _require_torch()
    torch.set_num_threads(1)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = build_siamese_defect_cnn(int(checkpoint.get("num_classes", len(CLASS_NAMES))))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    resolved_threshold = (
        float(keep_threshold)
        if keep_threshold is not None
        else float(checkpoint.get("keep_threshold", 0.5))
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
        image, template, predicted = _sample_candidates(sample)
        candidate_boxes += len(predicted)
        if predicted:
            crops = np.asarray(
                [_crop_gray_pair(image, template, b) for b in predicted], dtype=np.float32
            )
            probs, deltas = _predict_crops(model, crops)
            scores = 1.0 - probs[:, 0]
            kept = []
            for box, prob, score, delta in zip(predicted, probs, scores, deltas, strict=True):
                if float(score) < resolved_threshold:
                    continue
                class_id = int(np.argmax(prob[1:]) + 1)
                final_box = (
                    apply_box_delta(box, delta, (image.shape[0], image.shape[1]))
                    if refine_boxes
                    else dict(box)
                )
                kept.append(
                    {
                        **final_box,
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
        "benchmark": "DeepPCB reference + Two-Stream Siamese CNN",
        "architecture": "SiameseDefectCNN",
        "supervision": "template + labelled",
        "split": split,
        "samples": len(samples),
        "ground_truth_boxes": sum(len(sample.boxes) for sample in samples),
        "candidate_boxes_before_filter": candidate_boxes,
        "kept_boxes": kept_boxes,
        "keep_threshold": resolved_threshold,
        "keep_threshold_source": "cli_override" if keep_threshold is not None else "model_pt",
        "refine_boxes": refine_boxes,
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
            "Trained on DeepPCB trainval only (5 groups; validated on 2 disjoint groups "
            "without GT oracle crops); official test split was never used for training or tuning.",
            "Candidate recall is bounded by the upstream classical peak-box proposal stage.",
            "Official DeepPCB trainval and test splits share 7 of 11 board-design groups.",
            "Trained weights (.pt) are not redistributed because they are derived from research-use DeepPCB data.",
            "Not factory performance.",
        ],
        "provenance": provenance(
            {
                "root": root,
                "model_path": model_path,
                "split": split,
                "limit": limit,
                "keep_threshold": resolved_threshold,
                "refine_boxes": refine_boxes,
                "export_predictions_dir": export_predictions_dir,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
            seed=42,
        ),
    }
