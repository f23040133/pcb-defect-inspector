"""DINOv2 patch-token inspection using a local ONNX model.

Supports two modes:

* ``template`` ("DINOv2 template feature difference"): scores each test patch
  by cosine distance to its nearest patch in that board's aligned defect-free
  template. No cross-board memory bank is built.
* ``global`` ("DINOv2 kNN patch memory (global)"): builds a greedy-coreset
  memory bank from normal template images via ``PatchCoreLite``.

The default weights are the Apache-2.0 DINOv2 ViT-S/14 model. Weights are
downloaded by the user and are not bundled with this repository.
"""

from __future__ import annotations

import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .deeppcb import discover_deeppcb_samples, peak_boxes
from .detector import topk_score
from .features import PatchFeatures, resize_heatmap
from .models import PatchCoreLite
from .protocol import (
    bootstrap_box_metrics_ci,
    deeppcb_group_id,
    load_rgb_image,
    match_boxes,
    precision_recall_f1,
    split_by_group,
)

DEFAULT_MODEL_URL = (
    "https://huggingface.co/Xenova/dinov2-small/resolve/main/"
    "onnx/model_quantized.onnx"
)
TEMPLATE_METHOD_NAME = "DINOv2 template feature difference"
GLOBAL_METHOD_NAME = "DINOv2 kNN patch memory (global)"
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def download_dinov2_onnx(destination: Path, url: str = DEFAULT_MODEL_URL) -> Path:
    """Download DINOv2 ONNX weights to a user-chosen local path."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(destination)
    return destination


class DinoV2OnnxExtractor:
    """Extract 16x16 DINOv2 patch tokens from a 224x224 input."""

    def __init__(self, model_path: Path, *, input_size: int = 224, tiles: int = 1):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"DINOv2 ONNX model not found: {self.model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Install optional dependencies with: pip install 'pcb-defect-inspector[onnx]'"
            ) from exc
        self.input_size = input_size
        if tiles < 1:
            raise ValueError("tiles must be at least 1")
        self.tiles = tiles
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _extract_single(self, array: np.ndarray) -> np.ndarray:
        """Run one forward pass on a single RGB or grayscale image crop."""

        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        rendered = Image.fromarray(array[..., :3].astype(np.uint8)).resize(
            (self.input_size, self.input_size), Image.Resampling.BILINEAR
        )
        values = np.asarray(rendered, dtype=np.float32) / 255.0
        values = (values - IMAGENET_MEAN) / IMAGENET_STD
        tensor = values.transpose(2, 0, 1)[None].astype(np.float32)
        output = self.session.run(None, {self.input_name: tensor})[0]
        tokens = np.asarray(output[0], dtype=np.float32)
        if tokens.ndim != 2 or len(tokens) < 2:
            raise RuntimeError(f"Unexpected DINOv2 output shape: {tokens.shape}")
        patch_tokens = tokens[1:]
        grid = int(round(np.sqrt(len(patch_tokens))))
        if grid * grid != len(patch_tokens):
            raise RuntimeError(f"Patch tokens are not square: {patch_tokens.shape}")
        return patch_tokens.reshape(grid, grid, patch_tokens.shape[1])

    def extract(self, image: np.ndarray) -> PatchFeatures:
        array = np.asarray(image)
        height, width = array.shape[:2]
        if self.tiles > 1:
            tile_h, tile_w = height // self.tiles, width // self.tiles
            rows = []
            for y in range(self.tiles):
                row = []
                for x in range(self.tiles):
                    crop = array[y * tile_h : (y + 1) * tile_h, x * tile_w : (x + 1) * tile_w]
                    row.append(self._extract_single(crop))
                rows.append(np.concatenate(row, axis=1))
            values = np.concatenate(rows, axis=0)
        else:
            values = self._extract_single(array)
        return PatchFeatures(
            values=values,
            patch_size=max(1, height // values.shape[0]),
            image_shape=(height, width),
        )


class DinoPatchCore(PatchCoreLite):
    """Frozen DINOv2 patch-token inspector (template difference or global kNN)."""

    name = "dino-template-diff"

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        max_memory: int = 4096,
        tiles: int = 1,
        extractor: Any | None = None,
    ):
        if extractor is None:
            if model_path is None:
                raise ValueError("model_path is required when no extractor is supplied")
            extractor = DinoV2OnnxExtractor(model_path, tiles=tiles)
        super().__init__(
            patch_size=14,
            max_memory=max_memory,
            feature_extractor=extractor.extract,
        )
        self.extractor = extractor
        self.last_reference_tokens: int | None = None

    def template_heatmap(
        self, image: np.ndarray, template: np.ndarray
    ) -> np.ndarray:
        """Score test patches by nearest cosine distance to that board's template."""

        test_values = np.asarray(self.extractor.extract(image).values, dtype=np.float32)
        ref_values = np.asarray(self.extractor.extract(template).values, dtype=np.float32)
        dim = test_values.shape[-1]
        test = test_values.reshape(-1, dim)
        reference = ref_values.reshape(-1, dim)
        self.last_reference_tokens = int(reference.shape[0])
        test = test / np.maximum(np.linalg.norm(test, axis=1, keepdims=True), 1e-9)
        reference = reference / np.maximum(
            np.linalg.norm(reference, axis=1, keepdims=True), 1e-9
        )
        distances = 1.0 - (test @ reference.T).max(axis=1)
        grid = int(test_values.shape[0])
        return resize_heatmap(
            distances.reshape(grid, -1), (image.shape[0], image.shape[1])
        ).astype(np.float32)

    def score_heatmap(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        if self.memory_ is None:
            raise RuntimeError("DinoPatchCore is not fitted")
        features = self._features(image)
        raw_grid = self._score_grid(features)
        calibrated = resize_heatmap(raw_grid, features.image_shape) / self.scale_
        return calibrated.astype(np.float32), float(topk_score(calibrated, k=256))


def _normalise_heatmap(heatmap: np.ndarray, percentile: float) -> np.ndarray:
    scale = max(float(np.percentile(heatmap, percentile)), 1e-6)
    return np.clip(heatmap / scale, 0, 1).astype(np.float32)


def benchmark_dino_patchcore_deeppcb(
    root: Path,
    model_path: Path | None = None,
    *,
    train_limit: int = 200,
    validation_limit: int = 100,
    test_limit: int | None = None,
    max_memory: int = 4096,
    tiles: int = 2,
    mode: str = "template",
    extractor: Any | None = None,
) -> dict[str, Any]:
    """Evaluate DINOv2 template feature difference (or global kNN) on DeepPCB.

    DeepPCB templates are defect-free references. In ``template`` mode, each
    test image is compared directly against its own aligned template; in
    ``global`` mode, a greedy-coreset memory bank is built from non-validation
    trainval templates. Peak parameters are selected only on held-out trainval
    validation groups, then frozen for the official test split.
    """

    trainval = discover_deeppcb_samples(root, split="trainval")
    all_train, all_val = split_by_group(
        trainval, group_key=lambda s: deeppcb_group_id(s.test_image), val_fraction=0.2
    )
    train_samples = all_train[:train_limit]
    val_samples = all_val[:validation_limit]
    test_samples = discover_deeppcb_samples(root, split="test", limit=test_limit)

    if mode not in {"template", "global"}:
        raise ValueError("mode must be 'template' or 'global'")
    inspector = DinoPatchCore(
        model_path, max_memory=max_memory, tiles=tiles, extractor=extractor
    )
    if mode == "global":
        inspector.fit(load_rgb_image(sample.template_image) for sample in train_samples)

    def collect(samples):
        rows = []
        for sample in samples:
            if mode == "template":
                heatmap = inspector.template_heatmap(
                    load_rgb_image(sample.test_image), load_rgb_image(sample.template_image)
                )
                score = float(topk_score(heatmap, k=256))
            else:
                heatmap, score = inspector.score_heatmap(load_rgb_image(sample.test_image))
            rows.append((sample, heatmap, score))
        return rows

    validation = collect(val_samples)
    best: dict[str, Any] | None = None
    for percentile in (95, 98, 99, 99.5, 99.9):
        for peak_threshold in (0.2, 0.35, 0.5, 0.65, 0.8):
            for box_size in (32, 48, 64):
                tp = fp = fn = 0
                for sample, heatmap, _score in validation:
                    normalised = _normalise_heatmap(heatmap, percentile)
                    predicted = peak_boxes(
                        normalised,
                        peak_threshold=peak_threshold,
                        box_size=box_size,
                        suppression_radius=box_size,
                        max_boxes=20,
                    )
                    matched, _ = match_boxes(predicted, sample.boxes, 0.33)
                    tp += matched
                    fp += len(predicted) - matched
                    fn += len(sample.boxes) - matched
                metrics = precision_recall_f1(tp, fp, fn)
                candidate = {
                    "percentile": percentile,
                    "peak_threshold": peak_threshold,
                    "box_size": box_size,
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    **metrics,
                }
                if best is None or candidate["f1"] > best["f1"]:
                    best = candidate
    assert best is not None

    started = time.perf_counter()
    totals = {0.33: [0, 0, 0], 0.5: [0, 0, 0]}
    per_image_counts: dict[float, list[tuple[int, int, int]]] = {0.33: [], 0.5: []}
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    detected = 0
    for sample in test_samples:
        if mode == "template":
            heatmap = inspector.template_heatmap(
                load_rgb_image(sample.test_image), load_rgb_image(sample.template_image)
            )
        else:
            heatmap, _score = inspector.score_heatmap(load_rgb_image(sample.test_image))
        normalised = _normalise_heatmap(heatmap, float(best["percentile"]))
        predicted = peak_boxes(
            normalised,
            peak_threshold=float(best["peak_threshold"]),
            box_size=int(best["box_size"]),
            suppression_radius=int(best["box_size"]),
            max_boxes=20,
        )
        if predicted:
            detected += 1
        for iou, counts in totals.items():
            matched, matched_indices = match_boxes(predicted, sample.boxes, iou)
            fp_i = len(predicted) - matched
            fn_i = len(sample.boxes) - matched
            counts[0] += matched
            counts[1] += fp_i
            counts[2] += fn_i
            per_image_counts[iou].append((matched, fp_i, fn_i))
            if iou == 0.33:
                for index, truth in enumerate(sample.boxes):
                    class_totals[str(truth["class_name"])][1] += 1
                    if index in matched_indices:
                        class_totals[str(truth["class_name"])][0] += 1
    elapsed = time.perf_counter() - started
    method_name = TEMPLATE_METHOD_NAME if mode == "template" else GLOBAL_METHOD_NAME
    from .provenance import file_sha256, provenance

    model_sha256 = (
        file_sha256(Path(model_path))
        if model_path is not None and Path(model_path).is_file()
        else None
    )
    return {
        "benchmark": f"DeepPCB {method_name}",
        "method": method_name,
        "supervision": "template" if mode == "template" else "none (trainval templates)",
        "model": "DINOv2 ViT-S/14 quantized ONNX",
        "model_sha256": model_sha256,
        "model_licence": "Apache-2.0",
        "mode": mode,
        "tiles_per_side": tiles,
        "train_template_images": len(train_samples) if mode == "global" else 0,
        "validation_images": len(val_samples),
        "test_images": len(test_samples),
        "memory_bank_size": (
            int(len(inspector.memory_))
            if mode == "global" and inspector.memory_ is not None
            else None
        ),
        "reference_tokens_per_image": (
            inspector.last_reference_tokens if mode == "template" else None
        ),
        "selected_on_validation": best,
        "image_detection_rate": round(detected / len(test_samples), 6),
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
        "latency_ms_per_image": round(elapsed * 1000 / len(test_samples), 3),
        "limitations": [
            "Template mode compares each test image against that board's aligned "
            "defect-free DeepPCB template (feature difference, not a normal-only "
            "PatchCore memory bank); global mode uses trainval templates only.",
            "Peak parameters were selected on a held-out trainval group validation split.",
            "Each DINOv2 tile is resized to 224x224, so very small defects may still lose detail.",
            "Box F1 is class-agnostic at IoU 0.33, not official DeepPCB class-aware mAP "
            "(authors report 98.6% mAP / 98.2% class-aware F-score at IoU 0.33).",
            "Not factory performance.",
        ],
        "provenance": provenance(
            {
                "root": root,
                "model_path": model_path,
                "train_limit": train_limit,
                "validation_limit": validation_limit,
                "test_limit": test_limit,
                "max_memory": max_memory,
                "tiles": tiles,
                "mode": mode,
            },
            dataset={"name": "DeepPCB", "licence": "research-use only"},
        ),
    }
