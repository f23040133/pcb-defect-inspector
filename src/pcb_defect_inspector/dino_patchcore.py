"""DINOv2 patch-token PatchCore using a local ONNX model.

The default weights are the Apache-2.0 DINOv2 ViT-S/14 model. Weights are
downloaded by the user and are not bundled with this repository.
"""

from __future__ import annotations

import hashlib
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .deeppcb import (
    _box_iou,
    _load_image,
    _match_boxes,
    _precision_recall_f1,
    discover_deeppcb_samples,
    peak_boxes,
)
from .detector import InspectionResult, topk_score
from .features import PatchFeatures, resize_heatmap
from .models import PatchCoreLite

DEFAULT_MODEL_URL = (
    "https://huggingface.co/Xenova/dinov2-small/resolve/main/"
    "onnx/model_quantized.onnx"
)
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

    def extract(self, image: np.ndarray) -> PatchFeatures:
        array = np.asarray(image)
        if self.tiles > 1:
            height, width = array.shape[:2]
            tile_h, tile_w = height // self.tiles, width // self.tiles
            rows = []
            single = DinoV2OnnxExtractor.__new__(DinoV2OnnxExtractor)
            single.model_path = self.model_path
            single.input_size = self.input_size
            single.tiles = 1
            single.session = self.session
            single.input_name = self.input_name
            for y in range(self.tiles):
                row = []
                for x in range(self.tiles):
                    crop = array[y * tile_h : (y + 1) * tile_h, x * tile_w : (x + 1) * tile_w]
                    row.append(single.extract(crop).values)
                rows.append(np.concatenate(row, axis=1))
            values = np.concatenate(rows, axis=0)
            return PatchFeatures(
                values=values,
                patch_size=max(1, height // values.shape[0]),
                image_shape=(height, width),
            )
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
        return PatchFeatures(
            values=patch_tokens.reshape(grid, grid, patch_tokens.shape[1]),
            patch_size=max(1, array.shape[0] // grid),
            image_shape=(array.shape[0], array.shape[1]),
        )


class DinoPatchCore(PatchCoreLite):
    """PatchCore memory bank over frozen DINOv2 patch tokens."""

    name = "dino-patchcore"

    def __init__(self, model_path: Path, *, max_memory: int = 4096, tiles: int = 1):
        extractor = DinoV2OnnxExtractor(model_path, tiles=tiles)
        super().__init__(
            patch_size=14,
            max_memory=max_memory,
            feature_extractor=extractor.extract,
        )
        self.extractor = extractor

    def template_heatmap(
        self, image: np.ndarray, template: np.ndarray
    ) -> np.ndarray:
        """Score patches against the aligned defect-free template memory bank."""

        test = self.extractor.extract(image).values.reshape(-1, 384)
        reference = self.extractor.extract(template).values.reshape(-1, 384)
        test = test / np.maximum(np.linalg.norm(test, axis=1, keepdims=True), 1e-9)
        reference = reference / np.maximum(
            np.linalg.norm(reference, axis=1, keepdims=True), 1e-9
        )
        distances = 1.0 - (test @ reference.T).max(axis=1)
        grid = int(round(np.sqrt(len(distances))))
        return resize_heatmap(
            distances.reshape(grid, grid), (image.shape[0], image.shape[1])
        ).astype(np.float32)

    def score_heatmap(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        if self.memory_ is None:
            raise RuntimeError("DinoPatchCore is not fitted")
        features = self._features(image)
        raw_grid = self._score_grid(features)
        calibrated = resize_heatmap(raw_grid, features.image_shape) / self.scale_
        return calibrated.astype(np.float32), float(topk_score(calibrated, k=256))


def _is_validation(sample_id: str) -> bool:
    return int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16) % 5 == 0


def _normalise_heatmap(heatmap: np.ndarray, percentile: float) -> np.ndarray:
    scale = max(float(np.percentile(heatmap, percentile)), 1e-6)
    return np.clip(heatmap / scale, 0, 1).astype(np.float32)


def benchmark_dino_patchcore_deeppcb(
    root: Path,
    model_path: Path,
    *,
    train_limit: int = 200,
    validation_limit: int = 100,
    test_limit: int | None = None,
    max_memory: int = 4096,
    tiles: int = 2,
    mode: str = "template",
) -> dict[str, Any]:
    """Fit on trainval templates, calibrate on validation, evaluate test.

    DeepPCB templates are defect-free references. Training images are taken
    from the non-validation hash split; threshold/peak parameters are selected
    only on validation images from trainval. The official test split is then
    evaluated once with the frozen configuration.
    """

    trainval = discover_deeppcb_samples(root, split="trainval")
    train_samples = [s for s in trainval if not _is_validation(s.sample_id)][:train_limit]
    val_samples = [s for s in trainval if _is_validation(s.sample_id)][:validation_limit]
    test_samples = discover_deeppcb_samples(root, split="test", limit=test_limit)

    if mode not in {"template", "global"}:
        raise ValueError("mode must be 'template' or 'global'")
    inspector = DinoPatchCore(model_path, max_memory=max_memory, tiles=tiles)
    if mode == "global":
        inspector.fit(_load_image(sample.template_image) for sample in train_samples)

    def collect(samples):
        rows = []
        for sample in samples:
            if mode == "template":
                heatmap = inspector.template_heatmap(
                    _load_image(sample.test_image), _load_image(sample.template_image)
                )
                score = float(topk_score(heatmap, k=256))
            else:
                heatmap, score = inspector.score_heatmap(_load_image(sample.test_image))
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
                    matched, _ = _match_boxes(predicted, sample.boxes, 0.33)
                    tp += matched
                    fp += len(predicted) - matched
                    fn += len(sample.boxes) - matched
                metrics = _precision_recall_f1(tp, fp, fn)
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
    class_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    detected = 0
    for sample in test_samples:
        if mode == "template":
            heatmap = inspector.template_heatmap(
                _load_image(sample.test_image), _load_image(sample.template_image)
            )
        else:
            heatmap, _score = inspector.score_heatmap(_load_image(sample.test_image))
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
            matched, matched_indices = _match_boxes(predicted, sample.boxes, iou)
            counts[0] += matched
            counts[1] += len(predicted) - matched
            counts[2] += len(sample.boxes) - matched
            if iou == 0.33:
                for index, truth in enumerate(sample.boxes):
                    class_totals[str(truth["class_name"])][1] += 1
                    if index in matched_indices:
                        class_totals[str(truth["class_name"])][0] += 1
    elapsed = time.perf_counter() - started
    return {
        "benchmark": "DeepPCB DINOv2 PatchCore",
        "model": "DINOv2 ViT-S/14 quantized ONNX",
        "model_licence": "Apache-2.0",
        "mode": mode,
        "tiles_per_side": tiles,
        "train_template_images": len(train_samples) if mode == "global" else 0,
        "validation_images": len(val_samples),
        "test_images": len(test_samples),
        "memory_bank_size": int(len(inspector.memory_))
        if inspector.memory_ is not None
        else (16 * tiles) ** 2,
        "selected_on_validation": best,
        "image_detection_rate": round(detected / len(test_samples), 6),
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
        "latency_ms_per_image": round(elapsed * 1000 / len(test_samples), 3),
        "limitations": [
            "Template mode builds each memory bank from that board's aligned defect-free DeepPCB template; global mode uses trainval templates only.",
            "Peak parameters were selected on a held-out trainval validation split.",
            "Each DINOv2 tile is resized to 224x224, so very small defects may still lose detail.",
            "This is not factory performance or official class-aware mAP.",
        ],
    }
