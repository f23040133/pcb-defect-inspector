"""VisA PCB dataset discovery and normal-only benchmark.

Supports two layouts:

* the original Amazon layout (``pcb1/Data/Images/Normal|Anomaly`` and
  ``pcb1/Data/Masks/Anomaly``) together with the official
  ``split_csv/1cls.csv`` one-class split; and
* the reorganised one-class layout (``pcb1/train/good``,
  ``pcb1/test/good|bad``, ``pcb1/ground_truth/bad``).

The dataset itself is never bundled with this project.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

PCB_CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
LAYOUT_ONE_CLASS = "one-class folders (train/good, test/good|bad, ground_truth/bad)"
LAYOUT_ORIGINAL = "original Amazon layout + split_csv/1cls.csv"
METHOD_NAME = "DINOv2 kNN patch memory"


@dataclass(frozen=True)
class VisASample:
    category: str
    split: str  # train | test | unsplit
    label: str  # normal | anomaly
    image: Path
    mask: Path | None


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _mask_for(image: Path, mask_dir: Path) -> Path | None:
    for suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        candidate = mask_dir / f"{image.stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def discover_visa_samples(
    root: Path, categories: tuple[str, ...] = PCB_CATEGORIES
) -> list[VisASample]:
    """Discover samples by folder structure only (no official split applied)."""

    root = Path(root)
    samples: list[VisASample] = []
    for category in categories:
        base = root / category
        if not base.is_dir():
            continue
        # Reorganised one-class layout.
        for image in _images(base / "train" / "good"):
            samples.append(VisASample(category, "train", "normal", image, None))
        for image in _images(base / "test" / "good"):
            samples.append(VisASample(category, "test", "normal", image, None))
        for image in _images(base / "test" / "bad"):
            mask = _mask_for(image, base / "ground_truth" / "bad")
            samples.append(VisASample(category, "test", "anomaly", image, mask))
        # Original Amazon layout (no official split; label only).
        if not any(s.category == category for s in samples):
            for image in _images(base / "Data" / "Images" / "Normal"):
                samples.append(VisASample(category, "unsplit", "normal", image, None))
            for image in _images(base / "Data" / "Images" / "Anomaly"):
                mask = _mask_for(image, base / "Data" / "Masks" / "Anomaly")
                samples.append(VisASample(category, "unsplit", "anomaly", image, mask))
    return samples


def summarise_visa(root: Path) -> dict:
    samples = discover_visa_samples(root)
    summary: dict[str, dict[str, int]] = {}
    for sample in samples:
        bucket = summary.setdefault(
            sample.category,
            {"train_normal": 0, "test_normal": 0, "test_anomaly": 0,
             "unsplit_normal": 0, "unsplit_anomaly": 0, "anomaly_with_mask": 0},
        )
        bucket[f"{sample.split}_{sample.label}"] += 1
        if sample.label == "anomaly" and sample.mask is not None:
            bucket["anomaly_with_mask"] += 1
    return {
        "dataset": "VisA (Visual Anomaly), Amazon Science",
        "licence": "CC BY 4.0",
        "categories": summary,
        "total_samples": len(samples),
    }


def find_split_csv(root: Path) -> Path | None:
    root = Path(root)
    for candidate in (root / "split_csv" / "1cls.csv", root.parent / "split_csv" / "1cls.csv"):
        if candidate.is_file():
            return candidate
    return None


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def load_official_split(
    root: Path,
    categories: Sequence[str] = PCB_CATEGORIES,
    split_csv: Path | None = None,
) -> list[VisASample]:
    """Load the official one-class split, keyed by image path relative to ``root``.

    Raises ``ValueError`` if the CSV references a missing file, uses an
    unknown split/label, omits a mask for an anomaly, or if any image on
    disk for the requested categories is not mapped by the CSV.
    """

    root = Path(root)
    split_csv = split_csv or find_split_csv(root)
    if split_csv is None:
        raise ValueError(f"split_csv/1cls.csv not found under {root} or its parent")
    wanted = set(categories)
    samples: list[VisASample] = []
    mapped: set[str] = set()
    with Path(split_csv).open(newline="", encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            values = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
            category = values.get("object", "")
            if category not in wanted:
                continue
            relative_image = values.get("image", "").replace("\\", "/")
            split = values.get("split", "").lower()
            label = values.get("label", "").lower()
            relative_mask = values.get("mask", "").replace("\\", "/")
            if split not in {"train", "test"}:
                raise ValueError(f"{split_csv}:{line_number}: unknown split {split!r}")
            if label not in {"normal", "anomaly"}:
                raise ValueError(f"{split_csv}:{line_number}: unknown label {label!r}")
            image = root / relative_image
            if not relative_image or not image.is_file():
                raise ValueError(f"{split_csv}:{line_number}: image not found: {image}")
            mask: Path | None = None
            if label == "anomaly":
                mask = root / relative_mask if relative_mask else None
                if mask is None or not mask.is_file():
                    raise ValueError(f"{split_csv}:{line_number}: anomaly mask not found: {mask}")
            key = _relative(image, root)
            if key in mapped:
                raise ValueError(f"{split_csv}:{line_number}: duplicate image entry {key}")
            mapped.add(key)
            samples.append(VisASample(category, split, label, image, mask))

    on_disk = {
        _relative(image, root)
        for category in wanted
        for folder in ("Normal", "Anomaly")
        for image in _images(root / category / "Data" / "Images" / folder)
    }
    unmapped = sorted(on_disk - mapped)
    if unmapped:
        preview = ", ".join(unmapped[:5])
        raise ValueError(
            f"{len(unmapped)} image(s) on disk are not in {split_csv}: {preview}"
            + (" ..." if len(unmapped) > 5 else "")
        )
    missing_categories = wanted - {s.category for s in samples}
    if missing_categories:
        raise ValueError(f"No split entries for categories: {sorted(missing_categories)}")
    return samples


def resolve_visa_samples(
    root: Path, categories: Sequence[str] = PCB_CATEGORIES
) -> tuple[list[VisASample], dict[str, Any]]:
    """Return split samples plus a description of the layout that was used."""

    root = Path(root)
    categories = tuple(categories)
    if all((root / c / "train" / "good").is_dir() for c in categories):
        samples = discover_visa_samples(root, categories)
        for sample in samples:
            if sample.label == "anomaly" and sample.mask is None:
                raise ValueError(f"Anomalous test image has no mask: {sample.image}")
        return samples, {"layout": LAYOUT_ONE_CLASS, "split_csv": None}
    if all((root / c / "Data" / "Images").is_dir() for c in categories):
        split_csv = find_split_csv(root)
        if split_csv is None:
            raise ValueError(
                "Original VisA layout found but split_csv/1cls.csv is missing; "
                "the official one-class split is required for benchmarking."
            )
        from .provenance import file_sha256

        samples = load_official_split(root, categories, split_csv)
        return samples, {
            "layout": LAYOUT_ORIGINAL,
            "split_csv": split_csv.name,
            "split_csv_sha256": file_sha256(split_csv),
        }
    raise ValueError(f"Unrecognised VisA layout under {root} for categories {categories}")


def load_mask(path: Path | None, size: int) -> np.ndarray:
    """Load a binary mask resized with NEAREST so it is not dilated."""

    if path is None:
        return np.zeros((size, size), dtype=bool)
    with Image.open(path) as mask_image:
        resized = mask_image.convert("L").resize((size, size), Image.Resampling.NEAREST)
        return np.asarray(resized) > 0


class _Extractor(Protocol):
    def extract(self, image: np.ndarray) -> Any: ...


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _normalised_tokens(extractor: _Extractor, path: Path) -> tuple[np.ndarray, int]:
    values = np.asarray(extractor.extract(_load_rgb(path)).values, dtype=np.float32)
    grid = int(values.shape[0])
    tokens = values.reshape(-1, values.shape[-1])
    tokens /= np.maximum(np.linalg.norm(tokens, axis=1, keepdims=True), 1e-9)
    return tokens, grid


def _category_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    heatmaps: list[np.ndarray],
    masks: list[np.ndarray],
) -> dict[str, float]:
    from .metrics import aupro, average_precision, best_f1_threshold, roc_auc

    pixel_labels = np.concatenate([m.ravel() for m in masks])
    pixel_scores = np.concatenate([h.ravel() for h in heatmaps])
    return {
        "image_auroc": roc_auc(labels, scores),
        "image_ap": average_precision(labels, scores),
        "pixel_auroc": roc_auc(pixel_labels, pixel_scores),
        "aupro": aupro(heatmaps, masks),
        "best_pixel_f1_diagnostic": best_f1_threshold(heatmaps, masks)["f1"],
    }


METRIC_KEYS = ("image_auroc", "image_ap", "pixel_auroc", "aupro", "best_pixel_f1_diagnostic")


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(array.mean()), 4), "std": round(float(array.std()), 4)}


def benchmark_visa_dino(
    root: Path,
    model_path: Path | None = None,
    *,
    train_limit: int | None = None,
    test_limit: int | None = None,
    tiles: int = 2,
    memory_size: int = 4096,
    seeds: Sequence[int] = (7,),
    pixel_size: int = 128,
    top_k: int = 16,
    categories: Sequence[str] = PCB_CATEGORIES,
    extractor: _Extractor | None = None,
    progress: Callable[[str], None] | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Normal-only DINOv2 kNN patch-memory benchmark per VisA PCB category.

    Protocol:

    * Memory: L2-normalised DINOv2 patch tokens from the official training
      normals of the same category (all of them unless ``train_limit`` is
      set), reduced to ``memory_size`` tokens by a seeded **random**
      subsample. This is not PatchCore: there is no greedy k-centre coreset
      and no local neighbourhood aggregation of mid-level features.
    * Patch score: cosine distance to the nearest memory token.
    * Image score: mean of the ``top_k`` largest patch distances.
    * Pixel metrics: computed over **all** official test images; normal test
      images contribute all-zero masks, so their false positives count.
      Heatmaps (bilinear) and masks (NEAREST) are resized to
      ``pixel_size x pixel_size``.
    * Best pixel F1 picks its threshold on the evaluated set and is a
      diagnostic only.

    Token extraction is done once; each seed only re-draws the memory
    subsample, so per-seed spread measures coreset sampling variance.
    """

    import json

    root = Path(root)
    if not seeds:
        raise ValueError("At least one seed is required")
    samples, layout = resolve_visa_samples(root, categories)
    log = progress or (lambda _message: None)
    ckpt_signature = {
        "train_limit": train_limit,
        "test_limit": test_limit,
        "tiles": tiles,
        "memory_size": memory_size,
        "seeds": list(seeds),
        "pixel_size": pixel_size,
        "top_k": top_k,
        "split_csv_sha256": layout.get("split_csv_sha256"),
    }
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    per_seed_category: dict[int, list[dict[str, float]]] = {seed: [] for seed in seeds}
    for category in categories:
        ckpt_file = checkpoint_dir / f"{category}.json" if checkpoint_dir is not None else None
        if ckpt_file is not None and ckpt_file.is_file():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if cached.get("signature") == ckpt_signature:
                results[category] = cached["result"]
                for seed in seeds:
                    per_seed_category[seed].append(cached["raw_per_seed"][str(seed)])
                log(f"{category}: loaded from checkpoint ({ckpt_file})")
                continue

        if extractor is None:
            if model_path is None:
                raise ValueError("model_path is required when no extractor is supplied")
            from .dino_patchcore import DinoV2OnnxExtractor

            extractor = DinoV2OnnxExtractor(Path(model_path), tiles=tiles)

        available_train = [
            s for s in samples
            if s.category == category and s.split == "train" and s.label == "normal"
        ]
        train = available_train[:train_limit] if train_limit else available_train
        test = [s for s in samples if s.category == category and s.split == "test"]
        if test_limit:
            normals = [s for s in test if s.label == "normal"][: test_limit // 2]
            anomalies = [s for s in test if s.label == "anomaly"][: test_limit - len(normals)]
            test = normals + anomalies
        if not train or not test:
            raise ValueError(f"{category}: no training normals or test images found")

        log(f"{category}: extracting {len(train)} training images")
        started = time.perf_counter()
        bank_tokens = np.concatenate([_normalised_tokens(extractor, s.image)[0] for s in train])
        train_seconds = time.perf_counter() - started

        log(f"{category}: extracting {len(test)} test images")
        started = time.perf_counter()
        test_tokens = [_normalised_tokens(extractor, s.image) for s in test]
        extract_seconds = time.perf_counter() - started
        masks = [load_mask(s.mask if s.label == "anomaly" else None, pixel_size) for s in test]
        labels = np.asarray([1 if s.label == "anomaly" else 0 for s in test])
        for sample, mask in zip(test, masks, strict=True):
            if sample.label == "anomaly" and not mask.any():
                raise ValueError(f"Anomaly mask is empty after resizing: {sample.mask}")

        from .features import resize_heatmap

        seed_rows: list[dict[str, float]] = []
        score_seconds = 0.0
        for seed in seeds:
            rng = np.random.default_rng(seed)
            bank = bank_tokens
            if len(bank) > memory_size:
                bank = bank[rng.choice(len(bank), memory_size, replace=False)]
            started = time.perf_counter()
            heatmaps: list[np.ndarray] = []
            scores: list[float] = []
            for tokens, grid in test_tokens:
                distances = 1.0 - (tokens @ bank.T).max(axis=1)
                heatmaps.append(
                    resize_heatmap(distances.reshape(grid, -1), (pixel_size, pixel_size))
                )
                scores.append(float(np.mean(np.sort(distances)[-top_k:])))
            score_seconds += time.perf_counter() - started
            row = _category_metrics(labels, np.asarray(scores), heatmaps, masks)
            seed_rows.append(row)
            per_seed_category[seed].append(row)

        results[category] = {
            "available_train_normal_images": len(available_train),
            "train_normal_images": len(train),
            "test_images": len(test),
            "test_normal": int((labels == 0).sum()),
            "test_anomaly": int((labels == 1).sum()),
            "pixel_metric_images": len(masks),
            "memory_bank_tokens": int(min(memory_size, len(bank_tokens))),
            "candidate_tokens": int(len(bank_tokens)),
            **{key: _summary([row[key] for row in seed_rows]) for key in METRIC_KEYS},
            "per_seed": {
                str(seed): {key: round(value, 4) for key, value in row.items()}
                for seed, row in zip(seeds, seed_rows, strict=True)
            },
            "memory_build_seconds": round(train_seconds, 1),
            "latency_ms_per_image": round(
                (extract_seconds + score_seconds / len(seeds)) * 1000 / len(test), 1
            ),
        }
        if ckpt_file is not None:
            ckpt_file.write_text(
                json.dumps(
                    {
                        "signature": ckpt_signature,
                        "result": results[category],
                        "raw_per_seed": {
                            str(seed): row for seed, row in zip(seeds, seed_rows, strict=True)
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        log(f"{category}: image AUROC {results[category]['image_auroc']}")

    # Mean over categories for each seed, then mean/std over seeds.
    category_means = {
        key: [float(np.mean([row[key] for row in per_seed_category[seed]])) for seed in seeds]
        for key in METRIC_KEYS
    }
    from .provenance import file_sha256, provenance

    model_info: dict[str, Any] = {"name": "DINOv2 ViT-S/14 quantized ONNX, frozen"}
    if model_path is not None and Path(model_path).is_file():
        model_info["sha256"] = file_sha256(Path(model_path))
    return {
        "benchmark": f"VisA PCB {METHOD_NAME} (normal-only)",
        "method": METHOD_NAME,
        "dataset": "VisA (Visual Anomaly), Amazon Science",
        "licence": "CC BY 4.0",
        "dataset_layout": layout,
        "model": model_info,
        "protocol": {
            "tiles_per_side": tiles,
            "memory": f"seeded random subsample of {memory_size} normal patch tokens per category",
            "patch_score": "cosine distance to nearest memory token",
            "image_score": f"mean of top-{top_k} patch distances",
            "pixel_metrics": (
                f"all official test images (normal images use all-zero masks); "
                f"{pixel_size}x{pixel_size}; heatmap bilinear, mask NEAREST"
            ),
            "aupro": "max FPR 0.3, 256 quantile thresholds, linear interpolation at 0.3",
            "seeds": list(seeds),
            "train_limit": train_limit,
        },
        "categories": results,
        "mean": {key: _summary(category_means[key]) for key in METRIC_KEYS},
        "limitations": [
            "Random token subsample, last-layer DINOv2 tokens and no local aggregation: "
            "this is a kNN patch-memory baseline, not a faithful PatchCore reproduction.",
            f"Pixel metrics at {pixel_size}x{pixel_size}, not native mask resolution.",
            "Best pixel F1 threshold is selected on the evaluated set (diagnostic only).",
            "Seed spread reflects memory subsampling only; feature extraction is deterministic.",
            "Not factory performance.",
        ],
        "provenance": provenance(
            {
                "root": root,
                "model_path": model_path,
                "train_limit": train_limit,
                "test_limit": test_limit,
                "tiles": tiles,
                "memory_size": memory_size,
                "seeds": list(seeds),
                "pixel_size": pixel_size,
                "top_k": top_k,
                "categories": list(categories),
            }
        ),
    }
