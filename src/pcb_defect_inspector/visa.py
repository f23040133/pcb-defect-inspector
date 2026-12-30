"""VisA PCB dataset discovery and summary utilities.

Supports both the original Amazon layout
(``pcb1/Data/Images/Normal|Anomaly`` + ``pcb1/Data/Masks/Anomaly``)
and the reorganised one-class layout
(``pcb1/train/good``, ``pcb1/test/good|bad``, ``pcb1/ground_truth/bad``).
The dataset itself is never bundled with this project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PCB_CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class VisASample:
    category: str
    split: str  # train | test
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


def _load_split_csv(root: Path) -> dict[str, tuple[str, str]]:
    """Map image filename -> (split, label) from official 1cls.csv if present."""
    import csv

    for candidate in (root / "split_csv" / "1cls.csv", root.parent / "split_csv" / "1cls.csv"):
        if not candidate.exists():
            continue
        mapping: dict[str, tuple[str, str]] = {}
        with candidate.open(newline="") as handle:
            for row in csv.DictReader(handle):
                values = {str(k).lower(): str(v) for k, v in row.items() if k}
                image = values.get("image") or values.get("filename") or ""
                split = values.get("split", "")
                label = values.get("label", "")
                if image and split:
                    obj = values.get("object", "")
                    mapping[f"{obj}/{Path(image).name}"] = (split, label)
        if mapping:
            return mapping
    return {}


def benchmark_visa_dino(
    root: Path,
    model_path: Path,
    *,
    train_limit: int = 200,
    test_limit: int | None = None,
    tiles: int = 2,
    memory_size: int = 4096,
    seed: int = 7,
) -> dict:
    """Normal-only DINOv2 PatchCore benchmark per VisA PCB category.

    Memory bank: seeded random coreset of L2-normalised DINOv2 patch tokens
    from normal training images of the same category. Image score is the
    mean of the top-16 patch distances. Pixel metrics use heatmaps/masks
    downsampled to 128x128; best pixel F1 is a diagnostic threshold chosen
    on the evaluated set and is labelled as such.
    """
    import time

    import numpy as np
    from PIL import Image

    from .dino_patchcore import DinoV2OnnxExtractor
    from .features import resize_heatmap
    from .metrics import aupro, average_precision, best_f1_threshold, roc_auc

    root = Path(root)
    samples = discover_visa_samples(root)
    split_map = _load_split_csv(root)
    if split_map:
        samples = [
            VisASample(
                s.category,
                split_map.get(f"{s.category}/{s.image.name}", (s.split, s.label))[0],
                "anomaly"
                if split_map.get(f"{s.category}/{s.image.name}", ("", s.label))[1]
                in {"anomaly", "bad", "1"}
                else s.label,
                s.image,
                s.mask,
            )
            for s in samples
        ]
    extractor = DinoV2OnnxExtractor(model_path, tiles=tiles)
    rng = np.random.default_rng(seed)

    def load_image(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    def tokens(path: Path) -> np.ndarray:
        values = extractor.extract(load_image(path)).values.reshape(-1, 384)
        return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)

    results: dict[str, dict] = {}
    for category in PCB_CATEGORIES:
        train = [
            s for s in samples
            if s.category == category and s.split == "train" and s.label == "normal"
        ][:train_limit]
        test = [s for s in samples if s.category == category and s.split == "test"]
        if test_limit:
            normals = [s for s in test if s.label == "normal"][: test_limit // 2]
            anomalies = [s for s in test if s.label == "anomaly"][: test_limit - len(normals)]
            test = normals + anomalies
        if not train or not test:
            continue
        bank = np.concatenate([tokens(s.image) for s in train], axis=0)
        if len(bank) > memory_size:
            bank = bank[rng.choice(len(bank), memory_size, replace=False)]
        labels, scores = [], []
        heatmaps, masks = [], []
        started = time.perf_counter()
        for sample in test:
            patch_tokens = tokens(sample.image)
            distances = 1.0 - (patch_tokens @ bank.T).max(axis=1)
            grid = int(round(np.sqrt(len(distances))))
            heatmap = resize_heatmap(distances.reshape(grid, grid), (128, 128))
            labels.append(1 if sample.label == "anomaly" else 0)
            scores.append(float(np.mean(np.sort(distances)[-16:])))
            if sample.label == "anomaly" and sample.mask is not None:
                with Image.open(sample.mask) as mask_image:
                    mask = np.asarray(mask_image.convert("L").resize((128, 128))) > 0
                heatmaps.append(heatmap)
                masks.append(mask)
        latency = (time.perf_counter() - started) / len(test) * 1000
        labels_array = np.asarray(labels)
        pixel_labels = np.concatenate([m.ravel() for m in masks])
        pixel_scores = np.concatenate([h.ravel() for h in heatmaps])
        best = best_f1_threshold(heatmaps, masks)
        results[category] = {
            "train_normal_images": len(train),
            "test_images": len(test),
            "test_normal": int((labels_array == 0).sum()),
            "test_anomaly": int((labels_array == 1).sum()),
            "memory_bank_tokens": int(len(bank)),
            "image_auroc": round(roc_auc(labels_array, np.asarray(scores)), 4),
            "image_ap": round(average_precision(labels_array, np.asarray(scores)), 4),
            "pixel_auroc": round(roc_auc(pixel_labels, pixel_scores), 4),
            "aupro": round(aupro(heatmaps, masks), 4),
            "best_pixel_f1_diagnostic": round(best["f1"], 4),
            "latency_ms_per_image": round(latency, 1),
        }
    mean = {}
    if results:
        for key in ("image_auroc", "image_ap", "pixel_auroc", "aupro", "best_pixel_f1_diagnostic"):
            mean[key] = round(float(np.mean([r[key] for r in results.values()])), 4)
    return {
        "benchmark": "VisA PCB DINOv2 PatchCore (normal-only)",
        "dataset": "VisA (Visual Anomaly), Amazon Science",
        "licence": "CC BY 4.0",
        "model": "DINOv2 ViT-S/14 quantized ONNX, frozen",
        "tiles_per_side": tiles,
        "memory": "seeded random coreset of normal patch tokens per category",
        "categories": results,
        "mean": mean,
        "limitations": [
            "Train normals limited per category as reported; test split is the official one-class split.",
            "Pixel metrics computed at 128x128; best pixel F1 threshold is diagnostic, not a deployment threshold.",
            "Not factory performance.",
        ],
    }
