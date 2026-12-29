"""Versioned synthetic dataset export and real-dataset validation."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .synthetic import DEFECT_TYPES, generate_pcb
from .transforms import AugmentationConfig, augment_pair

DATASET_VERSION = "synthetic-pcb-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _mask_bbox(mask: np.ndarray) -> list[int] | None:
    if not np.any(mask):
        return None
    ys, xs = np.where(mask > 0)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _yolo_line(category_id: int, bbox: list[int], width: int, height: int) -> str:
    x_min, y_min, x_max, y_max = bbox
    centre_x = ((x_min + x_max) / 2) / width
    centre_y = ((y_min + y_max) / 2) / height
    box_width = (x_max - x_min + 1) / width
    box_height = (y_max - y_min + 1) / height
    return (
        f"{category_id} {centre_x:.6f} {centre_y:.6f} "
        f"{box_width:.6f} {box_height:.6f}\n"
    )


def export_synthetic_dataset(
    output_dir: Path,
    samples_per_class: dict[str, int] | None = None,
    seed_start: int = 10_000,
    width: int = 640,
    height: int = 480,
    augment_validation: bool = True,
) -> dict[str, object]:
    """Export deterministic train/validation/test data in COCO and YOLO form.

    ``samples_per_class`` counts examples per class in each split. Classes are
    ``normal`` plus the four defect families. Seeds are disjoint across splits.
    """

    counts = samples_per_class or {"train": 40, "validation": 10, "test": 10}
    if set(counts) != {"train", "validation", "test"} or any(
        value <= 0 for value in counts.values()
    ):
        raise ValueError("samples_per_class must define positive train/validation/test counts")

    output_dir = Path(output_dir)
    categories = [
        {"id": index, "name": defect, "supercategory": "pcb_defect"}
        for index, defect in enumerate(DEFECT_TYPES)
    ]
    manifest: list[dict[str, object]] = []
    split_offsets = {"train": 0, "validation": 100_000, "test": 200_000}

    for split, per_class in counts.items():
        image_dir = output_dir / split / "images"
        mask_dir = output_dir / split / "masks"
        label_dir = output_dir / split / "labels"
        for directory in (image_dir, mask_dir, label_dir):
            directory.mkdir(parents=True, exist_ok=True)
        coco_images: list[dict[str, object]] = []
        coco_annotations: list[dict[str, object]] = []
        image_id = 1
        annotation_id = 1

        classes: list[str | None] = [None, *DEFECT_TYPES]
        for class_index, defect in enumerate(classes):
            for sample_index in range(per_class):
                seed = (
                    seed_start
                    + split_offsets[split]
                    + class_index * 10_000
                    + sample_index
                )
                sample = generate_pcb(
                    seed=seed, width=width, height=height, defect=defect
                )
                image, mask = sample.image, sample.mask
                augmentation = "none"
                if split == "validation" and augment_validation:
                    config = AugmentationConfig(
                        brightness=1.0 + ((sample_index % 3) - 1) * 0.08,
                        contrast=1.0 + ((sample_index % 2) * 0.08),
                        noise_std=2.0,
                        rotation_degrees=float((sample_index % 3) - 1),
                        seed=seed,
                    )
                    image, mask = augment_pair(image, mask, config)
                    augmentation = "lighting+noise+small-rotation"

                label = defect or "normal"
                stem = f"{split}_{label}_{sample_index:04d}_seed{seed}"
                image_path = image_dir / f"{stem}.png"
                mask_path = mask_dir / f"{stem}.png"
                label_path = label_dir / f"{stem}.txt"
                Image.fromarray(image).save(image_path)
                Image.fromarray(mask).save(mask_path)
                bbox = _mask_bbox(mask)
                if defect is not None and bbox is not None:
                    category_id = DEFECT_TYPES.index(defect)
                    label_path.write_text(
                        _yolo_line(category_id, bbox, width, height),
                        encoding="utf-8",
                    )
                    coco_annotations.append(
                        {
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": [
                                bbox[0],
                                bbox[1],
                                bbox[2] - bbox[0] + 1,
                                bbox[3] - bbox[1] + 1,
                            ],
                            "area": int(np.count_nonzero(mask)),
                            "iscrowd": 0,
                        }
                    )
                    annotation_id += 1
                else:
                    label_path.write_text("", encoding="utf-8")

                coco_images.append(
                    {
                        "id": image_id,
                        "file_name": image_path.name,
                        "width": width,
                        "height": height,
                        "label": label,
                        "seed": seed,
                    }
                )
                manifest.append(
                    {
                        "split": split,
                        "file_name": image_path.name,
                        "label": label,
                        "seed": seed,
                        "augmentation": augmentation,
                        "mask_pixels": int(np.count_nonzero(mask)),
                        "image_sha256": _sha256(image_path),
                        "mask_sha256": _sha256(mask_path),
                    }
                )
                image_id += 1

        coco = {
            "info": {
                "description": "PCB Defect Inspector synthetic dataset",
                "version": DATASET_VERSION,
                "split": split,
            },
            "licenses": [],
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": categories,
        }
        (output_dir / split / "annotations_coco.json").write_text(
            json.dumps(coco, indent=2) + "\n", encoding="utf-8"
        )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (output_dir / "classes.txt").write_text(
        "\n".join(DEFECT_TYPES) + "\n", encoding="utf-8"
    )
    summary: dict[str, object] = {
        "dataset_version": DATASET_VERSION,
        "output_dir": str(output_dir),
        "image_size": [width, height],
        "samples_per_class": counts,
        "total_images": len(manifest),
        "label_counts": dict(Counter(str(row["label"]) for row in manifest)),
        "formats": ["PNG masks", "COCO JSON", "YOLO labels", "CSV manifest"],
        "warning": "Synthetic data; not a substitute for real PCB validation.",
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "DATASET_CARD.md").write_text(
        "# Synthetic PCB Dataset Card\n\n"
        f"- Version: `{DATASET_VERSION}`\n"
        f"- Images: {len(manifest)}\n"
        f"- Size: {width}x{height}\n"
        "- Classes: normal, missing component, solder bridge, scratch, burn mark\n"
        "- Annotations: pixel masks, COCO boxes, YOLO boxes\n"
        "- Splits use disjoint generator seeds.\n"
        "- Limitation: synthetic appearance and defect geometry do not establish "
        "real-world performance.\n",
        encoding="utf-8",
    )
    return summary


def validate_real_dataset(root: Path) -> dict[str, object]:
    """Validate the documented real-PCB dataset layout without modifying it.

    Expected layout::

        root/images/*.png|jpg
        root/masks/<same-stem>.png
        root/metadata.csv  (file_name,label,board_id,split,consent)
    """

    root = Path(root)
    image_dir, mask_dir = root / "images", root / "masks"
    metadata_path = root / "metadata.csv"
    errors: list[str] = []
    warnings: list[str] = []
    if not image_dir.is_dir():
        errors.append("Missing images/ directory")
    if not mask_dir.is_dir():
        errors.append("Missing masks/ directory")
    if not metadata_path.is_file():
        errors.append("Missing metadata.csv")
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    images = {
        path.stem: path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    masks = {path.stem: path for path in mask_dir.glob("*.png")}
    for stem in sorted(set(images) - set(masks)):
        errors.append(f"Missing mask for {images[stem].name}")
    for stem in sorted(set(masks) - set(images)):
        errors.append(f"Mask has no image: {masks[stem].name}")

    hashes: dict[str, str] = {}
    for stem, image_path in images.items():
        digest = _sha256(image_path)
        if digest in hashes:
            warnings.append(f"Duplicate image content: {image_path.name} and {hashes[digest]}")
        hashes[digest] = image_path.name
        if stem in masks:
            with Image.open(image_path) as image, Image.open(masks[stem]) as mask:
                if image.size != mask.size:
                    errors.append(f"Size mismatch for {image_path.name}: {image.size} vs {mask.size}")

    with metadata_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"file_name", "label", "board_id", "split", "consent"}
    if not rows or not required.issubset(rows[0]):
        errors.append(f"metadata.csv must contain columns: {sorted(required)}")
        rows = []
    metadata_names = {row["file_name"] for row in rows}
    image_names = {path.name for path in images.values()}
    for name in sorted(image_names - metadata_names):
        errors.append(f"Missing metadata row for {name}")
    for row in rows:
        if row.get("consent", "").strip().lower() not in {"yes", "true", "1"}:
            errors.append(f"Consent not confirmed for {row.get('file_name')}")
        if row.get("split") not in {"train", "validation", "test"}:
            errors.append(f"Invalid split for {row.get('file_name')}: {row.get('split')}")

    board_splits: dict[str, set[str]] = {}
    for row in rows:
        board_splits.setdefault(row["board_id"], set()).add(row["split"])
    leaked = [board for board, splits in board_splits.items() if len(splits) > 1]
    if leaked:
        errors.append(f"Board leakage across splits: {sorted(leaked)}")

    return {
        "valid": not errors,
        "images": len(images),
        "masks": len(masks),
        "metadata_rows": len(rows),
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "errors": errors,
        "warnings": warnings,
    }
