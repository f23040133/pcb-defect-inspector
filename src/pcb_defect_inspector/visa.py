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
