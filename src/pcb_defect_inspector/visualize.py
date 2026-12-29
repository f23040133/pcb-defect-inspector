"""Visualization helpers for inspection results."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .detector import InspectionResult


def create_overlay(image: np.ndarray, result: InspectionResult) -> np.ndarray:
    """Blend a red anomaly heatmap and bounding boxes over a board image."""

    base = np.asarray(image)[..., :3].astype(np.float32)
    heat = np.clip(result.heatmap, 0, 1)
    overlay = base.copy()
    overlay[..., 0] = np.clip(base[..., 0] + heat * 190, 0, 255)
    overlay[..., 1] = np.clip(base[..., 1] * (1 - heat * 0.55), 0, 255)
    overlay[..., 2] = np.clip(base[..., 2] * (1 - heat * 0.55), 0, 255)

    rendered = Image.fromarray(overlay.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(rendered)
    for box in result.boxes:
        draw.rectangle(
            [box["x_min"], box["y_min"], box["x_max"], box["y_max"]],
            outline=(255, 64, 64),
            width=3,
        )
        label = f"{float(box['peak_score']):.2f}"
        draw.rectangle(
            [box["x_min"], max(0, int(box["y_min"]) - 18), int(box["x_min"]) + 42, box["y_min"]],
            fill=(255, 64, 64),
        )
        draw.text((int(box["x_min"]) + 4, max(0, int(box["y_min"]) - 15)), label, fill=(255, 255, 255))
    return np.asarray(rendered, dtype=np.uint8)
