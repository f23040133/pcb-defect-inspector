"""Patch features and frozen Vision Transformer feature adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PatchFeatures:
    """Patch descriptors arranged as a spatial grid."""

    values: np.ndarray  # grid_h x grid_w x feature_dim
    patch_size: int
    image_shape: tuple[int, int]

    @property
    def grid_shape(self) -> tuple[int, int]:
        return int(self.values.shape[0]), int(self.values.shape[1])

    def flattened(self) -> np.ndarray:
        return self.values.reshape(-1, self.values.shape[2])


def extract_patch_features(image: np.ndarray, patch_size: int = 16) -> PatchFeatures:
    """Extract transparent colour, texture, and edge descriptors per patch.

    These descriptors let PatchCore-lite, PaDiM, and prototype baselines run
    without a deep-learning dependency. They are not presented as a substitute
    for pretrained ViT features; the adapter below supports that comparison.
    """

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("Expected an HxW or HxWx3 image")
    if patch_size < 4:
        raise ValueError("patch_size must be at least 4")
    rgb = array[..., :3].astype(np.float32) / 255.0
    height, width = rgb.shape[:2]
    grid_h = max(1, height // patch_size)
    grid_w = max(1, width // patch_size)
    cropped = rgb[: grid_h * patch_size, : grid_w * patch_size]
    patches = cropped.reshape(grid_h, patch_size, grid_w, patch_size, 3)
    patches = patches.transpose(0, 2, 1, 3, 4)

    mean = patches.mean(axis=(2, 3))
    std = patches.std(axis=(2, 3))
    luminance = patches.mean(axis=4)
    grad_x = np.abs(np.diff(luminance, axis=3)).mean(axis=(2, 3))[..., None]
    grad_y = np.abs(np.diff(luminance, axis=2)).mean(axis=(2, 3))[..., None]
    centre = luminance[
        :, :, patch_size // 4 : 3 * patch_size // 4, patch_size // 4 : 3 * patch_size // 4
    ].mean(axis=(2, 3))[..., None]
    border_mean = luminance.mean(axis=(2, 3))[..., None]
    dark_fraction = (luminance < 0.18).mean(axis=(2, 3))[..., None]
    bright_fraction = (luminance > 0.78).mean(axis=(2, 3))[..., None]
    colour_range = (patches.max(axis=(2, 3)) - patches.min(axis=(2, 3)))
    values = np.concatenate(
        [
            mean,
            std,
            colour_range,
            grad_x,
            grad_y,
            np.abs(centre - border_mean),
            dark_fraction,
            bright_fraction,
        ],
        axis=2,
    ).astype(np.float32)
    return PatchFeatures(values=values, patch_size=patch_size, image_shape=(height, width))


def resize_heatmap(grid: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Resize a patch score grid to image resolution with bilinear interpolation."""

    height, width = image_shape
    rendered = Image.fromarray(np.asarray(grid, dtype=np.float32), mode="F").resize(
        (width, height), resample=Image.Resampling.BILINEAR
    )
    return np.asarray(rendered, dtype=np.float32)


class FrozenViTFeatureExtractor:
    """Adapter for frozen ViT patch-token extraction.

    Pass any callable encoder that accepts an ``HxWx3`` uint8 image and returns
    patch tokens as ``grid_h x grid_w x dim`` or ``tokens x dim``. For a
    square token sequence, the grid is inferred. ``from_timm`` provides the
    optional PyTorch/timm route without making either a core dependency.
    """

    def __init__(self, encoder: Callable[[np.ndarray], np.ndarray], patch_size: int = 16):
        self.encoder = encoder
        self.patch_size = patch_size

    def extract(self, image: np.ndarray) -> PatchFeatures:
        tokens = np.asarray(self.encoder(np.asarray(image)), dtype=np.float32)
        height, width = np.asarray(image).shape[:2]
        if tokens.ndim == 2:
            grid = int(round(np.sqrt(tokens.shape[0])))
            if grid * grid != tokens.shape[0]:
                raise ValueError("Token sequence is not square; return a spatial grid")
            tokens = tokens.reshape(grid, grid, tokens.shape[1])
        if tokens.ndim != 3:
            raise ValueError("Encoder must return patch tokens as HxWxD or NxD")
        return PatchFeatures(
            values=tokens,
            patch_size=max(1, height // tokens.shape[0]),
            image_shape=(height, width),
        )

    @classmethod
    def from_timm(
        cls, model_name: str = "vit_small_patch16_224.dino", device: str = "cpu"
    ) -> FrozenViTFeatureExtractor:
        """Create a frozen timm ViT extractor when optional deps are installed."""

        try:
            import timm
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Install optional dependencies with: pip install 'pcb-defect-inspector[vit]'"
            ) from exc

        from typing import Any

        model: Any = timm.create_model(model_name, pretrained=True, num_classes=0)
        model.eval().to(device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        def encode(image: np.ndarray) -> np.ndarray:
            rendered = Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).resize(
                (224, 224), resample=Image.Resampling.BILINEAR
            )
            array = np.asarray(rendered, dtype=np.float32) / 255.0
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = torch.from_numpy(((array - mean) / std).transpose(2, 0, 1)[None])
            with torch.no_grad():
                features = model.forward_features(tensor.to(device))
            tokens = features[0, 1:].detach().cpu().numpy()
            grid = int(round(np.sqrt(tokens.shape[0])))
            return tokens.reshape(grid, grid, tokens.shape[1])

        return cls(encode)
