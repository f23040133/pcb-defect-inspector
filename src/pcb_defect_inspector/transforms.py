"""Deterministic image/mask transformations for robustness experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class AugmentationConfig:
    """Camera and lighting perturbations applied to an image/mask pair."""

    brightness: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    noise_std: float = 0.0
    blur_radius: float = 0.0
    rotation_degrees: float = 0.0
    translate_x: int = 0
    translate_y: int = 0
    perspective: float = 0.0
    seed: int = 0


def _pil_image(image: np.ndarray) -> Image.Image:
    array = np.asarray(image)
    if array.ndim == 2:
        return Image.fromarray(array.astype(np.uint8), mode="L")
    return Image.fromarray(array[..., :3].astype(np.uint8), mode="RGB")


def adjust_lighting(
    image: np.ndarray,
    brightness: float = 1.0,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply brightness, contrast, and gamma changes to an RGB image."""

    if min(brightness, contrast, gamma) <= 0:
        raise ValueError("brightness, contrast, and gamma must be positive")
    rendered = _pil_image(image).convert("RGB")
    rendered = ImageEnhance.Brightness(rendered).enhance(brightness)
    rendered = ImageEnhance.Contrast(rendered).enhance(contrast)
    array = np.asarray(rendered, dtype=np.float32) / 255.0
    return np.clip(np.power(array, gamma) * 255.0, 0, 255).astype(np.uint8)


def add_gaussian_noise(image: np.ndarray, std: float, seed: int = 0) -> np.ndarray:
    """Add deterministic Gaussian sensor noise measured in pixel units."""

    if std < 0:
        raise ValueError("noise std cannot be negative")
    rng = np.random.default_rng(seed)
    noisy = np.asarray(image, dtype=np.float32) + rng.normal(
        0, std, size=np.asarray(image).shape
    )
    return np.clip(noisy, 0, 255).astype(np.uint8)


def translate_pair(
    image: np.ndarray, mask: np.ndarray, dx: int, dy: int
) -> tuple[np.ndarray, np.ndarray]:
    """Translate an image and mask with edge-filled image borders."""

    def shift(array: np.ndarray, fill: str) -> np.ndarray:
        pad_width = [(abs(dy), abs(dy)), (abs(dx), abs(dx))]
        if array.ndim == 3:
            pad_width.append((0, 0))
        padded = np.pad(array, tuple(pad_width), mode=fill)  # type: ignore[call-overload]
        height, width = array.shape[:2]
        start_y = abs(dy) + dy
        start_x = abs(dx) + dx
        return padded[start_y : start_y + height, start_x : start_x + width].copy()

    return shift(np.asarray(image), "edge"), shift(np.asarray(mask), "constant")


def rotate_pair(
    image: np.ndarray, mask: np.ndarray, degrees: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate an image/mask pair around the centre without changing size."""

    rendered = _pil_image(image).convert("RGB").rotate(
        degrees, resample=Image.Resampling.BILINEAR, expand=False
    )
    rendered_mask = _pil_image(mask).convert("L").rotate(
        degrees, resample=Image.Resampling.NEAREST, expand=False
    )
    return np.asarray(rendered, dtype=np.uint8), np.asarray(rendered_mask, dtype=np.uint8)


def _perspective_coefficients(
    target: list[tuple[float, float]], source: list[tuple[float, float]]
) -> list[float]:
    matrix = []
    for (x, y), (u, v) in zip(target, source, strict=False):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    coefficients = np.linalg.solve(
        np.asarray(matrix, dtype=np.float64),
        np.asarray(source, dtype=np.float64).reshape(-1),
    )
    return coefficients.tolist()


def perspective_pair(
    image: np.ndarray, mask: np.ndarray, strength: float
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a small symmetric perspective warp to an image/mask pair."""

    if not 0 <= strength < 0.25:
        raise ValueError("perspective strength must be in [0, 0.25)")
    height, width = np.asarray(mask).shape[:2]
    inset_x, inset_y = width * strength, height * strength
    source = [(0, 0), (width, 0), (width, height), (0, height)]
    target = [
        (inset_x, inset_y),
        (width - inset_x, inset_y * 0.35),
        (width - inset_x * 0.35, height - inset_y),
        (inset_x * 0.35, height - inset_y * 0.35),
    ]
    coefficients = _perspective_coefficients(target, source)
    rendered = _pil_image(image).convert("RGB").transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BILINEAR,
    )
    rendered_mask = _pil_image(mask).convert("L").transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.NEAREST,
    )
    return np.asarray(rendered, dtype=np.uint8), np.asarray(rendered_mask, dtype=np.uint8)


def augment_pair(
    image: np.ndarray, mask: np.ndarray, config: AugmentationConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a complete deterministic augmentation configuration."""

    augmented = adjust_lighting(
        image,
        brightness=config.brightness,
        contrast=config.contrast,
        gamma=config.gamma,
    )
    augmented_mask = np.asarray(mask, dtype=np.uint8).copy()
    if config.blur_radius > 0:
        augmented = np.asarray(
            _pil_image(augmented).filter(ImageFilter.GaussianBlur(config.blur_radius)),
            dtype=np.uint8,
        )
    if config.noise_std > 0:
        augmented = add_gaussian_noise(augmented, config.noise_std, seed=config.seed)
    if config.translate_x or config.translate_y:
        augmented, augmented_mask = translate_pair(
            augmented, augmented_mask, config.translate_x, config.translate_y
        )
    if config.rotation_degrees:
        augmented, augmented_mask = rotate_pair(
            augmented, augmented_mask, config.rotation_degrees
        )
    if config.perspective:
        augmented, augmented_mask = perspective_pair(
            augmented, augmented_mask, config.perspective
        )
    return augmented, augmented_mask
