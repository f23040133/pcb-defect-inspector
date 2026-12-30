"""Reference alignment utilities for photographed PCB images."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .transforms import _perspective_coefficients, translate_pair


def _grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    return array - float(array.mean())


def estimate_translation(
    image: np.ndarray, reference: np.ndarray
) -> tuple[int, int, float]:
    """Estimate integer translation with FFT phase correlation.

    Returns ``(dx, dy, response)`` where applying ``(dx, dy)`` to the
    inspected image aligns it toward the reference.
    """

    moving = _grayscale(image)
    fixed = _grayscale(reference)
    if moving.shape != fixed.shape:
        raise ValueError("Image and reference must have the same shape")
    height, width = moving.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    moving_fft = np.fft.fft2(moving * window)
    fixed_fft = np.fft.fft2(fixed * window)
    cross_power = moving_fft * np.conj(fixed_fft)
    cross_power /= np.maximum(np.abs(cross_power), 1e-12)
    correlation = np.fft.ifft2(cross_power).real
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    dy = int(peak_y if peak_y <= height // 2 else peak_y - height)
    dx = int(peak_x if peak_x <= width // 2 else peak_x - width)
    return dx, dy, float(correlation[peak_y, peak_x])


def align_to_reference(
    image: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Align an image to a reference by the estimated integer translation."""

    dx, dy, response = estimate_translation(image, reference)
    empty_mask = np.zeros(np.asarray(image).shape[:2], dtype=np.uint8)
    aligned, _ = translate_pair(image, empty_mask, dx, dy)
    return aligned, {"dx": dx, "dy": dy, "phase_response": response}


def perspective_correct(
    image: np.ndarray,
    corners: list[tuple[float, float]],
    output_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Warp four detected board corners to a rectangular reference view."""

    if len(corners) != 4:
        raise ValueError("Exactly four board corners are required")
    width, height = output_size
    target = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    coefficients = _perspective_coefficients(target, corners)
    rendered = Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).transform(
        output_size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(rendered, dtype=np.uint8)
