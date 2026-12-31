"""NumPy-only defect crop classifier for DeepPCB-style candidates.

The classifier receives aligned test/template crops and predicts background
plus six DeepPCB defect classes. It is deliberately dependency-light so the
project can train and run it without PyTorch or scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLASS_NAMES = (
    "background",
    "open",
    "short",
    "mousebite",
    "spur",
    "copper",
    "pin-hole",
)


def _crop(image: np.ndarray, box: dict[str, Any], size: int = 64) -> np.ndarray:
    x_min = max(0, int(box["x_min"]))
    y_min = max(0, int(box["y_min"]))
    x_max = min(image.shape[1] - 1, int(box["x_max"]))
    y_max = min(image.shape[0] - 1, int(box["y_max"]))
    patch = image[y_min : y_max + 1, x_min : x_max + 1]
    if patch.size == 0:
        patch = np.zeros((1, 1, 3), dtype=np.uint8)
    return np.asarray(
        Image.fromarray(patch).resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0


def crop_features(
    image: np.ndarray,
    template: np.ndarray,
    box: dict[str, Any],
    heatmap: np.ndarray | None = None,
) -> np.ndarray:
    """Extract transparent appearance/difference features from one candidate."""

    test = _crop(image, box)
    reference = _crop(template, box)
    signed = test.mean(axis=2) - reference.mean(axis=2)
    absolute = np.abs(signed)
    test_gray = test.mean(axis=2)
    ref_gray = reference.mean(axis=2)

    def stats(values: np.ndarray) -> list[float]:
        return [
            float(values.mean()),
            float(values.std()),
            float(np.quantile(values, 0.1)),
            float(np.quantile(values, 0.5)),
            float(np.quantile(values, 0.9)),
            float(values.max()),
        ]

    features: list[float] = []
    features += stats(signed)
    features += stats(absolute)
    features += stats(test_gray)
    features += stats(ref_gray)
    for threshold in (0.05, 0.15, 0.3, 0.5, 0.8):
        features.append(float(np.mean(absolute >= threshold)))
        features.append(float(np.mean(signed >= threshold)))
        features.append(float(np.mean(signed <= -threshold)))

    # Centre/border and quadrant summaries preserve coarse defect location.
    centre = absolute[16:48, 16:48]
    border_mask = np.ones_like(absolute, dtype=bool)
    border_mask[16:48, 16:48] = False
    features += [float(centre.mean()), float(absolute[border_mask].mean())]
    for y0 in (0, 32):
        for x0 in (0, 32):
            features.append(float(absolute[y0 : y0 + 32, x0 : x0 + 32].mean()))
            features.append(float(signed[y0 : y0 + 32, x0 : x0 + 32].mean()))

    # Gradient summaries distinguish trace breaks/bridges from uniform shifts.
    for values in (test_gray, ref_gray, signed):
        gy, gx = np.gradient(values)
        magnitude = np.sqrt(gx * gx + gy * gy)
        features += stats(magnitude)
        features += [float(np.abs(gx).mean()), float(np.abs(gy).mean())]

    # 8x8 signed/absolute difference maps retain the defect shape.
    signed_small = signed.reshape(8, 8, 8, 8).mean(axis=(1, 3))
    absolute_small = absolute.reshape(8, 8, 8, 8).mean(axis=(1, 3))
    features += signed_small.ravel().tolist()
    features += absolute_small.ravel().tolist()

    if heatmap is not None:
        heat = _crop(
            np.repeat((np.clip(heatmap, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2),
            box,
        ).mean(axis=2)
        features += stats(heat)
    else:
        features += [0.0] * 6

    width = max(1, int(box["x_max"]) - int(box["x_min"]) + 1)
    height = max(1, int(box["y_max"]) - int(box["y_min"]) + 1)
    features += [width / 640.0, height / 640.0, width / height]
    return np.asarray(features, dtype=np.float32)


@dataclass
class SoftmaxClassifier:
    weights: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    class_names: tuple[str, ...] = CLASS_NAMES
    keep_threshold: float = 0.5

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float32) - self.mean) / self.scale
        logits = x @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            weights=self.weights,
            bias=self.bias,
            mean=self.mean,
            scale=self.scale,
            class_names=np.asarray(self.class_names),
            keep_threshold=np.asarray(self.keep_threshold, dtype=np.float32),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> SoftmaxClassifier:
        with np.load(path, allow_pickle=False) as data:
            keep_threshold = (
                float(data["keep_threshold"]) if "keep_threshold" in data else 0.5
            )
            return cls(
                weights=data["weights"],
                bias=data["bias"],
                mean=data["mean"],
                scale=data["scale"],
                class_names=tuple(str(x) for x in data["class_names"]),
                keep_threshold=keep_threshold,
            )


def train_softmax_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 500,
    learning_rate: float = 0.08,
    l2: float = 1e-4,
    seed: int = 42,
) -> SoftmaxClassifier:
    """Train class-balanced multinomial logistic regression with Adam."""

    x_raw = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    if x_raw.ndim != 2 or len(x_raw) != len(y) or len(y) == 0:
        raise ValueError("features and labels must be aligned and non-empty")
    mean = x_raw.mean(axis=0)
    scale = x_raw.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x = (x_raw - mean) / scale
    classes = len(CLASS_NAMES)
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.01, size=(x.shape[1], classes)).astype(np.float32)
    bias = np.zeros(classes, dtype=np.float32)
    counts = np.bincount(y, minlength=classes).astype(np.float32)
    class_weight = np.where(counts > 0, len(y) / (classes * np.maximum(counts, 1)), 0)
    sample_weight = class_weight[y]
    sample_weight /= sample_weight.mean()
    one_hot = np.eye(classes, dtype=np.float32)[y]

    m_w = np.zeros_like(weights)
    v_w = np.zeros_like(weights)
    m_b = np.zeros_like(bias)
    v_b = np.zeros_like(bias)
    for step in range(1, epochs + 1):
        logits = x @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        delta = (probs - one_hot) * sample_weight[:, None] / len(y)
        grad_w = x.T @ delta + l2 * weights
        grad_b = delta.sum(axis=0)
        for param, grad, m, v in (
            (weights, grad_w, m_w, v_w),
            (bias, grad_b, m_b, v_b),
        ):
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9**step)
            v_hat = v / (1 - 0.999**step)
            param[:] -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
    return SoftmaxClassifier(weights, bias, mean, scale)


def classifier_report(
    classifier: SoftmaxClassifier, features: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    probs = classifier.predict_proba(features)
    predicted = probs.argmax(axis=1)
    labels = np.asarray(labels)
    per_class = {}
    for class_id, name in enumerate(classifier.class_names):
        mask = labels == class_id
        per_class[name] = {
            "support": int(mask.sum()),
            "accuracy": round(float(np.mean(predicted[mask] == class_id)), 6)
            if mask.any()
            else None,
        }
    return {
        "samples": int(len(labels)),
        "accuracy": round(float(np.mean(predicted == labels)), 6),
        "per_class": per_class,
    }
