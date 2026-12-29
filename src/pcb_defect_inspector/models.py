"""Learning-based anomaly baselines trained only on normal boards.

The implementations are intentionally compact and dependency-light:
PatchCore-lite uses a greedy coreset memory bank, PaDiM models each patch
position with a regularised Gaussian, and the prototype inspector scores the
residual to learned normal prototypes in the spirit of INP-Former.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

import numpy as np

from .detector import InspectionResult, connected_boxes, topk_score
from .features import PatchFeatures, extract_patch_features, resize_heatmap

FeatureExtractor = Callable[[np.ndarray], PatchFeatures]


def _default_extractor(patch_size: int) -> FeatureExtractor:
    return lambda image: extract_patch_features(image, patch_size=patch_size)


class NormalOnlyInspector(ABC):
    """Common fit/calibrate/inspect interface for normal-only baselines."""

    name = "normal-only"

    def __init__(
        self,
        patch_size: int = 16,
        feature_extractor: FeatureExtractor | None = None,
    ):
        self.patch_size = patch_size
        self.feature_extractor = feature_extractor or _default_extractor(patch_size)
        self.threshold_: float | None = None
        self.scale_: float = 1.0
        self.grid_shape_: tuple[int, int] | None = None

    def _features(self, image: np.ndarray) -> PatchFeatures:
        return self.feature_extractor(image)

    @abstractmethod
    def _fit_features(self, features: list[PatchFeatures]) -> None:
        raise NotImplementedError

    @abstractmethod
    def _score_grid(self, features: PatchFeatures) -> np.ndarray:
        raise NotImplementedError

    def fit(self, normal_images: Iterable[np.ndarray]) -> "NormalOnlyInspector":
        images = list(normal_images)
        if len(images) < 2:
            raise ValueError("At least two normal images are required")
        features = [self._features(image) for image in images]
        self.grid_shape_ = features[0].grid_shape
        if any(item.grid_shape != self.grid_shape_ for item in features):
            raise ValueError("All training images must produce the same patch grid")
        self._fit_features(features)
        raw_scores = []
        for item in features:
            grid = self._score_grid(item)
            heatmap = resize_heatmap(grid, item.image_shape)
            raw_scores.append(topk_score(heatmap, k=256))
        self.scale_ = max(float(np.percentile(raw_scores, 95)), 1e-6)
        calibrated = np.asarray(raw_scores) / self.scale_
        self.threshold_ = float(
            max(np.percentile(calibrated, 95) * 1.25, calibrated.mean() + 3 * calibrated.std(), 0.35)
        )
        return self

    def inspect(
        self, image: np.ndarray, threshold: float | None = None
    ) -> InspectionResult:
        if self.threshold_ is None:
            raise RuntimeError(f"{self.name} must be fitted before inspection")
        features = self._features(image)
        raw_grid = self._score_grid(features)
        calibrated = resize_heatmap(raw_grid, features.image_shape) / self.scale_
        heatmap = np.clip(calibrated, 0, 1).astype(np.float32)
        # Keep the image score unclipped so strong anomalies remain rankable;
        # only the display heatmap is clipped to [0, 1].
        score = topk_score(calibrated, k=256)
        chosen_threshold = self.threshold_ if threshold is None else threshold
        boxes = connected_boxes(
            heatmap >= min(chosen_threshold, 0.95), heatmap, min_area=40, max_boxes=12
        )
        verdict = "defect" if boxes and score >= chosen_threshold else "normal"
        return InspectionResult(
            score=float(score),
            verdict=verdict,
            heatmap=heatmap,
            boxes=boxes,
            threshold=float(chosen_threshold),
        )


class PatchCoreLite(NormalOnlyInspector):
    """Greedy-coreset patch memory bank with nearest-neighbour scoring."""

    name = "patchcore-lite"

    def __init__(
        self,
        patch_size: int = 16,
        max_memory: int = 512,
        feature_extractor: FeatureExtractor | None = None,
    ):
        super().__init__(patch_size, feature_extractor)
        self.max_memory = max_memory
        self.memory_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _standardise(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.std_

    def _fit_features(self, features: list[PatchFeatures]) -> None:
        bank = np.concatenate([item.flattened() for item in features], axis=0)
        self.mean_ = bank.mean(axis=0)
        self.std_ = np.maximum(bank.std(axis=0), 1e-5)
        bank = self._standardise(bank).astype(np.float32)
        if len(bank) <= self.max_memory:
            self.memory_ = bank
            return
        # Greedy k-centre coreset: repeatedly add the patch farthest from the
        # current memory bank. This is the PatchCore-lite approximation.
        centre = bank.mean(axis=0)
        first = int(np.argmin(np.sum((bank - centre) ** 2, axis=1)))
        selected = [first]
        min_distances = np.sum((bank - bank[first]) ** 2, axis=1)
        while len(selected) < self.max_memory:
            nxt = int(np.argmax(min_distances))
            selected.append(nxt)
            distances = np.sum((bank - bank[nxt]) ** 2, axis=1)
            min_distances = np.minimum(min_distances, distances)
        self.memory_ = bank[selected]

    def _score_grid(self, features: PatchFeatures) -> np.ndarray:
        if self.memory_ is None:
            raise RuntimeError("PatchCoreLite is not fitted")
        values = self._standardise(features.flattened()).astype(np.float32)
        # Chunked distances keep memory bounded for large boards.
        scores = []
        for start in range(0, len(values), 256):
            chunk = values[start : start + 256]
            distances = np.sum(
                (chunk[:, None, :] - self.memory_[None, :, :]) ** 2, axis=2
            )
            scores.append(np.sqrt(np.min(distances, axis=1)))
        return np.concatenate(scores).reshape(features.grid_shape)


class PaDiMInspector(NormalOnlyInspector):
    """Per-position Gaussian feature model with shrinkage covariance."""

    name = "padim"

    def __init__(
        self,
        patch_size: int = 16,
        shrinkage: float = 0.15,
        feature_extractor: FeatureExtractor | None = None,
    ):
        super().__init__(patch_size, feature_extractor)
        self.shrinkage = shrinkage
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    def _fit_features(self, features: list[PatchFeatures]) -> None:
        stacked = np.stack([item.values for item in features], axis=0).astype(np.float64)
        self.mean_ = stacked.mean(axis=0)
        centred = stacked - self.mean_[None]
        grid_h, grid_w, dim = self.mean_.shape
        precision = np.empty((grid_h, grid_w, dim, dim), dtype=np.float64)
        for y in range(grid_h):
            for x in range(grid_w):
                covariance = np.cov(centred[:, y, x], rowvar=False)
                covariance = np.atleast_2d(covariance)
                target = np.eye(dim) * max(float(np.trace(covariance) / dim), 1e-5)
                regularised = (
                    (1 - self.shrinkage) * covariance
                    + self.shrinkage * target
                    + np.eye(dim) * 1e-5
                )
                precision[y, x] = np.linalg.pinv(regularised)
        self.precision_ = precision

    def _score_grid(self, features: PatchFeatures) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("PaDiMInspector is not fitted")
        if features.values.shape != self.mean_.shape:
            raise ValueError("Inspection image grid differs from training grid")
        delta = features.values.astype(np.float64) - self.mean_
        distances = np.einsum("hwi,hwij,hwj->hw", delta, self.precision_, delta)
        return np.sqrt(np.maximum(distances, 0)).astype(np.float32)


class PrototypeInspector(NormalOnlyInspector):
    """INP-inspired normal-prototype residual baseline.

    Normal patch descriptors are clustered into intrinsic normal prototypes.
    A patch is anomalous when it cannot be reconstructed well by its nearest
    prototype; the residual magnitude forms the anomaly map.
    """

    name = "prototype-residual"

    def __init__(
        self,
        patch_size: int = 16,
        prototypes: int = 32,
        iterations: int = 40,
        feature_extractor: FeatureExtractor | None = None,
    ):
        super().__init__(patch_size, feature_extractor)
        self.prototype_count = prototypes
        self.iterations = iterations
        self.prototypes_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _standardise(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.std_

    def _fit_features(self, features: list[PatchFeatures]) -> None:
        bank = np.concatenate([item.flattened() for item in features], axis=0)
        self.mean_ = bank.mean(axis=0)
        self.std_ = np.maximum(bank.std(axis=0), 1e-5)
        bank = self._standardise(bank).astype(np.float32)
        count = min(self.prototype_count, len(bank))
        # Deterministic farthest-point initialisation.
        selected = [int(np.argmin(np.sum((bank - bank.mean(axis=0)) ** 2, axis=1)))]
        min_distances = np.sum((bank - bank[selected[0]]) ** 2, axis=1)
        while len(selected) < count:
            nxt = int(np.argmax(min_distances))
            selected.append(nxt)
            min_distances = np.minimum(
                min_distances, np.sum((bank - bank[nxt]) ** 2, axis=1)
            )
        prototypes = bank[selected].copy()
        for _ in range(self.iterations):
            distances = np.sum((bank[:, None, :] - prototypes[None, :, :]) ** 2, axis=2)
            assignments = np.argmin(distances, axis=1)
            updated = prototypes.copy()
            for index in range(count):
                members = bank[assignments == index]
                if len(members):
                    updated[index] = members.mean(axis=0)
            if np.allclose(updated, prototypes):
                prototypes = updated
                break
            prototypes = updated
        self.prototypes_ = prototypes

    def _score_grid(self, features: PatchFeatures) -> np.ndarray:
        if self.prototypes_ is None:
            raise RuntimeError("PrototypeInspector is not fitted")
        values = self._standardise(features.flattened()).astype(np.float32)
        distances = np.sum(
            (values[:, None, :] - self.prototypes_[None, :, :]) ** 2, axis=2
        )
        return np.sqrt(np.min(distances, axis=1)).reshape(features.grid_shape)


def build_baselines(patch_size: int = 16) -> dict[str, NormalOnlyInspector]:
    """Create the three normal-only baselines used in the benchmark."""

    return {
        "patchcore_lite": PatchCoreLite(patch_size=patch_size),
        "padim": PaDiMInspector(patch_size=patch_size),
        "prototype_residual": PrototypeInspector(patch_size=patch_size),
    }
