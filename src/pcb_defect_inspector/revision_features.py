"""Phase C feature-space ECO-conditioned verifiers and registration-ablation benchmark.

Addresses the Phase B failure mode where pixel-space reference subtraction
collapsed under camera rotation, perspective warp, and lighting jitter:

1. ``photometric_normalise`` + ``shift_tolerant_rgb_diff`` remove global
   brightness/contrast shifts and 1-px registration edge halos.
2. ``DinoV2ECOVerifier`` uses frozen quantized DINOv2 ViT-S/14 ONNX patch tokens
   with shift-tolerant cosine distance, per-change-type token-diff coresets, and
   an ECO-conditioned 5-class entry head.
3. ``SiameseECOVerifier`` trains a compact (~74K-param) PyTorch two-stream CNN
   on ``train`` with online photometric and geometric jitter augmentation,
   fusing ``(Rev-A, Rev-B, eco_box_mask)`` with a learned ``change_type``
   embedding to predict 5-class entry status and board verdict.
4. ``benchmark_revision_phase_c`` runs the frozen validation-only protocol across
   ``aligned``, ``mild``, ``medium``, and ``hard`` perturbations, ablating
   legacy integer phase alignment vs. Phase C fiducial homography registration.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from .alignment import align_to_reference, detect_corner_fiducials, register_to_reference
from .detector import _as_rgb_float, _box_blur, connected_boxes, topk_score
from .features import PatchFeatures
from .provenance import file_sha256, provenance
from .revision import AUTHORISED_CHANGE_TYPES, RevisionSample
from .revision_verifier import (
    MaskingPlusStrictInsideBaseline,
    NoNoteReferenceBaseline,
    RevisionPrediction,
    RevisionVerifierProtocol,
    SimpleECOMaskingBaseline,
    VerdictType,
    _boxes_to_mask,
    _eco_union_mask,
    _euclidean_kcenter_coreset,
    _quick_val_objective,
    _softmax,
    evaluate_revision_predictions,
    load_revision_split,
)
from .transforms import AugmentationConfig, augment_pair, translate_pair

PHASE_C_ENTRY_CLASSES: tuple[str, ...] = (
    "applied",
    "missing",
    "partial",
    "wrong_note",
    "applied_with_inside_defect",
)


class _TokenExtractor(Protocol):
    def extract(self, image: np.ndarray) -> PatchFeatures: ...


@dataclass(frozen=True)
class PerturbationSpec:
    """Deterministic camera & photometric perturbation severity profile."""

    name: str
    brightness_delta: float
    contrast: float
    noise_std: float
    translate_x: int
    translate_y: int
    rotation_degrees: float
    perspective: float = 0.0


PERTURBATION_LEVELS: dict[str, PerturbationSpec] = {
    "mild": PerturbationSpec(
        name="mild",
        brightness_delta=0.03,
        contrast=0.97,
        noise_std=1.5,
        translate_x=1,
        translate_y=-1,
        rotation_degrees=0.3,
        perspective=0.0,
    ),
    "medium": PerturbationSpec(
        name="medium",
        brightness_delta=0.06,
        contrast=0.94,
        noise_std=3.2,
        translate_x=2,
        translate_y=-2,
        rotation_degrees=0.7,
        perspective=0.0,
    ),
    "hard": PerturbationSpec(
        name="hard",
        brightness_delta=0.10,
        contrast=0.90,
        noise_std=4.5,
        translate_x=3,
        translate_y=-3,
        rotation_degrees=1.2,
        perspective=0.015,
    ),
}


def photometric_normalise(
    rgb_b: np.ndarray,
    rgb_a: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Align global per-channel brightness/contrast of ``rgb_b`` to ``rgb_a`` via robust quantiles."""

    out = rgb_b.copy()
    if mask is not None and int(np.count_nonzero(mask)) >= 256:
        va_all = rgb_a[mask]
        vb_all = rgb_b[mask]
    else:
        va_all = rgb_a.reshape(-1, 3)
        vb_all = rgb_b.reshape(-1, 3)
    step = max(1, len(va_all) // 16_384)
    va_sub = va_all[::step]
    vb_sub = vb_all[::step]
    for ch in range(3):
        va = va_sub[:, ch]
        vb = vb_sub[:, ch]
        qa1, qa_med, qa2 = np.percentile(va, [15.0, 50.0, 85.0])
        qb1, qb_med, qb2 = np.percentile(vb, [15.0, 50.0, 85.0])
        span_b = float(qb2 - qb1)
        gain = float(np.clip(float(qa2 - qa1) / span_b, 0.72, 1.38)) if span_b > 1e-3 else 1.0
        bias = float(np.clip(float(qa_med) - gain * float(qb_med), -0.25, 0.25))
        out[..., ch] = np.clip(gain * rgb_b[..., ch] + bias, 0.0, 1.0)
    return out.astype(np.float32)


def shift_tolerant_rgb_diff(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    radius: int = 1,
) -> np.ndarray:
    """Minimum RMS RGB difference over a ``(2*radius+1)^2`` local spatial shift window."""

    h, w = rgb_a.shape[:2]
    padded_b = np.pad(rgb_b, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    best_sq = np.full((h, w), np.inf, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        y0 = radius + dy
        for dx in range(-radius, radius + 1):
            x0 = radius + dx
            diff = padded_b[y0 : y0 + h, x0 : x0 + w] - rgb_a
            sq = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1] + diff[..., 2] * diff[..., 2]
            np.minimum(best_sq, sq, out=best_sq)
    return np.sqrt(best_sq * np.float32(1.0 / 3.0)).astype(np.float32)


def _valid_fov_mask(rgb_b: np.ndarray, border: int = 6) -> np.ndarray:
    """Mask out black out-of-FOV warp fill pixels (plus a thin 6-px outer board margin)."""

    h, w = rgb_b.shape[:2]
    valid = np.max(rgb_b, axis=2) > 0.015
    if border > 0 and h > 2 * border and w > 2 * border:
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False
    return valid


def _outside_eco_shift_tolerant_check(
    rgb_a: np.ndarray,
    rgb_b_norm: np.ndarray,
    entries: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    pad: int = 3,
    min_area: int = 40,
) -> tuple[bool, float, np.ndarray, np.ndarray]:
    """Shift- and lighting-tolerant outside-ECO difference detector."""

    h, w = rgb_a.shape[:2]
    valid = _valid_fov_mask(rgb_b_norm, border=6)
    eco_mask = _eco_union_mask((h, w), entries, pad=pad)
    st_diff = shift_tolerant_rgb_diff(rgb_a, rgb_b_norm, radius=1)
    st_diff[eco_mask | (~valid)] = 0.0
    heatmap = np.clip(_box_blur(st_diff, radius=2) * 1.8, 0.0, 1.0).astype(np.float32)
    score = topk_score(heatmap)
    binary = heatmap >= threshold
    boxes = connected_boxes(binary, heatmap, min_area=min_area)
    flagged = bool(boxes and score >= threshold)
    mask = _boxes_to_mask(binary, boxes) if flagged else np.zeros((h, w), dtype=np.uint8)
    return flagged, float(score), heatmap, mask


def _crop_entry_pair(
    rgb_a: np.ndarray,
    rgb_b_norm: np.ndarray,
    bbox: Sequence[int],
    *,
    pad: int = 8,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return padded crops ``(crop_a, crop_b, crop_bounds, inner_box_rel)``."""

    h, w = rgb_a.shape[:2]
    bx0 = max(0, min(w - 2, int(bbox[0])))
    by0 = max(0, min(h - 2, int(bbox[1])))
    bx1 = max(bx0 + 1, min(w - 1, int(bbox[2])))
    by1 = max(by0 + 1, min(h - 1, int(bbox[3])))

    cx0 = max(0, bx0 - pad)
    cy0 = max(0, by0 - pad)
    cx1 = min(w - 1, bx1 + pad)
    cy1 = min(h - 1, by1 + pad)
    crop_a = rgb_a[cy0 : cy1 + 1, cx0 : cx1 + 1]
    crop_b = rgb_b_norm[cy0 : cy1 + 1, cx0 : cx1 + 1]
    inner_rel = (bx0 - cx0, by0 - cy0, bx1 - cx0, by1 - cy0)
    return crop_a, crop_b, (cx0, cy0, cx1, cy1), inner_rel


def _entry_target_index(hard_case: str, entry_status: str) -> int:
    if hard_case == "defect_inside_authorised" and entry_status == "applied":
        return 4
    if entry_status == "applied":
        return 0
    if entry_status == "missing":
        return 1
    if entry_status == "partial":
        return 2
    return 3


def _shift_tolerant_token_dist(tokens_a: np.ndarray, tokens_b: np.ndarray) -> np.ndarray:
    """Minimum cosine distance between ``tokens_a(i,j)`` and 3x3 neighbours of ``tokens_b``."""

    gh, gw, dim = tokens_a.shape
    na = tokens_a / np.maximum(np.linalg.norm(tokens_a, axis=2, keepdims=True), 1e-9)
    nb = tokens_b / np.maximum(np.linalg.norm(tokens_b, axis=2, keepdims=True), 1e-9)
    pad_b = np.pad(nb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    best = np.full((gh, gw), 2.0, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sub_b = pad_b[1 + dy : 1 + dy + gh, 1 + dx : 1 + dx + gw]
            dist = (1.0 - np.sum(na * sub_b, axis=2)).astype(np.float32)
            np.minimum(best, dist, out=best)
    return np.clip(best, 0.0, 2.0)


def _expand_type_features(norm_feat: np.ndarray, change_type: str) -> np.ndarray:
    one_hot = np.zeros(len(AUTHORISED_CHANGE_TYPES), dtype=np.float32)
    if change_type in AUTHORISED_CHANGE_TYPES:
        one_hot[AUTHORISED_CHANGE_TYPES.index(change_type)] = 1.0  # type: ignore[arg-type]
    inter = np.outer(one_hot, norm_feat).ravel()
    return np.concatenate([np.array([1.0], dtype=np.float32), one_hot, norm_feat, inter])


def _fit_multinomial_logistic(
    design: np.ndarray,
    targets: np.ndarray,
    n_classes: int,
    *,
    l2_reg: float = 0.03,
    steps: int = 600,
    lr: float = 0.35,
) -> np.ndarray:
    n_samples, n_dim = design.shape
    x_mat = design.astype(np.float64)
    y_oh = np.eye(n_classes, dtype=np.float64)[targets]
    counts = np.maximum(np.bincount(targets, minlength=n_classes), 1)
    class_w = (n_samples / (n_classes * counts)).astype(np.float64)
    sample_w = class_w[targets][:, None]
    sample_w /= sample_w.mean()

    weights = np.zeros((n_dim, n_classes), dtype=np.float64)
    reg_mask = np.ones((n_dim, 1), dtype=np.float64)
    reg_mask[0, 0] = 0.0
    for step in range(steps):
        probs = _softmax(x_mat @ weights)
        grad = (x_mat.T @ ((probs - y_oh) * sample_w)) / n_samples + l2_reg * reg_mask * weights
        decay = 0.5 * (1.0 + math.cos(math.pi * step / float(steps)))
        weights -= (lr * max(0.15, decay)) * grad
    return weights.astype(np.float32)


def _augment_train_crop_pair(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply photometric + small geometric jitter to ``crop_b`` for shift-tolerant training."""

    b_u8 = np.clip(crop_b * 255.0, 0, 255).astype(np.uint8)
    dummy = np.zeros(crop_b.shape[:2], dtype=np.uint8)
    cfg = AugmentationConfig(
        brightness=float(rng.uniform(0.90, 1.10)),
        contrast=float(rng.uniform(0.88, 1.06)),
        noise_std=float(rng.uniform(0.5, 4.5)),
        translate_x=int(rng.integers(-1, 2)),
        translate_y=int(rng.integers(-1, 2)),
        rotation_degrees=float(rng.uniform(-1.3, 1.3)),
        seed=int(rng.integers(0, 1_000_000)),
    )
    aug_b_u8, _ = augment_pair(b_u8, dummy, cfg)
    aug_b = aug_b_u8.astype(np.float32) / 255.0
    aug_b = photometric_normalise(aug_b, crop_a)
    return crop_a, aug_b


def _localise_inside_defect_mask(
    rgb_a: np.ndarray,
    rgb_b_norm: np.ndarray,
    bbox: Sequence[int],
    *,
    pixel_protos: np.ndarray | None = None,
    pixel_mean: np.ndarray | None = None,
    pixel_std: np.ndarray | None = None,
    pixel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce a localised inside-ECO defect heatmap and binary mask inside ``bbox``."""

    h, w = rgb_a.shape[:2]
    x0 = max(0, min(w - 2, int(bbox[0])))
    y0 = max(0, min(h - 2, int(bbox[1])))
    x1 = max(x0 + 1, min(w - 1, int(bbox[2])))
    y1 = max(y0 + 1, min(h - 1, int(bbox[3])))

    ra = rgb_a[y0 : y1 + 1, x0 : x1 + 1]
    rb = rgb_b_norm[y0 : y1 + 1, x0 : x1 + 1]
    st = shift_tolerant_rgb_diff(ra, rb, radius=1)
    bh, bw = st.shape

    if pixel_protos is not None and pixel_mean is not None and pixel_std is not None:
        ma = _box_blur(ra, radius=1)
        mb = _box_blur(rb, radius=1)
        dr = mb - ma
        feats = np.concatenate([ma, mb, dr], axis=2).astype(np.float32)
        active = st > 0.05
        res = np.zeros((bh, bw), dtype=np.float32)
        if np.any(active):
            flat = ((feats[active] - pixel_mean) / pixel_std).astype(np.float32)
            p_norm = np.sum(flat * flat, axis=1, keepdims=True)
            q_norm = np.sum(pixel_protos * pixel_protos, axis=1)[None, :]
            sq = np.maximum(p_norm + q_norm - 2.0 * (flat @ pixel_protos.T), 0.0)
            dists = np.sqrt(np.min(sq, axis=1)).astype(np.float32)
            res[active] = dists / max(pixel_scale, 0.15)
        smooth = _box_blur(res, radius=1).astype(np.float32)
        thr = max(1.05, float(np.percentile(smooth, 82)))
        binary = smooth >= thr
    else:
        smooth = _box_blur(st, radius=1).astype(np.float32)
        thr = max(0.08, float(np.percentile(smooth, 80)))
        binary = smooth >= thr

    boxes = connected_boxes(binary, smooth, min_area=12)
    mask = _boxes_to_mask(binary, boxes) if boxes else (binary.astype(np.uint8) * 255)
    heat = np.clip(smooth / max(float(np.max(smooth)), 1e-6), 0.0, 1.0).astype(np.float32)
    return heat, mask


class DinoV2ECOVerifier:
    """Phase C Variant A: Frozen DINOv2 ViT-S/14 ONNX patch-token ECO-conditioned verifier."""

    name = "dinov2_eco_v2"

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        extractor: _TokenExtractor | None = None,
        outside_threshold: float = 0.22,
        applied_prob_threshold: float = 0.55,
        inside_defect_prob_threshold: float = 0.40,
        augment_copies: int = 1,
        seed: int = 42,
    ) -> None:
        if extractor is None:
            if model_path is None:
                raise ValueError("Provide either model_path or extractor")
            from .dino_patchcore import DinoV2OnnxExtractor

            self.extractor: _TokenExtractor = DinoV2OnnxExtractor(Path(model_path), tiles=1)
        else:
            self.extractor = extractor
        self.outside_threshold = float(outside_threshold)
        self.applied_prob_threshold = float(applied_prob_threshold)
        self.inside_defect_prob_threshold = float(inside_defect_prob_threshold)
        self.augment_copies = int(augment_copies)
        self.seed = int(seed)

        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None
        self.entry_weights_: np.ndarray | None = None
        self.token_proj_: np.ndarray | None = None
        self.token_mean_: np.ndarray | None = None
        self.token_protos_: dict[str, np.ndarray] = {}
        self.token_scale_: dict[str, float] = {}
        self.pix_mean_: np.ndarray | None = None
        self.pix_std_: np.ndarray | None = None
        self.pix_protos_: dict[str, np.ndarray] = {}
        self.pix_scale_: dict[str, float] = {}
        self._token_cache: dict[tuple[bytes, tuple[int, ...]], np.ndarray] = {}

    def clear_cache(self) -> None:
        self._token_cache.clear()

    def _extract_single_cached(self, img_u8: np.ndarray) -> np.ndarray:
        key = (img_u8.tobytes(), img_u8.shape)
        cached = self._token_cache.get(key)
        if cached is not None:
            return cached
        tokens = np.asarray(self.extractor.extract(img_u8).values, dtype=np.float32)
        if len(self._token_cache) < 512:
            self._token_cache[key] = tokens
        return tokens

    def _extract_entry_tokens(
        self, crop_a: np.ndarray, crop_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a_u8 = np.clip(crop_a * 255.0, 0, 255).astype(np.uint8)
        b_u8 = np.clip(crop_b * 255.0, 0, 255).astype(np.uint8)
        return self._extract_single_cached(a_u8), self._extract_single_cached(b_u8)

    def _entry_descriptor(
        self,
        crop_a: np.ndarray,
        crop_b: np.ndarray,
        ta: np.ndarray,
        tb: np.ndarray,
        change_type: str,
    ) -> np.ndarray:
        st_tok = _shift_tolerant_token_dist(ta, tb)
        na = ta / np.maximum(np.linalg.norm(ta, axis=2, keepdims=True), 1e-9)
        nb = tb / np.maximum(np.linalg.norm(tb, axis=2, keepdims=True), 1e-9)
        exact_tok = np.clip(1.0 - np.sum(na * nb, axis=2), 0.0, 2.0).astype(np.float32)

        gh, gw = st_tok.shape
        t1, t2 = max(1, gh // 3), max(2, (2 * gh) // 3)
        wm = max(1, gw // 2)
        core = np.zeros((gh, gw), dtype=bool)
        cy0, cy1 = max(0, gh // 4), min(gh, (3 * gh) // 4)
        cx0, cx1 = max(0, gw // 4), min(gw, (3 * gw) // 4)
        core[cy0:cy1, cx0:cx1] = True
        ring = ~core if np.any(~core) else core

        # Token self-similarity on Rev-A distinguishes bare solder mask from populated cells.
        mean_ta = na.reshape(-1, na.shape[-1]).mean(axis=0)
        mean_ta /= max(float(np.linalg.norm(mean_ta)), 1e-9)
        self_sim_a = float(np.mean(na.reshape(-1, na.shape[-1]) @ mean_ta))
        self_sim_std_a = float(np.std(na.reshape(-1, na.shape[-1]) @ mean_ta))

        # Shift-tolerant RGB stats inside the crop
        st_rgb = shift_tolerant_rgb_diff(crop_a, crop_b, radius=1)
        st_rgb_blur = _box_blur(st_rgb, radius=1)
        green_a = float(((crop_a[..., 1] - np.maximum(crop_a[..., 0], crop_a[..., 2])) > 0.08).mean())
        gold_a = float(
            ((crop_a[..., 0] > 0.65) & (crop_a[..., 1] > 0.55) & (crop_a[..., 2] < 0.48)).mean()
        )
        std_a = float(crop_a.std())

        # Coreset residual of DINOv2 token transition if already fitted
        tok_coreset_p95 = 0.0
        tok_coreset_max = 0.0
        if (
            self.token_proj_ is not None
            and self.token_mean_ is not None
            and change_type in self.token_protos_
        ):
            tdiff = (nb - na).reshape(-1, na.shape[-1])
            proj = (tdiff - self.token_mean_) @ self.token_proj_
            protos = self.token_protos_[change_type]
            p_n = np.sum(proj * proj, axis=1, keepdims=True)
            q_n = np.sum(protos * protos, axis=1)[None, :]
            dists = np.sqrt(np.maximum(p_n + q_n - 2.0 * (proj @ protos.T), 0.0))
            min_d = np.min(dists, axis=1) / max(self.token_scale_[change_type], 0.15)
            tok_coreset_p95 = float(np.percentile(min_d, 95))
            tok_coreset_max = float(np.max(min_d))

        f_top = float(st_tok[:t1, :].mean())
        f_mid = float(st_tok[t1:t2, :].mean())
        f_bot = float(st_tok[t2:, :].mean())
        f_left = float(st_tok[:, :wm].mean())
        f_right = float(st_tok[:, wm:].mean())

        return np.array(
            [
                float(st_tok.mean()),
                float(st_tok.std()),
                float(np.percentile(st_tok, 75)),
                float(np.percentile(st_tok, 90)),
                float(np.percentile(st_tok, 95)),
                float(np.max(st_tok)),
                float((st_tok > 0.10).mean()),
                float((st_tok > 0.22).mean()),
                float((st_tok > 0.35).mean()),
                float(exact_tok.mean()),
                float(np.percentile(exact_tok, 95)),
                float(st_tok[core].mean()),
                float(st_tok[ring].mean()),
                f_top,
                f_mid,
                f_bot,
                f_left,
                f_right,
                min(f_left, f_right),
                min(f_top, f_bot),
                min(f_mid, f_bot),
                self_sim_a,
                self_sim_std_a,
                float(st_rgb_blur.mean()),
                float(np.percentile(st_rgb_blur, 95)),
                float(np.max(st_rgb_blur)),
                float((st_rgb_blur > 0.08).mean()),
                green_a,
                gold_a,
                std_a,
                tok_coreset_p95,
                tok_coreset_max,
            ],
            dtype=np.float32,
        )

    def fit(self, train_samples: Sequence[RevisionSample]) -> DinoV2ECOVerifier:
        """Fit DINOv2 token-diff coresets and 5-class ECO entry verifier strictly on ``train``."""

        if not train_samples:
            raise ValueError("train_samples must be non-empty")

        rng = np.random.default_rng(self.seed)
        cached_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, int]] = []
        clean_token_diffs: dict[str, list[np.ndarray]] = {c: [] for c in AUTHORISED_CHANGE_TYPES}
        clean_pix_feats: dict[str, list[np.ndarray]] = {c: [] for c in AUTHORISED_CHANGE_TYPES}

        for sample in train_samples:
            rgb_a = _as_rgb_float(sample.rev_a_image)
            rgb_b = _as_rgb_float(sample.rev_b_image)
            def_bool = sample.defect_mask > 0
            audit_map = {
                str(item["entry_id"]): str(item["status"])
                for item in sample.labels["eco_entry_audit"]  # type: ignore[attr-defined]
            }
            for entry in sample.eco.entries:
                status = audit_map[entry.entry_id]
                target = _entry_target_index(sample.hard_case, status)
                crop_a, crop_b, (cx0, cy0, cx1, cy1), _ = _crop_entry_pair(rgb_a, rgb_b, entry.bbox, pad=8)

                pairs = [(crop_a, crop_b)]
                for _ in range(self.augment_copies):
                    pairs.append(_augment_train_crop_pair(crop_a, crop_b, rng))

                for pa, pb in pairs:
                    ta, tb = self._extract_entry_tokens(pa, pb)
                    cached_entries.append((pa, pb, ta, tb, entry.change_type, target))
                    if target == 0:
                        na = ta / np.maximum(np.linalg.norm(ta, axis=2, keepdims=True), 1e-9)
                        nb = tb / np.maximum(np.linalg.norm(tb, axis=2, keepdims=True), 1e-9)
                        clean_token_diffs[entry.change_type].append((nb - na).reshape(-1, na.shape[-1]))

                if target == 0:
                    ma = _box_blur(crop_a, radius=1)
                    mb = _box_blur(crop_b, radius=1)
                    st = shift_tolerant_rgb_diff(crop_a, crop_b, radius=1)
                    clean_mask = (st > 0.04) & (~def_bool[cy0 : cy1 + 1, cx0 : cx1 + 1])
                    if np.any(clean_mask):
                        pf = np.concatenate([ma, mb, mb - ma], axis=2).astype(np.float32)
                        clean_pix_feats[entry.change_type].append(pf[clean_mask])

        # Fit 24-D PCA projection on clean DINOv2 token diffs + per-type 64-token coresets
        all_td = [arr for lst in clean_token_diffs.values() for arr in lst]
        stacked_td = np.concatenate(all_td, axis=0)
        if len(stacked_td) > 3000:
            stacked_td = stacked_td[rng.choice(len(stacked_td), 3000, replace=False)]
        self.token_mean_ = stacked_td.mean(axis=0).astype(np.float32)
        centered = (stacked_td - self.token_mean_).astype(np.float32)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k_dim = min(24, vt.shape[0])
        self.token_proj_ = vt[:k_dim].T.astype(np.float32)

        for idx_c, ctype in enumerate(AUTHORISED_CHANGE_TYPES):
            raw = (
                np.concatenate(clean_token_diffs[ctype], axis=0)
                if clean_token_diffs[ctype]
                else stacked_td
            )
            proj = ((raw - self.token_mean_) @ self.token_proj_).astype(np.float32)
            if len(proj) > 2500:
                proj = proj[rng.choice(len(proj), 2500, replace=False)]
            protos = _euclidean_kcenter_coreset(proj, min(64, len(proj)), np.random.default_rng(self.seed + idx_c))
            self.token_protos_[ctype] = protos.astype(np.float32)
            p_n = np.sum(proj * proj, axis=1, keepdims=True)
            q_n = np.sum(protos * protos, axis=1)[None, :]
            dists = np.sqrt(np.maximum(p_n + q_n - 2.0 * (proj @ protos.T), 0.0))
            self.token_scale_[ctype] = max(float(np.percentile(np.min(dists, axis=1), 98)), 0.15)

        # Fit lightweight 9-D blurred RGB transition coresets for pixel-level inside localisation
        all_pf = [arr for lst in clean_pix_feats.values() for arr in lst]
        if all_pf:
            stacked_pf = np.concatenate(all_pf, axis=0)
            self.pix_mean_ = stacked_pf.mean(axis=0).astype(np.float32)
            self.pix_std_ = np.maximum(stacked_pf.std(axis=0), 0.03).astype(np.float32)
            for idx_c, ctype in enumerate(AUTHORISED_CHANGE_TYPES):
                raw_p = (
                    np.concatenate(clean_pix_feats[ctype], axis=0)
                    if clean_pix_feats[ctype]
                    else stacked_pf
                )
                norm_p = ((raw_p - self.pix_mean_) / self.pix_std_).astype(np.float32)
                if len(norm_p) > 2500:
                    norm_p = norm_p[rng.choice(len(norm_p), 2500, replace=False)]
                pp = _euclidean_kcenter_coreset(
                    norm_p, min(64, len(norm_p)), np.random.default_rng(self.seed + 50 + idx_c)
                )
                self.pix_protos_[ctype] = pp.astype(np.float32)
                p_n = np.sum(norm_p * norm_p, axis=1, keepdims=True)
                q_n = np.sum(pp * pp, axis=1)[None, :]
                dists = np.sqrt(np.maximum(p_n + q_n - 2.0 * (norm_p @ pp.T), 0.0))
                self.pix_scale_[ctype] = max(float(np.percentile(np.min(dists, axis=1), 98)), 0.2)

        # Extract 32-D descriptors and train 5-class ECO-conditioned multinomial classifier
        desc_list = [
            self._entry_descriptor(pa, pb, ta, tb, ctype)
            for pa, pb, ta, tb, ctype, _ in cached_entries
        ]
        desc_mat = np.stack(desc_list, axis=0)
        self.feat_mean_ = desc_mat.mean(axis=0).astype(np.float32)
        self.feat_std_ = np.maximum(desc_mat.std(axis=0), 0.02).astype(np.float32)
        norm_mat = (desc_mat - self.feat_mean_) / self.feat_std_
        design = np.stack(
            [
                _expand_type_features(norm_mat[i], cached_entries[i][4])
                for i in range(len(cached_entries))
            ],
            axis=0,
        )
        targets = np.asarray([row[5] for row in cached_entries], dtype=np.int64)
        self.entry_weights_ = _fit_multinomial_logistic(
            design, targets, len(PHASE_C_ENTRY_CLASSES), l2_reg=0.04, steps=600, lr=0.35
        )
        return self

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        if self.feat_mean_ is None or self.feat_std_ is None or self.entry_weights_ is None:
            raise RuntimeError("DinoV2ECOVerifier must be fitted before predict()")

        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        h, w = rgb_a.shape[:2]
        entries = list(eco.get("entries", []))

        valid = _valid_fov_mask(rgb_b, border=6)
        eco_mask = _eco_union_mask((h, w), entries, pad=3)
        rgb_b_norm = photometric_normalise(rgb_b, rgb_a, mask=valid & (~eco_mask))

        out_flagged, out_score, heat_out, pred_mask = _outside_eco_shift_tolerant_check(
            rgb_a, rgb_b_norm, entries, threshold=self.outside_threshold, pad=3, min_area=40
        )
        reasons: list[str] = []
        if out_flagged:
            reasons.append("outside_unauthorised_change_or_defect")
        anomaly_map = heat_out.copy()

        entry_predictions: dict[str, str] = {}
        max_risk = 0.0
        for entry in entries:
            eid = str(entry["entry_id"])
            ctype = str(entry["change_type"])
            bbox = entry["bbox"]
            crop_a, crop_b, _, _ = _crop_entry_pair(rgb_a, rgb_b_norm, bbox, pad=8)
            ta, tb = self._extract_entry_tokens(crop_a, crop_b)
            desc = self._entry_descriptor(crop_a, crop_b, ta, tb, ctype)
            norm_d = (desc - self.feat_mean_) / self.feat_std_
            x_vec = _expand_type_features(norm_d, ctype)
            probs = _softmax((x_vec @ self.entry_weights_)[None, :])[0]

            prob_applied = float(probs[0])
            prob_inside_def = float(probs[4])
            max_risk = max(max_risk, 1.0 - prob_applied)

            if prob_inside_def >= self.inside_defect_prob_threshold:
                entry_predictions[eid] = "applied_with_inside_defect"
                reasons.append(f"inside_authorised_defect:{eid}")
                x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
                x1, y1 = min(w - 1, int(bbox[2])), min(h - 1, int(bbox[3]))
                loc_heat, loc_mask = _localise_inside_defect_mask(
                    rgb_a,
                    rgb_b_norm,
                    bbox,
                    pixel_protos=self.pix_protos_.get(ctype),
                    pixel_mean=self.pix_mean_,
                    pixel_std=self.pix_std_,
                    pixel_scale=self.pix_scale_.get(ctype, 1.0),
                )
                anomaly_map[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                    anomaly_map[y0 : y1 + 1, x0 : x1 + 1], loc_heat
                )
                pred_mask[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                    pred_mask[y0 : y1 + 1, x0 : x1 + 1], loc_mask
                )
            elif prob_applied >= self.applied_prob_threshold:
                entry_predictions[eid] = "applied"
            else:
                non_comp_idx = int(np.argmax(probs[1:4])) + 1
                pred_cls = PHASE_C_ENTRY_CLASSES[non_comp_idx]
                entry_predictions[eid] = pred_cls
                reasons.append(f"entry_{pred_cls}:{eid}")

        verdict: VerdictType = "reject" if reasons else "accept"
        score = max(out_score if out_flagged else 0.0, max_risk)
        return RevisionPrediction(
            verdict=verdict,
            score=round(float(score), 6),
            anomaly_map=anomaly_map,
            predicted_defect_mask=pred_mask,
            reasons=tuple(reasons),
            entry_predictions=entry_predictions,
        )


def _crop_cnn_tensor(
    rgb_a: np.ndarray,
    rgb_b_norm: np.ndarray,
    bbox: Sequence[int],
    *,
    size: int = 48,
    pad: int = 8,
) -> np.ndarray:
    """Return a 7xSxS float32 tensor ``[rgb_a(3), rgb_b(3), eco_box_mask(1)]``."""

    crop_a, crop_b, _, (ix0, iy0, ix1, iy1) = _crop_entry_pair(rgb_a, rgb_b_norm, bbox, pad=pad)
    a_u8 = np.clip(crop_a * 255.0, 0, 255).astype(np.uint8)
    b_u8 = np.clip(crop_b * 255.0, 0, 255).astype(np.uint8)
    mask_u8 = np.zeros(crop_a.shape[:2], dtype=np.uint8)
    mask_u8[iy0 : iy1 + 1, ix0 : ix1 + 1] = 255

    ra = np.asarray(
        Image.fromarray(a_u8, mode="RGB").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    rb = np.asarray(
        Image.fromarray(b_u8, mode="RGB").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    rm = np.asarray(
        Image.fromarray(mask_u8, mode="L").resize((size, size), Image.Resampling.NEAREST),
        dtype=np.float32,
    ) / 255.0

    return np.concatenate(
        [ra.transpose(2, 0, 1), rb.transpose(2, 0, 1), rm[None, :, :]],
        axis=0,
    ).astype(np.float32)


def build_siamese_eco_net(num_change_types: int = len(AUTHORISED_CHANGE_TYPES), num_classes: int = 5) -> Any:
    """Build compact (~74K-param) PyTorch two-stream ECO-conditioned CNN."""

    import torch
    import torch.nn as nn

    class SiameseECONet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),  # 24x24
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),  # 12x12
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),  # 6x6
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),  # 3x3
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(64 * 4 + 1, 96, kernel_size=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.type_embed = nn.Embedding(num_change_types, 32)
            self.head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(96 + 32, num_classes),
            )

        def forward(self, x: Any, type_ids: Any) -> Any:
            fa = self.encoder(x[:, 0:3])
            fb = self.encoder(x[:, 3:6])
            mask_small = nn.functional.adaptive_avg_pool2d(x[:, 6:7], fa.shape[-2:])
            diff = fb - fa
            fused = torch.cat([fa, fb, diff, diff.abs(), mask_small], dim=1)
            vis = self.fuse(fused).flatten(1)
            emb = self.type_embed(type_ids)
            return self.head(torch.cat([vis, emb], dim=1))

    return SiameseECONet()


class SiameseECOVerifier:
    """Phase C Variant B: Augmentation-trained Two-Stream ECO-conditioned PyTorch CNN."""

    name = "siamese_eco_cnn_v2"

    def __init__(
        self,
        *,
        crop_size: int = 48,
        epochs: int = 24,
        batch_size: int = 32,
        lr: float = 2e-3,
        augment_copies: int = 3,
        outside_threshold: float = 0.22,
        applied_prob_threshold: float = 0.55,
        inside_defect_prob_threshold: float = 0.40,
        seed: int = 42,
    ) -> None:
        self.crop_size = int(crop_size)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.augment_copies = int(augment_copies)
        self.outside_threshold = float(outside_threshold)
        self.applied_prob_threshold = float(applied_prob_threshold)
        self.inside_defect_prob_threshold = float(inside_defect_prob_threshold)
        self.seed = int(seed)

        self.net_: Any = None
        self.pix_mean_: np.ndarray | None = None
        self.pix_std_: np.ndarray | None = None
        self.pix_protos_: dict[str, np.ndarray] = {}
        self.pix_scale_: dict[str, float] = {}
        self.parameter_count_: int = 0

    def fit(self, train_samples: Sequence[RevisionSample]) -> SiameseECOVerifier:
        """Train two-stream ECO-conditioned CNN on ``train`` with photometric & jitter augmentations."""

        import torch
        import torch.nn as nn

        if not train_samples:
            raise ValueError("train_samples must be non-empty")

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        x_list: list[np.ndarray] = []
        t_list: list[int] = []
        y_list: list[int] = []
        clean_pix_feats: dict[str, list[np.ndarray]] = {c: [] for c in AUTHORISED_CHANGE_TYPES}

        for sample in train_samples:
            rgb_a = _as_rgb_float(sample.rev_a_image)
            rgb_b = _as_rgb_float(sample.rev_b_image)
            def_bool = sample.defect_mask > 0
            audit_map = {
                str(item["entry_id"]): str(item["status"])
                for item in sample.labels["eco_entry_audit"]  # type: ignore[attr-defined]
            }
            for entry in sample.eco.entries:
                status = audit_map[entry.entry_id]
                target = _entry_target_index(sample.hard_case, status)
                type_idx = AUTHORISED_CHANGE_TYPES.index(entry.change_type)

                # Clean sample
                x_list.append(_crop_cnn_tensor(rgb_a, rgb_b, entry.bbox, size=self.crop_size))
                t_list.append(type_idx)
                y_list.append(target)

                # Augmented copies (photometric + sub-pixel/rotation jitter on Rev-B)
                crop_a, crop_b, (cx0, cy0, cx1, cy1), (ix0, iy0, ix1, iy1) = _crop_entry_pair(
                    rgb_a, rgb_b, entry.bbox, pad=8
                )
                for _ in range(self.augment_copies):
                    pa, pb = _augment_train_crop_pair(crop_a, crop_b, rng)
                    a_u8 = np.clip(pa * 255.0, 0, 255).astype(np.uint8)
                    b_u8 = np.clip(pb * 255.0, 0, 255).astype(np.uint8)
                    mask_u8 = np.zeros(pa.shape[:2], dtype=np.uint8)
                    mask_u8[iy0 : iy1 + 1, ix0 : ix1 + 1] = 255
                    ra = np.asarray(
                        Image.fromarray(a_u8).resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR),
                        dtype=np.float32,
                    ) / 255.0
                    rb = np.asarray(
                        Image.fromarray(b_u8).resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR),
                        dtype=np.float32,
                    ) / 255.0
                    rm = np.asarray(
                        Image.fromarray(mask_u8).resize((self.crop_size, self.crop_size), Image.Resampling.NEAREST),
                        dtype=np.float32,
                    ) / 255.0
                    x_list.append(
                        np.concatenate([ra.transpose(2, 0, 1), rb.transpose(2, 0, 1), rm[None]], axis=0).astype(
                            np.float32
                        )
                    )
                    t_list.append(type_idx)
                    y_list.append(target)

                if target == 0:
                    ma = _box_blur(crop_a, radius=1)
                    mb = _box_blur(crop_b, radius=1)
                    st = shift_tolerant_rgb_diff(crop_a, crop_b, radius=1)
                    clean_mask = (st > 0.04) & (~def_bool[cy0 : cy1 + 1, cx0 : cx1 + 1])
                    if np.any(clean_mask):
                        pf = np.concatenate([ma, mb, mb - ma], axis=2).astype(np.float32)
                        clean_pix_feats[entry.change_type].append(pf[clean_mask])

        # Fit pixel transition coresets for inside-ECO defect localisation
        all_pf = [arr for lst in clean_pix_feats.values() for arr in lst]
        if all_pf:
            stacked_pf = np.concatenate(all_pf, axis=0)
            self.pix_mean_ = stacked_pf.mean(axis=0).astype(np.float32)
            self.pix_std_ = np.maximum(stacked_pf.std(axis=0), 0.03).astype(np.float32)
            for idx_c, ctype in enumerate(AUTHORISED_CHANGE_TYPES):
                raw_p = (
                    np.concatenate(clean_pix_feats[ctype], axis=0)
                    if clean_pix_feats[ctype]
                    else stacked_pf
                )
                norm_p = ((raw_p - self.pix_mean_) / self.pix_std_).astype(np.float32)
                if len(norm_p) > 2500:
                    norm_p = norm_p[rng.choice(len(norm_p), 2500, replace=False)]
                pp = _euclidean_kcenter_coreset(norm_p, min(64, len(norm_p)), np.random.default_rng(self.seed + idx_c))
                self.pix_protos_[ctype] = pp.astype(np.float32)
                p_n = np.sum(norm_p * norm_p, axis=1, keepdims=True)
                q_n = np.sum(pp * pp, axis=1)[None, :]
                dists = np.sqrt(np.maximum(p_n + q_n - 2.0 * (norm_p @ pp.T), 0.0))
                self.pix_scale_[ctype] = max(float(np.percentile(np.min(dists, axis=1), 98)), 0.2)

        x_arr = np.stack(x_list, axis=0)
        t_arr = np.asarray(t_list, dtype=np.int64)
        y_arr = np.asarray(y_list, dtype=np.int64)

        net = build_siamese_eco_net(len(AUTHORISED_CHANGE_TYPES), len(PHASE_C_ENTRY_CLASSES))
        self.parameter_count_ = sum(int(p.numel()) for p in net.parameters())

        counts = np.maximum(np.bincount(y_arr, minlength=len(PHASE_C_ENTRY_CLASSES)), 1)
        class_w = torch.tensor(
            (len(y_arr) / (len(PHASE_C_ENTRY_CLASSES) * counts)).astype(np.float32)
        )
        criterion = nn.CrossEntropyLoss(weight=class_w)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        x_t = torch.from_numpy(x_arr)
        t_t = torch.from_numpy(t_arr)
        y_t = torch.from_numpy(y_arr)
        n_total = len(y_arr)

        net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n_total)
            for start in range(0, n_total, self.batch_size):
                idx = torch.from_numpy(perm[start : start + self.batch_size])
                optimizer.zero_grad()
                logits = net(x_t[idx], t_t[idx])
                loss = criterion(logits, y_t[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

        net.eval()
        self.net_ = net
        return self

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        import torch

        if self.net_ is None:
            raise RuntimeError("SiameseECOVerifier must be fitted before predict()")

        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        h, w = rgb_a.shape[:2]
        entries = list(eco.get("entries", []))

        valid = _valid_fov_mask(rgb_b, border=6)
        eco_mask = _eco_union_mask((h, w), entries, pad=3)
        rgb_b_norm = photometric_normalise(rgb_b, rgb_a, mask=valid & (~eco_mask))

        out_flagged, out_score, heat_out, pred_mask = _outside_eco_shift_tolerant_check(
            rgb_a, rgb_b_norm, entries, threshold=self.outside_threshold, pad=3, min_area=40
        )
        reasons: list[str] = []
        if out_flagged:
            reasons.append("outside_unauthorised_change_or_defect")
        anomaly_map = heat_out.copy()

        entry_predictions: dict[str, str] = {}
        max_risk = 0.0
        if entries:
            tensors = [
                _crop_cnn_tensor(rgb_a, rgb_b_norm, entry["bbox"], size=self.crop_size)
                for entry in entries
            ]
            type_ids = [
                AUTHORISED_CHANGE_TYPES.index(entry["change_type"])
                if entry["change_type"] in AUTHORISED_CHANGE_TYPES
                else 0
                for entry in entries
            ]
            with torch.no_grad():
                logits = self.net_(
                    torch.from_numpy(np.stack(tensors, axis=0)),
                    torch.tensor(type_ids, dtype=torch.long),
                )
                probs_all = torch.softmax(logits, dim=1).cpu().numpy()

            for entry, probs in zip(entries, probs_all, strict=True):
                eid = str(entry["entry_id"])
                ctype = str(entry["change_type"])
                bbox = entry["bbox"]
                prob_applied = float(probs[0])
                prob_inside_def = float(probs[4])
                max_risk = max(max_risk, 1.0 - prob_applied)

                if prob_inside_def >= self.inside_defect_prob_threshold:
                    entry_predictions[eid] = "applied_with_inside_defect"
                    reasons.append(f"inside_authorised_defect:{eid}")
                    x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
                    x1, y1 = min(w - 1, int(bbox[2])), min(h - 1, int(bbox[3]))
                    loc_heat, loc_mask = _localise_inside_defect_mask(
                        rgb_a,
                        rgb_b_norm,
                        bbox,
                        pixel_protos=self.pix_protos_.get(ctype),
                        pixel_mean=self.pix_mean_,
                        pixel_std=self.pix_std_,
                        pixel_scale=self.pix_scale_.get(ctype, 1.0),
                    )
                    anomaly_map[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                        anomaly_map[y0 : y1 + 1, x0 : x1 + 1], loc_heat
                    )
                    pred_mask[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                        pred_mask[y0 : y1 + 1, x0 : x1 + 1], loc_mask
                    )
                elif prob_applied >= self.applied_prob_threshold:
                    entry_predictions[eid] = "applied"
                else:
                    non_comp_idx = int(np.argmax(probs[1:4])) + 1
                    pred_cls = PHASE_C_ENTRY_CLASSES[non_comp_idx]
                    entry_predictions[eid] = pred_cls
                    reasons.append(f"entry_{pred_cls}:{eid}")

        verdict: VerdictType = "reject" if reasons else "accept"
        score = max(out_score if out_flagged else 0.0, max_risk)
        return RevisionPrediction(
            verdict=verdict,
            score=round(float(score), 6),
            anomaly_map=anomaly_map,
            predicted_defect_mask=pred_mask,
            reasons=tuple(reasons),
            entry_predictions=entry_predictions,
        )


def perturb_and_register_samples(
    samples: Sequence[RevisionSample],
    spec: PerturbationSpec,
    *,
    registration: Literal["legacy_int_phase", "fiducial_homography", "rotation_phase"] = "fiducial_homography",
) -> tuple[list[RevisionSample], dict[str, Any]]:
    """Apply ``spec`` perturbation to Rev-B and register back to Rev-A, reporting pixel residuals."""

    out: list[RevisionSample] = []
    residuals: list[float] = []
    methods_used: dict[str, int] = {}

    for idx, sample in enumerate(samples):
        sign = 1 if idx % 2 == 0 else -1
        cfg = AugmentationConfig(
            brightness=1.0 + sign * spec.brightness_delta,
            contrast=spec.contrast,
            noise_std=spec.noise_std,
            translate_x=sign * spec.translate_x,
            translate_y=sign * spec.translate_y,
            rotation_degrees=sign * spec.rotation_degrees,
            perspective=spec.perspective,
            seed=sample.board_seed + sample.sample_seed * 17,
        )
        warped_b, warped_def = augment_pair(sample.rev_b_image, sample.defect_mask, cfg)

        if registration == "legacy_int_phase":
            aligned_b, shift_info = align_to_reference(warped_b, sample.rev_a_image)
            _, aligned_def = translate_pair(
                warped_b, warped_def, int(shift_info["dx"]), int(shift_info["dy"])
            )
            ref_pts = detect_corner_fiducials(sample.rev_a_image)
            post_pts = detect_corner_fiducials(aligned_b)
            if ref_pts is not None and post_pts is not None:
                res = float(
                    np.mean(
                        [
                            math.hypot(p[0] - r[0], p[1] - r[1])
                            for p, r in zip(post_pts, ref_pts, strict=True)
                        ]
                    )
                )
                residuals.append(res)
            methods_used["legacy_int_phase"] = methods_used.get("legacy_int_phase", 0) + 1
        else:
            req_method = "auto" if registration == "fiducial_homography" else "rotation_phase"
            aligned_b, aligned_def_opt, info = register_to_reference(
                warped_b, sample.rev_a_image, mask=warped_def, method=req_method
            )
            assert aligned_def_opt is not None
            aligned_def = aligned_def_opt
            res_val = info.get("fiducial_residual_px")
            if isinstance(res_val, (int, float)):
                residuals.append(float(res_val))
            m_name = str(info["method"])
            methods_used[m_name] = methods_used.get(m_name, 0) + 1

        out.append(
            RevisionSample(
                sample_id=sample.sample_id,
                board_id=sample.board_id,
                board_seed=sample.board_seed,
                sample_seed=sample.sample_seed,
                split=sample.split,
                hard_case=sample.hard_case,
                rev_a_image=sample.rev_a_image,
                rev_b_image=aligned_b,
                authorised_mask=sample.authorised_mask,
                defect_mask=(aligned_def > 127).astype(np.uint8) * 255,
                eco=sample.eco,
                labels=sample.labels,
            )
        )

    reg_stats = {
        "registration_mode": registration,
        "methods_used": methods_used,
        "samples_with_measured_residual": len(residuals),
        "mean_fiducial_residual_px": round(float(np.mean(residuals)), 4) if residuals else None,
        "max_fiducial_residual_px": round(float(np.max(residuals)), 4) if residuals else None,
        "p95_fiducial_residual_px": round(float(np.percentile(residuals, 95)), 4) if residuals else None,
    }
    return out, reg_stats


def benchmark_revision_phase_c(
    *,
    train_samples: Sequence[RevisionSample],
    validation_samples: Sequence[RevisionSample],
    test_samples: Sequence[RevisionSample],
    dinov2_model_path: Path | None = None,
    dino_extractor: _TokenExtractor | None = None,
    include_siamese_cnn: bool = True,
    dataset_root: Path | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase C validation-only tuning, multi-severity frozen test eval, and registration ablation."""

    train_boards = {s.board_id for s in train_samples}
    val_boards = {s.board_id for s in validation_samples}
    test_boards = {s.board_id for s in test_samples}
    if (train_boards & val_boards) or (train_boards & test_boards) or (val_boards & test_boards):
        raise ValueError("Board leakage detected across train/validation/test splits!")

    from .revision_verifier import ECOConditionedVerifier

    # Validation sets: clean + medium-perturbed (registered with fiducial homography)
    val_med, val_reg_stats = perturb_and_register_samples(
        validation_samples, PERTURBATION_LEVELS["medium"], registration="fiducial_homography"
    )
    val_combined = list(validation_samples) + val_med

    # --- Tune Phase B baselines (1a, 1b, 1c, pixel v1) on clean validation (exact Phase B protocol) ---
    best_1a_t, best_1a_obj = 0.12, (-1.0, -1.0, -1.0)
    for t in (0.12, 0.18, 0.26, 0.36):
        obj = _quick_val_objective(validation_samples, NoNoteReferenceBaseline(threshold=t))
        if obj > best_1a_obj:
            best_1a_t, best_1a_obj = t, obj
    baseline_1a = NoNoteReferenceBaseline(threshold=best_1a_t)

    best_1b_t, best_1b_obj = 0.12, (-1.0, -1.0, -1.0)
    for t in (0.12, 0.18, 0.26, 0.36):
        obj = _quick_val_objective(validation_samples, SimpleECOMaskingBaseline(threshold=t, pad=2))
        if obj > best_1b_obj:
            best_1b_t, best_1b_obj = t, obj
    baseline_1b = SimpleECOMaskingBaseline(threshold=best_1b_t, pad=2)

    best_1c_in, best_1c_obj = 0.78, (-1.0, -1.0, -1.0)
    for t_in in (0.55, 0.62, 0.70, 0.78, 0.88):
        obj = _quick_val_objective(
            validation_samples,
            MaskingPlusStrictInsideBaseline(outside_threshold=best_1b_t, inside_threshold=t_in, pad=2),
        )
        if obj > best_1c_obj:
            best_1c_in, best_1c_obj = t_in, obj
    baseline_1c = MaskingPlusStrictInsideBaseline(
        outside_threshold=best_1b_t, inside_threshold=best_1c_in, pad=2
    )

    pixel_v1 = ECOConditionedVerifier(outside_threshold=best_1b_t, seed=seed).fit(train_samples)
    best_v1_p, best_v1_obj = (1.15, 0.65), (-1.0, -1.0, -1.0)
    for t_def in (1.15, 1.35, 1.55):
        for t_app in (0.55, 0.65):
            pixel_v1.inside_defect_threshold = t_def
            pixel_v1.applied_prob_threshold = t_app
            obj = _quick_val_objective(validation_samples, pixel_v1)
            if obj > best_v1_obj:
                best_v1_p, best_v1_obj = (t_def, t_app), obj
    pixel_v1.inside_defect_threshold, pixel_v1.applied_prob_threshold = best_v1_p

    verifiers: list[RevisionVerifierProtocol] = [baseline_1a, baseline_1b, baseline_1c, pixel_v1]
    tuning_log: dict[str, Any] = {
        "no_note_reference": {"threshold": best_1a_t, "val_clean_bal_acc": best_1a_obj[0]},
        "simple_eco_masking": {"threshold": best_1b_t, "val_clean_bal_acc": best_1b_obj[0]},
        "masking_plus_strict_inside": {
            "outside_threshold": best_1b_t,
            "inside_threshold": best_1c_in,
            "val_clean_bal_acc": best_1c_obj[0],
        },
        "eco_conditioned_v1": {
            "outside_threshold": best_1b_t,
            "inside_defect_threshold": best_v1_p[0],
            "applied_prob_threshold": best_v1_p[1],
            "val_clean_bal_acc": best_v1_obj[0],
        },
    }

    import sys

    # --- Fit & tune Phase C Variant A: Frozen DINOv2 ONNX ECO Verifier ---
    if dino_extractor is not None or (dinov2_model_path is not None and Path(dinov2_model_path).exists()):
        sys.stderr.write("[phase-c] fitting DinoV2ECOVerifier...\n")
        sys.stderr.flush()
        t0 = time.perf_counter()
        dino_v2 = DinoV2ECOVerifier(
            model_path=dinov2_model_path,
            extractor=dino_extractor,
            augment_copies=1,
            seed=seed,
        ).fit(train_samples)
        dino_fit_ms = (time.perf_counter() - t0) * 1000.0
        dino_v2.clear_cache()
        sys.stderr.write(f"[phase-c] DinoV2ECOVerifier fitted in {dino_fit_ms / 1000.0:.1f}s; tuning on val...\n")
        sys.stderr.flush()

        # Coordinate-wise validation sweep: outside_threshold first, then (t_app, t_in)
        best_dino_out, best_out_obj = 0.20, (-1.0, -1.0, -1.0)
        for t_out in (0.14, 0.20, 0.26):
            dino_v2.outside_threshold = t_out
            obj = _quick_val_objective(val_combined, dino_v2)
            if obj > best_out_obj:
                best_dino_out, best_out_obj = t_out, obj
        dino_v2.outside_threshold = best_dino_out

        best_dino_p, best_dino_obj = (best_dino_out, 0.55, 0.40), best_out_obj
        for t_app in (0.45, 0.55, 0.65):
            for t_in in (0.35, 0.50):
                dino_v2.applied_prob_threshold = t_app
                dino_v2.inside_defect_prob_threshold = t_in
                obj = _quick_val_objective(val_combined, dino_v2)
                if obj > best_dino_obj:
                    best_dino_p, best_dino_obj = (best_dino_out, t_app, t_in), obj
        (
            dino_v2.outside_threshold,
            dino_v2.applied_prob_threshold,
            dino_v2.inside_defect_prob_threshold,
        ) = best_dino_p
        dino_v2.clear_cache()
        verifiers.append(dino_v2)
        tuning_log[dino_v2.name] = {
            "fit_time_ms": round(dino_fit_ms, 2),
            "selected_outside_threshold": best_dino_p[0],
            "selected_applied_prob_threshold": best_dino_p[1],
            "selected_inside_defect_prob_threshold": best_dino_p[2],
            "val_clean_plus_med_bal_acc": best_dino_obj[0],
        }

    # --- Fit & tune Phase C Variant B: Augmentation-Trained Siamese ECO CNN ---
    if include_siamese_cnn:
        sys.stderr.write("[phase-c] fitting SiameseECOVerifier...\n")
        sys.stderr.flush()
        t0 = time.perf_counter()
        cnn_v2 = SiameseECOVerifier(
            epochs=18, batch_size=64, augment_copies=2, seed=seed
        ).fit(train_samples)
        cnn_fit_ms = (time.perf_counter() - t0) * 1000.0
        sys.stderr.write(f"[phase-c] SiameseECOVerifier fitted in {cnn_fit_ms / 1000.0:.1f}s; tuning on val...\n")
        sys.stderr.flush()

        best_cnn_out, best_c_out_obj = 0.20, (-1.0, -1.0, -1.0)
        for t_out in (0.14, 0.20, 0.26):
            cnn_v2.outside_threshold = t_out
            obj = _quick_val_objective(val_combined, cnn_v2)
            if obj > best_c_out_obj:
                best_cnn_out, best_c_out_obj = t_out, obj
        cnn_v2.outside_threshold = best_cnn_out

        best_cnn_p, best_cnn_obj = (best_cnn_out, 0.55, 0.40), best_c_out_obj
        for t_app in (0.45, 0.55, 0.65):
            for t_in in (0.35, 0.50):
                cnn_v2.applied_prob_threshold = t_app
                cnn_v2.inside_defect_prob_threshold = t_in
                obj = _quick_val_objective(val_combined, cnn_v2)
                if obj > best_cnn_obj:
                    best_cnn_p, best_cnn_obj = (best_cnn_out, t_app, t_in), obj
        (
            cnn_v2.outside_threshold,
            cnn_v2.applied_prob_threshold,
            cnn_v2.inside_defect_prob_threshold,
        ) = best_cnn_p
        verifiers.append(cnn_v2)
        tuning_log[cnn_v2.name] = {
            "fit_time_ms": round(cnn_fit_ms, 2),
            "parameters": cnn_v2.parameter_count_,
            "selected_outside_threshold": best_cnn_p[0],
            "selected_applied_prob_threshold": best_cnn_p[1],
            "selected_inside_defect_prob_threshold": best_cnn_p[2],
            "val_clean_plus_med_bal_acc": best_cnn_obj[0],
        }

    # --- Single frozen evaluation pass across aligned + 3 perturbation severities x registration ablation ---
    t_ev = time.perf_counter()
    sys.stderr.write("[phase-c] evaluating aligned test split...\n")
    sys.stderr.flush()
    aligned_eval = {
        v.name: evaluate_revision_predictions(test_samples, v, n_bootstrap=n_bootstrap, seed=seed)
        for v in verifiers
    }
    sys.stderr.write(f"[phase-c] aligned test done in {time.perf_counter() - t_ev:.1f}s\n")
    sys.stderr.flush()

    perturbed_eval: dict[str, Any] = {}
    for sev_idx, sev_name in enumerate(("mild", "medium", "hard")):
        t_sev = time.perf_counter()
        spec = PERTURBATION_LEVELS[sev_name]
        reg_samples, reg_stats = perturb_and_register_samples(
            test_samples, spec, registration="fiducial_homography"
        )
        leg_samples, leg_stats = perturb_and_register_samples(
            test_samples, spec, registration="legacy_int_phase"
        )
        perturbed_eval[sev_name] = {
            "perturbation": {
                "brightness_delta": spec.brightness_delta,
                "contrast": spec.contrast,
                "noise_std": spec.noise_std,
                "translate_px": [spec.translate_x, spec.translate_y],
                "rotation_degrees": spec.rotation_degrees,
                "perspective": spec.perspective,
            },
            "fiducial_homography": {
                "registration_stats": reg_stats,
                "methods": {
                    v.name: evaluate_revision_predictions(
                        reg_samples, v, n_bootstrap=n_bootstrap, seed=seed + 100 * (sev_idx + 1)
                    )
                    for v in verifiers
                },
            },
            "legacy_int_phase": {
                "registration_stats": leg_stats,
                "methods": {
                    v.name: evaluate_revision_predictions(
                        leg_samples, v, n_bootstrap=n_bootstrap, seed=seed + 500 * (sev_idx + 1)
                    )
                    for v in verifiers
                },
            },
        }
        for v in verifiers:
            if isinstance(v, DinoV2ECOVerifier):
                v.clear_cache()
        sys.stderr.write(f"[phase-c] severity={sev_name} done in {time.perf_counter() - t_sev:.1f}s\n")
        sys.stderr.flush()

    # Evaluate pre-registered Phase C success bar on medium perturbation (exact Phase B failure case)
    success_bar: dict[str, Any] = {}
    for v in verifiers:
        al = aligned_eval[v.name]["overall"]["balanced_accuracy"]
        med_res = perturbed_eval["medium"]["fiducial_homography"]["methods"][v.name]
        med_bal = med_res["overall"]["balanced_accuracy"]
        med_far = med_res["headline_metrics"]["correct_change_false_alarm_rate"]
        success_bar[v.name] = {
            "aligned_balanced_accuracy": al,
            "medium_perturbed_balanced_accuracy": med_bal,
            "medium_perturbed_correct_change_far": med_far,
            "meets_aligned_bar_ge_0.95": al >= 0.95,
            "meets_perturbed_bal_acc_ge_0.85": med_bal >= 0.85,
            "meets_perturbed_far_lt_0.10": med_far < 0.10,
            "passes_all_phase_c_bars": bool(al >= 0.95 and med_bal >= 0.85 and med_far < 0.10),
        }

    manifest_path = Path(dataset_root) / "manifest.csv" if dataset_root else None
    dataset_meta = (
        {"version": "revision-eco-pilot-v1", "manifest_sha256": file_sha256(manifest_path)}
        if (manifest_path and manifest_path.is_file())
        else {"version": "revision-eco-pilot-v1"}
    )
    prov = provenance(
        arguments={
            "train_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "test_samples": len(test_samples),
            "dinov2_model": str(dinov2_model_path) if dinov2_model_path else None,
            "include_siamese_cnn": include_siamese_cnn,
            "n_bootstrap": n_bootstrap,
        },
        dataset=dataset_meta,
        seed=seed,
    )

    return {
        "benchmark": "ECO-Conditioned Bidirectional PCB Revision Verification — Phase C",
        "dataset_version": "revision-eco-pilot-v1",
        "protocol": {
            "train_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "test_samples": len(test_samples),
            "train_unique_boards": len(train_boards),
            "validation_unique_boards": len(val_boards),
            "test_unique_boards": len(test_boards),
            "board_disjoint_across_splits": True,
            "threshold_selection_split": "validation_only",
            "validation_registration_stats": val_reg_stats,
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_confidence": 0.95,
        },
        "validation_tuning": tuning_log,
        "aligned_test_results": aligned_eval,
        "perturbed_test_results": perturbed_eval,
        "success_bar_evaluation": success_bar,
        "provenance": prov,
    }


def run_revision_phase_c_from_dir(
    root: Path,
    *,
    dinov2_model_path: Path | None = None,
    include_siamese_cnn: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load exported Phase A splits from ``root`` and run the full Phase C benchmark."""

    root = Path(root)
    return benchmark_revision_phase_c(
        train_samples=load_revision_split(root, "train"),
        validation_samples=load_revision_split(root, "validation"),
        test_samples=load_revision_split(root, "test"),
        dinov2_model_path=dinov2_model_path,
        include_siamese_cnn=include_siamese_cnn,
        dataset_root=root,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
