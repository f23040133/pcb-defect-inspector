"""Phase B baselines and ECO-conditioned bidirectional verifier for PCB revisions.

Implements three reference-difference baselines and Method v1 for the
ECO-Conditioned Bidirectional Revision Verification pilot:

1a. ``NoNoteReferenceBaseline``: existing reference-difference detector using
    ``Rev-A`` as the reference image without reading the ECO note.
1b. ``SimpleECOMaskingBaseline``: suppresses differences inside ECO bounding
    boxes and runs the reference-difference detector elsewhere.
1c. ``MaskingPlusStrictInsideBaseline``: suppresses normal differences inside
    ECO boxes while inspecting inside ECO boxes with a stricter threshold.
2.  ``ECOConditionedVerifier`` (Method v1): learns per-change-type pixel
    transition coreset prototypes (to suppress only valid authorised transitions
    inside ECO boxes while exposing co-located physical defects) jointly with a
    per-entry spatial-compliance softmax verifier (to detect missing changes,
    partial changes, and wrong/inconsistent ECO notes) strictly from ``train``.

All thresholds are selected strictly on ``validation`` and frozen for ``test``.
At inference time, methods receive ONLY ``(rev_a_image, rev_b_image, eco_dict)``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from .alignment import align_to_reference
from .detector import _as_rgb_float, _box_blur, connected_boxes, inspect_against_reference, topk_score
from .protocol import bootstrap_ci, load_rgb_image, precision_recall_f1
from .provenance import file_sha256, provenance
from .revision import (
    AUTHORISED_CHANGE_TYPES,
    HARD_CASE_TYPES,
    ECOEntry,
    ECONote,
    HardCaseType,
    RevisionSample,
    SplitName,
)
from .transforms import AugmentationConfig, augment_pair, translate_pair

VerdictType = Literal["accept", "reject"]
ENTRY_CLASSES: tuple[str, ...] = ("applied", "missing", "partial", "wrong_note")


def _euclidean_kcenter_coreset(
    points: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Select ``size`` points via farthest-first Euclidean greedy k-centre coreset."""

    if len(points) <= size:
        return points.copy()
    n = len(points)
    selected = np.empty(size, dtype=np.int64)
    first = int(rng.integers(0, n))
    selected[0] = first
    diff0 = points - points[first]
    min_sq = np.sum(diff0 * diff0, axis=1)
    min_sq[first] = -1.0
    for idx in range(1, size):
        nxt = int(np.argmax(min_sq))
        selected[idx] = nxt
        diff = points - points[nxt]
        sq = np.sum(diff * diff, axis=1)
        np.minimum(min_sq, sq, out=min_sq)
        min_sq[nxt] = -1.0
    return points[selected].copy()


@dataclass(frozen=True)
class RevisionPrediction:
    """Unified prediction output for baselines and ECO-conditioned verifiers."""

    verdict: VerdictType
    score: float
    anomaly_map: np.ndarray
    predicted_defect_mask: np.ndarray
    reasons: tuple[str, ...]
    entry_predictions: dict[str, str]


class RevisionVerifierProtocol(Protocol):
    """Common inference interface receiving only (rev_a, rev_b, eco_dict)."""

    name: str

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction: ...


def load_revision_split(root: Path, split: SplitName) -> list[RevisionSample]:
    """Load an exported Phase A split from disk into :class:`RevisionSample` items."""

    root = Path(root)
    split_dir = root / split
    eco_dir = split_dir / "eco"
    if not eco_dir.is_dir():
        raise FileNotFoundError(f"Missing exported revision split directory: {eco_dir}")

    samples: list[RevisionSample] = []
    for eco_path in sorted(eco_dir.glob("*.json")):
        sid = eco_path.stem
        rev_a = load_rgb_image(split_dir / "rev_a" / f"{sid}.png")
        rev_b = load_rgb_image(split_dir / "rev_b" / f"{sid}.png")
        with Image.open(split_dir / "authorised_masks" / f"{sid}.png") as auth_img:
            auth_mask = np.array(auth_img.convert("L"), dtype=np.uint8)
        with Image.open(split_dir / "defect_masks" / f"{sid}.png") as def_img:
            def_mask = np.array(def_img.convert("L"), dtype=np.uint8)

        eco_raw = json.loads(eco_path.read_text(encoding="utf-8"))
        lbl_raw = json.loads((split_dir / "labels" / f"{sid}.json").read_text(encoding="utf-8"))

        entries = tuple(
            ECOEntry(
                entry_id=str(item["entry_id"]),
                change_type=item["change_type"],
                designator=str(item["designator"]),
                bbox=(
                    int(item["bbox"][0]),
                    int(item["bbox"][1]),
                    int(item["bbox"][2]),
                    int(item["bbox"][3]),
                ),
                description=str(item["description"]),
            )
            for item in eco_raw["entries"]
        )
        eco_note = ECONote(
            eco_id=str(eco_raw["eco_id"]),
            board_id=str(eco_raw["board_id"]),
            from_revision=str(eco_raw["from_revision"]),
            to_revision=str(eco_raw["to_revision"]),
            entries=entries,
            natural_language=str(eco_raw["natural_language"]),
        )
        hard_case: HardCaseType = lbl_raw["hard_case"]
        samples.append(
            RevisionSample(
                sample_id=sid,
                board_id=str(lbl_raw["board_id"]),
                board_seed=int(lbl_raw["board_seed"]),
                sample_seed=int(lbl_raw["sample_seed"]),
                split=split,
                hard_case=hard_case,
                rev_a_image=rev_a,
                rev_b_image=rev_b,
                authorised_mask=auth_mask,
                defect_mask=def_mask,
                eco=eco_note,
                labels=lbl_raw,
            )
        )
    if not samples:
        raise ValueError(f"No samples found in {split_dir}")
    return samples


def _eco_union_mask(
    shape: tuple[int, int],
    entries: Sequence[Mapping[str, Any]],
    pad: int = 2,
) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    for entry in entries:
        bbox = entry["bbox"]
        x0 = max(0, int(bbox[0]) - pad)
        y0 = max(0, int(bbox[1]) - pad)
        x1 = min(width - 1, int(bbox[2]) + pad)
        y1 = min(height - 1, int(bbox[3]) + pad)
        if x0 <= x1 and y0 <= y1:
            mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def _boxes_to_mask(
    binary: np.ndarray, boxes: Sequence[Mapping[str, int | float]]
) -> np.ndarray:
    out = np.zeros(binary.shape, dtype=np.uint8)
    for box in boxes:
        x0, y0 = int(box["x_min"]), int(box["y_min"])
        x1, y1 = int(box["x_max"]), int(box["y_max"])
        region = binary[y0 : y1 + 1, x0 : x1 + 1]
        out[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
            out[y0 : y1 + 1, x0 : x1 + 1], (region.astype(np.uint8) * 255)
        )
    return out


class NoNoteReferenceBaseline:
    """Baseline 1a: standard reference difference (Rev-A as reference, ignores ECO)."""

    name = "no_note_reference"

    def __init__(self, threshold: float = 0.18, min_area: int = 40) -> None:
        self.threshold = float(threshold)
        self.min_area = int(min_area)

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        result = inspect_against_reference(rev_b_image, rev_a_image, threshold=self.threshold)
        binary = result.heatmap >= self.threshold
        boxes = connected_boxes(binary, result.heatmap, min_area=self.min_area)
        flagged = bool(boxes and result.score >= self.threshold)
        pred_mask = _boxes_to_mask(binary, boxes) if flagged else np.zeros_like(binary, dtype=np.uint8)
        entry_preds = {str(e["entry_id"]): "unchecked" for e in eco.get("entries", [])}
        return RevisionPrediction(
            verdict="reject" if flagged else "accept",
            score=float(result.score),
            anomaly_map=result.heatmap,
            predicted_defect_mask=pred_mask,
            reasons=("reference_difference",) if flagged else (),
            entry_predictions=entry_preds,
        )


class SimpleECOMaskingBaseline:
    """Baseline 1b: ignore differences inside ECO boxes, run reference detector outside."""

    name = "simple_eco_masking"

    def __init__(self, threshold: float = 0.18, pad: int = 2, min_area: int = 40) -> None:
        self.threshold = float(threshold)
        self.pad = int(pad)
        self.min_area = int(min_area)

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        diff = np.sqrt(np.mean((rgb_b - rgb_a) ** 2, axis=2))
        eco_mask = _eco_union_mask(diff.shape, eco.get("entries", []), pad=self.pad)
        diff_outside = diff.copy()
        diff_outside[eco_mask] = 0.0

        heatmap = np.clip(_box_blur(diff_outside, radius=2) * 1.8, 0.0, 1.0).astype(np.float32)
        score = topk_score(heatmap)
        binary = heatmap >= self.threshold
        boxes = connected_boxes(binary, heatmap, min_area=self.min_area)
        flagged = bool(boxes and score >= self.threshold)
        pred_mask = _boxes_to_mask(binary, boxes) if flagged else np.zeros(diff.shape, dtype=np.uint8)
        entry_preds = {str(e["entry_id"]): "masked_ignored" for e in eco.get("entries", [])}
        return RevisionPrediction(
            verdict="reject" if flagged else "accept",
            score=float(score),
            anomaly_map=heatmap,
            predicted_defect_mask=pred_mask,
            reasons=("outside_eco_difference",) if flagged else (),
            entry_predictions=entry_preds,
        )


class MaskingPlusStrictInsideBaseline:
    """Baseline 1c: simple ECO masking outside + stricter difference threshold inside ECO boxes."""

    name = "masking_plus_strict_inside"

    def __init__(
        self,
        outside_threshold: float = 0.18,
        inside_threshold: float = 0.62,
        pad: int = 2,
        outside_min_area: int = 40,
        inside_min_area: int = 24,
    ) -> None:
        self.outside_threshold = float(outside_threshold)
        self.inside_threshold = float(inside_threshold)
        self.pad = int(pad)
        self.outside_min_area = int(outside_min_area)
        self.inside_min_area = int(inside_min_area)

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        diff = np.sqrt(np.mean((rgb_b - rgb_a) ** 2, axis=2))
        eco_mask = _eco_union_mask(diff.shape, eco.get("entries", []), pad=self.pad)

        diff_out = diff.copy()
        diff_out[eco_mask] = 0.0
        heat_out = np.clip(_box_blur(diff_out, radius=2) * 1.8, 0.0, 1.0).astype(np.float32)
        out_score = topk_score(heat_out)
        bin_out = heat_out >= self.outside_threshold
        boxes_out = connected_boxes(bin_out, heat_out, min_area=self.outside_min_area)
        out_flagged = bool(boxes_out and out_score >= self.outside_threshold)

        # Unclipped smoothed RMS difference inside ECO regions so high thresholds
        # in (0.55, 1.0) remain discriminative rather than clipping at 1.0.
        smooth_in = _box_blur(diff, radius=1).astype(np.float32)
        heat_in = np.where(eco_mask, smooth_in, 0.0).astype(np.float32)
        bin_in = heat_in >= self.inside_threshold
        boxes_in = connected_boxes(bin_in, heat_in, min_area=self.inside_min_area)
        in_flagged = bool(boxes_in)
        in_score = float(np.max(heat_in)) if eco_mask.any() else 0.0

        reasons: list[str] = []
        pred_mask = np.zeros(diff.shape, dtype=np.uint8)
        if out_flagged:
            reasons.append("outside_eco_difference")
            pred_mask = np.maximum(pred_mask, _boxes_to_mask(bin_out, boxes_out))
        if in_flagged:
            reasons.append("strict_inside_spike")
            pred_mask = np.maximum(pred_mask, _boxes_to_mask(bin_in, boxes_in))

        combined_map = np.maximum(heat_out, heat_in).astype(np.float32)
        score = max(
            out_score if out_flagged else 0.0,
            in_score if in_flagged else 0.0,
            min(out_score, 0.99 * self.outside_threshold),
        )
        entry_preds = {str(e["entry_id"]): "strict_threshold_checked" for e in eco.get("entries", [])}
        return RevisionPrediction(
            verdict="reject" if reasons else "accept",
            score=float(score),
            anomaly_map=combined_map,
            predicted_defect_mask=pred_mask,
            reasons=tuple(reasons),
            entry_predictions=entry_preds,
        )


def _pixel_transition_features(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    mean3_a: np.ndarray,
    mean3_b: np.ndarray,
    bbox: Sequence[int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build 17-D per-pixel transition tensor inside ``bbox``."""

    height, width = rgb_a.shape[:2]
    x0 = max(0, min(width - 1, int(bbox[0])))
    y0 = max(0, min(height - 1, int(bbox[1])))
    x1 = max(x0, min(width - 1, int(bbox[2])))
    y1 = max(y0, min(height - 1, int(bbox[3])))

    ra = rgb_a[y0 : y1 + 1, x0 : x1 + 1]
    rb = rgb_b[y0 : y1 + 1, x0 : x1 + 1]
    dr = rb - ra
    ma = mean3_a[y0 : y1 + 1, x0 : x1 + 1]
    mb = mean3_b[y0 : y1 + 1, x0 : x1 + 1]

    bh, bw = ra.shape[:2]
    u = np.broadcast_to(
        (np.linspace(0.0, 1.0, bw, dtype=np.float32) * 0.35)[None, :, None],
        (bh, bw, 1),
    )
    v = np.broadcast_to(
        (np.linspace(0.0, 1.0, bh, dtype=np.float32) * 0.35)[:, None, None],
        (bh, bw, 1),
    )
    feats = np.concatenate([ra, rb, dr, ma, mb, u, v], axis=2).astype(np.float32)
    return feats, (x0, y0, x1, y1)


def _safe_slice_mean(arr: np.ndarray, y_slice: slice, x_slice: slice) -> float:
    sub = arr[y_slice, x_slice]
    if sub.size == 0:
        return float(arr.mean()) if arr.size else 0.0
    return float(sub.mean())


def extract_entry_compliance_features(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    bbox: Sequence[int],
    change_thresh: float = 0.045,
) -> np.ndarray:
    """Extract 22-D spatial & precondition compliance features for one ECO entry."""

    height, width = rgb_a.shape[:2]
    x0 = max(0, min(width - 2, int(bbox[0])))
    y0 = max(0, min(height - 2, int(bbox[1])))
    x1 = max(x0 + 1, min(width - 1, int(bbox[2])))
    y1 = max(y0 + 1, min(height - 1, int(bbox[3])))

    ra = rgb_a[y0 : y1 + 1, x0 : x1 + 1]
    rb = rgb_b[y0 : y1 + 1, x0 : x1 + 1]
    diff_mag = np.linalg.norm(rb - ra, axis=2)
    chg = (diff_mag > change_thresh).astype(np.float32)

    bh, bw = chg.shape
    t1 = max(1, bh // 3)
    t2 = max(t1 + 1, (2 * bh) // 3) if bh >= 3 else bh
    w_mid = max(1, bw // 2)

    f_all = float(chg.mean())
    m_all = float(diff_mag.mean())
    p95_diff = float(np.percentile(diff_mag, 95))
    f_top = _safe_slice_mean(chg, slice(0, t1), slice(None))
    f_mid = _safe_slice_mean(chg, slice(t1, t2), slice(None))
    f_bot = _safe_slice_mean(chg, slice(t2, bh), slice(None))
    f_left = _safe_slice_mean(chg, slice(None), slice(0, w_mid))
    f_right = _safe_slice_mean(chg, slice(None), slice(w_mid, bw))

    core_mask = np.zeros((bh, bw), dtype=bool)
    cy0, cy1 = int(round(bh * 0.2)), max(int(round(bh * 0.2)) + 1, int(round(bh * 0.8)))
    cx0, cx1 = int(round(bw * 0.2)), max(int(round(bw * 0.2)) + 1, int(round(bw * 0.8)))
    core_mask[cy0:cy1, cx0:cx1] = True
    ring_mask = ~core_mask
    if not ring_mask.any():
        ring_mask = core_mask

    f_core = float(chg[core_mask].mean())
    f_ring = float(chg[ring_mask].mean())
    min_lr = min(f_left, f_right)
    min_tb = min(f_top, f_bot)
    min_mb = min(f_mid, f_bot)

    green_a = (ra[..., 1] - np.maximum(ra[..., 0], ra[..., 2])) > 0.08
    green_b = (rb[..., 1] - np.maximum(rb[..., 0], rb[..., 2])) > 0.08
    bright_a = np.min(ra, axis=2) > 0.70
    bright_b = np.min(rb, axis=2) > 0.70

    green_a_core = float(green_a[core_mask].mean())
    green_b_core = float(green_b[core_mask].mean())
    bright_a_core = float(bright_a[core_mask].mean())
    bright_b_core = float(bright_b[core_mask].mean())
    bright_a_ring = float(bright_a[ring_mask].mean())
    bright_b_ring = float(bright_b[ring_mask].mean())

    # Precondition context (+/-6 px around bbox on Rev-A) captures SMD pads vs bare board.
    cx_min = max(0, x0 - 6)
    cy_min = max(0, y0 - 6)
    cx_max = min(width - 1, x1 + 6)
    cy_max = min(height - 1, y1 + 6)
    ra_ctx = rgb_a[cy_min : cy_max + 1, cx_min : cx_max + 1]
    ctx_std_a = float(ra_ctx.std())
    ctx_green_a = float(
        ((ra_ctx[..., 1] - np.maximum(ra_ctx[..., 0], ra_ctx[..., 2])) > 0.08).mean()
    )
    ctx_gold_a = float(
        ((ra_ctx[..., 0] > 0.65) & (ra_ctx[..., 1] > 0.55) & (ra_ctx[..., 2] < 0.48)).mean()
    )

    return np.array(
        [
            f_all,
            m_all,
            p95_diff,
            f_top,
            f_mid,
            f_bot,
            f_left,
            f_right,
            f_core,
            f_ring,
            min_lr,
            min_tb,
            min_mb,
            green_a_core,
            green_b_core,
            bright_a_core,
            bright_b_core,
            bright_a_ring,
            bright_b_ring,
            ctx_std_a,
            ctx_green_a,
            ctx_gold_a,
        ],
        dtype=np.float32,
    )


def _expand_entry_design_vector(
    norm_psi: np.ndarray, change_type: str
) -> np.ndarray:
    one_hot = np.zeros(len(AUTHORISED_CHANGE_TYPES), dtype=np.float32)
    if change_type in AUTHORISED_CHANGE_TYPES:
        one_hot[AUTHORISED_CHANGE_TYPES.index(change_type)] = 1.0  # type: ignore[arg-type]
    interactions = np.outer(one_hot, norm_psi).ravel()
    return np.concatenate(
        [np.array([1.0], dtype=np.float32), one_hot, norm_psi, interactions]
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ECOConditionedVerifier:
    """Method v1: ECO-conditioned pixel-transition coreset + per-entry compliance verifier."""

    name = "eco_conditioned_v1"

    def __init__(
        self,
        *,
        coreset_size: int = 96,
        l2_reg: float = 0.02,
        outside_threshold: float = 0.18,
        inside_defect_threshold: float = 1.45,
        applied_prob_threshold: float = 0.55,
        outside_pad: int = 2,
        outside_min_area: int = 40,
        inside_min_area: int = 16,
        seed: int = 42,
    ) -> None:
        self.coreset_size = int(coreset_size)
        self.l2_reg = float(l2_reg)
        self.outside_threshold = float(outside_threshold)
        self.inside_defect_threshold = float(inside_defect_threshold)
        self.applied_prob_threshold = float(applied_prob_threshold)
        self.outside_pad = int(outside_pad)
        self.outside_min_area = int(outside_min_area)
        self.inside_min_area = int(inside_min_area)
        self.seed = int(seed)

        self.pix_mean_: np.ndarray | None = None
        self.pix_std_: np.ndarray | None = None
        self.prototypes_: dict[str, np.ndarray] = {}
        self.proto_scale_: dict[str, float] = {}

        self.entry_mean_: np.ndarray | None = None
        self.entry_std_: np.ndarray | None = None
        self.entry_weights_: np.ndarray | None = None

    def fit(self, train_samples: Sequence[RevisionSample]) -> ECOConditionedVerifier:
        """Fit per-change-type transition prototypes and entry verifier strictly on ``train``."""

        if not train_samples:
            raise ValueError("train_samples must be non-empty")

        by_type_pixels: dict[str, list[np.ndarray]] = {c: [] for c in AUTHORISED_CHANGE_TYPES}
        entry_feats: list[np.ndarray] = []
        entry_types: list[str] = []
        entry_targets: list[int] = []

        for sample in train_samples:
            rgb_a = _as_rgb_float(sample.rev_a_image)
            rgb_b = _as_rgb_float(sample.rev_b_image)
            mean3_a = _box_blur(rgb_a, radius=1)
            mean3_b = _box_blur(rgb_b, radius=1)
            def_bool = sample.defect_mask > 0

            audit_map = {
                str(item["entry_id"]): str(item["status"])
                for item in sample.labels["eco_entry_audit"]  # type: ignore[attr-defined]
            }
            for entry in sample.eco.entries:
                status = audit_map[entry.entry_id]
                ctype = entry.change_type

                if status == "applied":
                    p_feats, (x0, y0, x1, y1) = _pixel_transition_features(
                        rgb_a, rgb_b, mean3_a, mean3_b, entry.bbox
                    )
                    diff_mag = np.linalg.norm(
                        rgb_b[y0 : y1 + 1, x0 : x1 + 1] - rgb_a[y0 : y1 + 1, x0 : x1 + 1],
                        axis=2,
                    )
                    clean_changed = (diff_mag > 0.035) & (~def_bool[y0 : y1 + 1, x0 : x1 + 1])
                    if np.any(clean_changed):
                        by_type_pixels[ctype].append(p_feats[clean_changed])

                # Exclude co-located inside-defect entries from compliance-head
                # training so clean compliance boundaries are not blurred.
                if sample.hard_case == "defect_inside_authorised":
                    continue
                psi = extract_entry_compliance_features(rgb_a, rgb_b, entry.bbox)
                if status == "applied":
                    target = 0
                elif status == "missing":
                    target = 1
                elif status == "partial":
                    target = 2
                else:
                    target = 3
                entry_feats.append(psi)
                entry_types.append(ctype)
                entry_targets.append(target)

        all_pix_chunks = [chunk for chunks in by_type_pixels.values() for chunk in chunks]
        if not all_pix_chunks:
            raise RuntimeError("No clean authorised change pixels found in train_samples")
        stacked_all = np.concatenate(all_pix_chunks, axis=0)
        self.pix_mean_ = stacked_all.mean(axis=0).astype(np.float32)
        self.pix_std_ = np.maximum(stacked_all.std(axis=0), 0.03).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        for idx_c, ctype in enumerate(AUTHORISED_CHANGE_TYPES):
            chunks = by_type_pixels[ctype]
            raw = np.concatenate(chunks, axis=0) if chunks else stacked_all
            normed = ((raw - self.pix_mean_) / self.pix_std_).astype(np.float32)
            # Cap candidate pool before greedy k-centre to keep fitting sub-second.
            if len(normed) > 4000:
                sel = rng.choice(len(normed), size=4000, replace=False)
                pool = normed[sel]
            else:
                pool = normed
            protos = _euclidean_kcenter_coreset(
                pool, min(self.coreset_size, len(pool)), np.random.default_rng(self.seed + idx_c)
            )
            self.prototypes_[ctype] = protos.astype(np.float32)
            dists = self._min_proto_distance(pool, protos)
            self.proto_scale_[ctype] = max(float(np.percentile(dists, 99)), 0.15)

        # Fit L2-regularised multinomial logistic regression for per-entry compliance.
        psi_mat = np.stack(entry_feats, axis=0)
        self.entry_mean_ = psi_mat.mean(axis=0).astype(np.float32)
        self.entry_std_ = np.maximum(psi_mat.std(axis=0), 0.02).astype(np.float32)
        norm_psi_mat = (psi_mat - self.entry_mean_) / self.entry_std_
        design = np.stack(
            [
                _expand_entry_design_vector(norm_psi_mat[i], entry_types[i])
                for i in range(len(entry_targets))
            ],
            axis=0,
        ).astype(np.float64)

        n_samples, n_dim = design.shape
        n_classes = len(ENTRY_CLASSES)
        y_arr = np.asarray(entry_targets, dtype=np.int64)
        y_onehot = np.eye(n_classes, dtype=np.float64)[y_arr]

        # Inverse-frequency class weighting keeps partial/missing/wrong balanced against applied.
        counts = np.maximum(np.bincount(y_arr, minlength=n_classes), 1)
        class_w = (n_samples / (n_classes * counts)).astype(np.float64)
        sample_w = class_w[y_arr][:, None]
        sample_w /= sample_w.mean()

        weights = np.zeros((n_dim, n_classes), dtype=np.float64)
        reg_mask = np.ones((n_dim, 1), dtype=np.float64)
        reg_mask[0, 0] = 0.0  # do not penalise intercept

        lr = 0.35
        for step in range(550):
            probs = _softmax(design @ weights)
            grad = (design.T @ ((probs - y_onehot) * sample_w)) / n_samples
            grad += self.l2_reg * reg_mask * weights
            decay = 0.5 * (1.0 + np.cos(np.pi * step / 550.0))
            weights -= (lr * max(0.15, float(decay))) * grad

        self.entry_weights_ = weights.astype(np.float32)
        return self

    @staticmethod
    def _min_proto_distance(points: np.ndarray, protos: np.ndarray) -> np.ndarray:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        p_norm = np.sum(points * points, axis=1, keepdims=True)
        q_norm = np.sum(protos * protos, axis=1)[None, :]
        sq = np.maximum(p_norm + q_norm - 2.0 * (points @ protos.T), 0.0)
        return np.sqrt(np.min(sq, axis=1)).astype(np.float32)

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        if (
            self.pix_mean_ is None
            or self.pix_std_ is None
            or self.entry_mean_ is None
            or self.entry_std_ is None
            or self.entry_weights_ is None
        ):
            raise RuntimeError("ECOConditionedVerifier must be fitted before predict()")

        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        height, width = rgb_a.shape[:2]
        entries = list(eco.get("entries", []))

        # 1. Outside-ECO unauthorised difference / defect detection
        diff = np.sqrt(np.mean((rgb_b - rgb_a) ** 2, axis=2))
        eco_mask = _eco_union_mask((height, width), entries, pad=self.outside_pad)
        diff_out = diff.copy()
        diff_out[eco_mask] = 0.0
        heat_out = np.clip(_box_blur(diff_out, radius=2) * 1.8, 0.0, 1.0).astype(np.float32)
        out_score = topk_score(heat_out)
        bin_out = heat_out >= self.outside_threshold
        boxes_out = connected_boxes(bin_out, heat_out, min_area=self.outside_min_area)
        out_flagged = bool(boxes_out and out_score >= self.outside_threshold)

        reasons: list[str] = []
        pred_defect_mask = np.zeros((height, width), dtype=np.uint8)
        anomaly_map = heat_out.copy()
        if out_flagged:
            reasons.append("outside_unauthorised_change_or_defect")
            pred_defect_mask = np.maximum(pred_defect_mask, _boxes_to_mask(bin_out, boxes_out))

        # 2. Inside-ECO type-conditioned transition residual + forward entry compliance
        mean3_a = _box_blur(rgb_a, radius=1)
        mean3_b = _box_blur(rgb_b, radius=1)
        entry_predictions: dict[str, str] = {}
        max_compliance_risk = 0.0
        max_inside_score = 0.0

        for entry in entries:
            eid = str(entry["entry_id"])
            ctype = str(entry["change_type"])
            bbox = entry["bbox"]

            p_feats, (x0, y0, x1, y1) = _pixel_transition_features(
                rgb_a, rgb_b, mean3_a, mean3_b, bbox
            )
            sub_diff = np.linalg.norm(
                rgb_b[y0 : y1 + 1, x0 : x1 + 1] - rgb_a[y0 : y1 + 1, x0 : x1 + 1],
                axis=2,
            )
            active = sub_diff > 0.035
            bh, bw = active.shape
            res_grid = np.zeros((bh, bw), dtype=np.float32)
            if np.any(active) and ctype in self.prototypes_:
                flat = ((p_feats[active] - self.pix_mean_) / self.pix_std_).astype(np.float32)
                dists = self._min_proto_distance(flat, self.prototypes_[ctype])
                res_grid[active] = dists / self.proto_scale_[ctype]

            smooth_res = _box_blur(res_grid, radius=1).astype(np.float32)
            norm_inside_heat = np.clip(
                smooth_res / max(self.inside_defect_threshold * 1.5, 1e-6), 0.0, 1.0
            ).astype(np.float32)
            anomaly_map[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                anomaly_map[y0 : y1 + 1, x0 : x1 + 1], norm_inside_heat
            )

            bin_in = smooth_res >= self.inside_defect_threshold
            boxes_in = connected_boxes(bin_in, smooth_res, min_area=self.inside_min_area)
            if boxes_in:
                max_inside_score = max(max_inside_score, float(np.max(smooth_res)))
                reasons.append(f"inside_authorised_defect:{eid}")
                local_mask = _boxes_to_mask(bin_in, boxes_in)
                pred_defect_mask[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(
                    pred_defect_mask[y0 : y1 + 1, x0 : x1 + 1], local_mask
                )
                entry_predictions[eid] = "applied_with_inside_defect"
                continue

            # Forward compliance verification for this ECO entry
            psi = extract_entry_compliance_features(rgb_a, rgb_b, bbox)
            norm_psi = (psi - self.entry_mean_) / self.entry_std_
            x_vec = _expand_entry_design_vector(norm_psi, ctype)
            probs = _softmax((x_vec @ self.entry_weights_)[None, :])[0]
            prob_applied = float(probs[0])
            max_compliance_risk = max(max_compliance_risk, 1.0 - prob_applied)

            if prob_applied >= self.applied_prob_threshold:
                entry_predictions[eid] = "applied"
            else:
                non_comp_idx = int(np.argmax(probs[1:])) + 1
                pred_cls = ENTRY_CLASSES[non_comp_idx]
                entry_predictions[eid] = pred_cls
                reasons.append(f"entry_{pred_cls}:{eid}")

        verdict: VerdictType = "reject" if reasons else "accept"
        overall_score = max(
            out_score if out_flagged else 0.0,
            min(1.0, max_inside_score / max(self.inside_defect_threshold, 1e-6))
            if max_inside_score > 0.0
            else 0.0,
            max_compliance_risk,
        )
        return RevisionPrediction(
            verdict=verdict,
            score=round(float(overall_score), 6),
            anomaly_map=anomaly_map,
            predicted_defect_mask=pred_defect_mask,
            reasons=tuple(reasons),
            entry_predictions=entry_predictions,
        )


def evaluate_revision_predictions(
    samples: Sequence[RevisionSample],
    verifier: RevisionVerifierProtocol,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a verifier on a split with per-category metrics and 95% bootstrap CIs."""

    if not samples:
        raise ValueError("samples must be non-empty")

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for sample in samples:
        pred = verifier.predict(
            sample.rev_a_image, sample.rev_b_image, sample.eco.to_dict()
        )
        gt_reject = sample.labels["verdict"] == "reject"
        pred_reject = pred.verdict == "reject"

        gt_def = sample.defect_mask > 0
        pred_def = pred.predicted_defect_mask > 0
        def_tp = int(np.count_nonzero(gt_def & pred_def))
        def_fp = int(np.count_nonzero((~gt_def) & pred_def))
        def_fn = int(np.count_nonzero(gt_def & (~pred_def)))
        gt_def_px = int(np.count_nonzero(gt_def))
        localised = bool(
            pred_reject
            and gt_def_px > 0
            and (def_tp >= max(8, int(0.08 * gt_def_px)))
        )

        rows.append(
            {
                "sample_id": sample.sample_id,
                "board_id": sample.board_id,
                "hard_case": sample.hard_case,
                "gt_reject": gt_reject,
                "pred_reject": pred_reject,
                "has_defect": bool(sample.labels["has_unauthorised_defect"]),
                "defect_inside": bool(sample.labels["defect_inside_authorised"]),
                "defect_type": sample.labels["defect_type"],
                "wrong_subtype": sample.labels.get("wrong_note_subtype"),
                "localised_defect": localised,
                "def_tp": def_tp,
                "def_fp": def_fp,
                "def_fn": def_fn,
                "reasons": list(pred.reasons),
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(samples)

    def _subset_rate(
        sub: Sequence[dict[str, Any]], key: str = "pred_reject"
    ) -> float:
        if not sub:
            return 0.0
        return sum(1 for r in sub if r[key]) / len(sub)

    def _balanced_acc(items: Sequence[dict[str, Any]]) -> float:
        acc_rows = [r for r in items if not r["gt_reject"]]
        rej_rows = [r for r in items if r["gt_reject"]]
        spec = (
            sum(1 for r in acc_rows if not r["pred_reject"]) / len(acc_rows)
            if acc_rows
            else 0.0
        )
        sens = (
            sum(1 for r in rej_rows if r["pred_reject"]) / len(rej_rows)
            if rej_rows
            else 0.0
        )
        return 0.5 * (spec + sens)

    def _reject_f1(items: Sequence[dict[str, Any]]) -> float:
        tp = sum(1 for r in items if r["gt_reject"] and r["pred_reject"])
        fp = sum(1 for r in items if (not r["gt_reject"]) and r["pred_reject"])
        fn = sum(1 for r in items if r["gt_reject"] and (not r["pred_reject"]))
        return precision_recall_f1(tp, fp, fn)["f1"]

    def _pixel_f1(items: Sequence[dict[str, Any]]) -> float:
        tp = sum(int(r["def_tp"]) for r in items)
        fp = sum(int(r["def_fp"]) for r in items)
        fn = sum(int(r["def_fn"]) for r in items)
        return precision_recall_f1(tp, fp, fn)["f1"]

    correct_rows = [r for r in rows if r["hard_case"] == "correct_change"]
    inside_rows = [r for r in rows if r["hard_case"] == "defect_inside_authorised"]
    outside_rows = [r for r in rows if r["hard_case"] == "defect_outside_authorised"]
    missing_rows = [r for r in rows if r["hard_case"] == "missing_authorised_change"]
    partial_rows = [r for r in rows if r["hard_case"] == "partial_change"]
    miss_part_rows = missing_rows + partial_rows
    incomplete_rows = [r for r in rows if r["hard_case"] == "incomplete_note"]
    wrong_rows = [r for r in rows if r["hard_case"] == "wrong_note"]
    note_inc_rows = incomplete_rows + wrong_rows

    tp_b = sum(1 for r in rows if r["gt_reject"] and r["pred_reject"])
    fp_b = sum(1 for r in rows if (not r["gt_reject"]) and r["pred_reject"])
    fn_b = sum(1 for r in rows if r["gt_reject"] and (not r["pred_reject"]))
    tn_b = sum(1 for r in rows if (not r["gt_reject"]) and (not r["pred_reject"]))
    prf_board = precision_recall_f1(tp_b, fp_b, fn_b)

    def _ci_if_nonempty(
        sub: Sequence[dict[str, Any]],
        fn: Any,
        seed_offset: int = 0,
    ) -> dict[str, float] | None:
        if not sub:
            return None
        return bootstrap_ci(
            sub, fn, n_resamples=n_bootstrap, seed=seed + seed_offset
        )

    per_hard_case: dict[str, dict[str, Any]] = {}
    for idx_h, hcase in enumerate(HARD_CASE_TYPES):
        h_rows = [r for r in rows if r["hard_case"] == hcase]
        target_reject = hcase != "correct_change"
        correct_decisions = sum(
            1 for r in h_rows if bool(r["pred_reject"]) == target_reject
        )
        per_hard_case[hcase] = {
            "samples": len(h_rows),
            "target_verdict": "reject" if target_reject else "accept",
            "predicted_reject_count": sum(1 for r in h_rows if r["pred_reject"]),
            "decision_accuracy": round(
                correct_decisions / len(h_rows), 6
            )
            if h_rows
            else 0.0,
            "reject_rate": round(_subset_rate(h_rows, "pred_reject"), 6),
            "reject_rate_ci": _ci_if_nonempty(
                h_rows, lambda s: _subset_rate(s, "pred_reject"), seed_offset=10 + idx_h
            ),
        }

    return {
        "method": verifier.name,
        "samples": len(rows),
        "confusion": {"tp_reject": tp_b, "fp_reject": fp_b, "tn_accept": tn_b, "fn_reject": fn_b},
        "overall": {
            "raw_accuracy": round((tp_b + tn_b) / len(rows), 6),
            "balanced_accuracy": round(_balanced_acc(rows), 6),
            "balanced_accuracy_ci": bootstrap_ci(
                rows, _balanced_acc, n_resamples=n_bootstrap, seed=seed
            ),
            "reject_precision": prf_board["precision"],
            "reject_recall": prf_board["recall"],
            "reject_f1": prf_board["f1"],
            "reject_f1_ci": bootstrap_ci(
                rows, _reject_f1, n_resamples=n_bootstrap, seed=seed + 1
            ),
        },
        "headline_metrics": {
            "correct_change_false_alarm_rate": round(
                _subset_rate(correct_rows, "pred_reject"), 6
            ),
            "correct_change_false_alarm_rate_ci": _ci_if_nonempty(
                correct_rows, lambda s: _subset_rate(s, "pred_reject"), 2
            ),
            "defect_inside_authorised_board_recall": round(
                _subset_rate(inside_rows, "pred_reject"), 6
            ),
            "defect_inside_authorised_board_recall_ci": _ci_if_nonempty(
                inside_rows, lambda s: _subset_rate(s, "pred_reject"), 3
            ),
            "defect_inside_authorised_localisation_recall": round(
                _subset_rate(inside_rows, "localised_defect"), 6
            ),
            "defect_inside_authorised_localisation_recall_ci": _ci_if_nonempty(
                inside_rows, lambda s: _subset_rate(s, "localised_defect"), 4
            ),
            "defect_inside_authorised_pixel_f1": round(_pixel_f1(inside_rows), 6),
            "defect_outside_authorised_board_recall": round(
                _subset_rate(outside_rows, "pred_reject"), 6
            ),
            "defect_outside_authorised_board_recall_ci": _ci_if_nonempty(
                outside_rows, lambda s: _subset_rate(s, "pred_reject"), 5
            ),
            "defect_outside_authorised_localisation_recall": round(
                _subset_rate(outside_rows, "localised_defect"), 6
            ),
            "defect_outside_authorised_localisation_recall_ci": _ci_if_nonempty(
                outside_rows, lambda s: _subset_rate(s, "localised_defect"), 6
            ),
            "defect_outside_authorised_pixel_f1": round(_pixel_f1(outside_rows), 6),
            "missing_or_partial_detection_rate": round(
                _subset_rate(miss_part_rows, "pred_reject"), 6
            ),
            "missing_or_partial_detection_rate_ci": _ci_if_nonempty(
                miss_part_rows, lambda s: _subset_rate(s, "pred_reject"), 7
            ),
            "missing_change_detection_rate": round(
                _subset_rate(missing_rows, "pred_reject"), 6
            ),
            "partial_change_detection_rate": round(
                _subset_rate(partial_rows, "pred_reject"), 6
            ),
            "incomplete_note_detection_rate": round(
                _subset_rate(incomplete_rows, "pred_reject"), 6
            ),
            "incomplete_note_detection_rate_ci": _ci_if_nonempty(
                incomplete_rows, lambda s: _subset_rate(s, "pred_reject"), 8
            ),
            "wrong_note_detection_rate": round(
                _subset_rate(wrong_rows, "pred_reject"), 6
            ),
            "wrong_note_detection_rate_ci": _ci_if_nonempty(
                wrong_rows, lambda s: _subset_rate(s, "pred_reject"), 9
            ),
            "note_inconsistency_detection_rate": round(
                _subset_rate(note_inc_rows, "pred_reject"), 6
            ),
            "note_inconsistency_detection_rate_ci": _ci_if_nonempty(
                note_inc_rows, lambda s: _subset_rate(s, "pred_reject"), 10
            ),
        },
        "per_hard_case": per_hard_case,
        "latency_ms_per_sample": round(elapsed_ms, 3),
        "failures": [
            {
                "sample_id": r["sample_id"],
                "hard_case": r["hard_case"],
                "gt_verdict": "reject" if r["gt_reject"] else "accept",
                "pred_verdict": "reject" if r["pred_reject"] else "accept",
                "defect_type": r["defect_type"],
                "wrong_subtype": r["wrong_subtype"],
                "reasons": r["reasons"],
            }
            for r in rows
            if r["gt_reject"] != r["pred_reject"]
            or (r["has_defect"] and not r["localised_defect"])
        ],
    }


def _quick_val_objective(
    samples: Sequence[RevisionSample], verifier: RevisionVerifierProtocol
) -> tuple[float, float, float]:
    """Return ``(balanced_accuracy, inside_loc_recall, reject_f1)`` on validation."""

    acc_ok = 0
    acc_tot = 0
    rej_ok = 0
    rej_tot = 0
    in_loc = 0
    in_tot = 0
    tp = fp = fn = 0

    for sample in samples:
        pred = verifier.predict(
            sample.rev_a_image, sample.rev_b_image, sample.eco.to_dict()
        )
        gt_rej = sample.labels["verdict"] == "reject"
        pr_rej = pred.verdict == "reject"
        if gt_rej:
            rej_tot += 1
            if pr_rej:
                rej_ok += 1
                tp += 1
            else:
                fn += 1
        else:
            acc_tot += 1
            if not pr_rej:
                acc_ok += 1
            else:
                fp += 1
        if sample.hard_case == "defect_inside_authorised":
            in_tot += 1
            gt_def = sample.defect_mask > 0
            gt_px = int(np.count_nonzero(gt_def))
            ov = int(np.count_nonzero(gt_def & (pred.predicted_defect_mask > 0)))
            if pr_rej and gt_px > 0 and ov >= max(8, int(0.08 * gt_px)):
                in_loc += 1

    spec = acc_ok / max(1, acc_tot)
    sens = rej_ok / max(1, rej_tot)
    bal = 0.5 * (spec + sens)
    f1 = precision_recall_f1(tp, fp, fn)["f1"]
    in_rec = in_loc / max(1, in_tot)
    return (round(bal, 6), round(in_rec, 6), round(f1, 6))


def perturb_and_align_samples(
    samples: Sequence[RevisionSample],
    *,
    brightness: float = 1.06,
    contrast: float = 0.94,
    noise_std: float = 3.2,
    shift_x: int = 2,
    shift_y: int = -2,
    rotation_degrees: float = 0.7,
) -> list[RevisionSample]:
    """Apply realistic camera jitter + lighting shift to Rev-B and phase-align back to Rev-A."""

    perturbed: list[RevisionSample] = []
    for idx, sample in enumerate(samples):
        sign = 1 if idx % 2 == 0 else -1
        cfg = AugmentationConfig(
            brightness=1.0 + sign * (brightness - 1.0),
            contrast=contrast,
            noise_std=noise_std,
            translate_x=sign * shift_x,
            translate_y=sign * shift_y,
            rotation_degrees=sign * rotation_degrees,
            seed=sample.board_seed + sample.sample_seed * 17,
        )
        warped_b, warped_def = augment_pair(sample.rev_b_image, sample.defect_mask, cfg)
        aligned_b, shift_info = align_to_reference(warped_b, sample.rev_a_image)
        _, aligned_def = translate_pair(
            warped_b, warped_def, int(shift_info["dx"]), int(shift_info["dy"])
        )
        perturbed.append(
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
    return perturbed


def benchmark_revision_phase_b(
    *,
    train_samples: Sequence[RevisionSample],
    validation_samples: Sequence[RevisionSample],
    test_samples: Sequence[RevisionSample],
    dataset_root: Path | None = None,
    n_bootstrap: int = 1000,
    include_stress_test: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Method v1 on ``train``, tune all thresholds on ``validation``, evaluate once on ``test``."""

    # Verify board disjointness across splits before running any experiment.
    train_boards = {s.board_id for s in train_samples}
    val_boards = {s.board_id for s in validation_samples}
    test_boards = {s.board_id for s in test_samples}
    if (train_boards & val_boards) or (train_boards & test_boards) or (val_boards & test_boards):
        raise ValueError("Board leakage detected across train/validation/test splits!")

    # 1a. Tune NoNoteReferenceBaseline threshold on validation
    cand_thresh = (0.12, 0.18, 0.26, 0.36, 0.50, 0.65, 0.80, 0.92)
    best_1a_t = 0.18
    best_1a_obj = (-1.0, -1.0, -1.0)
    sweep_1a: list[dict[str, Any]] = []
    for t in cand_thresh:
        m = NoNoteReferenceBaseline(threshold=t)
        obj = _quick_val_objective(validation_samples, m)
        sweep_1a.append({"threshold": t, "val_balanced_accuracy": obj[0], "val_reject_f1": obj[2]})
        if obj > best_1a_obj:
            best_1a_obj = obj
            best_1a_t = t
    baseline_1a = NoNoteReferenceBaseline(threshold=best_1a_t)

    # 1b. Tune SimpleECOMaskingBaseline threshold on validation
    best_1b_t = 0.18
    best_1b_obj = (-1.0, -1.0, -1.0)
    sweep_1b: list[dict[str, Any]] = []
    for t in (0.12, 0.18, 0.26, 0.36, 0.48):
        m_1b = SimpleECOMaskingBaseline(threshold=t, pad=2)
        obj = _quick_val_objective(validation_samples, m_1b)
        sweep_1b.append({"threshold": t, "val_balanced_accuracy": obj[0], "val_reject_f1": obj[2]})
        if obj > best_1b_obj:
            best_1b_obj = obj
            best_1b_t = t
    baseline_1b = SimpleECOMaskingBaseline(threshold=best_1b_t, pad=2)

    # 1c. Tune MaskingPlusStrictInsideBaseline inside_threshold on validation
    best_1c_in = 0.60
    best_1c_obj = (-1.0, -1.0, -1.0)
    sweep_1c: list[dict[str, Any]] = []
    for t_in in (0.35, 0.45, 0.55, 0.62, 0.70, 0.78, 0.88):
        m_1c = MaskingPlusStrictInsideBaseline(
            outside_threshold=best_1b_t, inside_threshold=t_in, pad=2
        )
        obj = _quick_val_objective(validation_samples, m_1c)
        sweep_1c.append(
            {
                "outside_threshold": best_1b_t,
                "inside_threshold": t_in,
                "val_balanced_accuracy": obj[0],
                "val_inside_loc_recall": obj[1],
                "val_reject_f1": obj[2],
            }
        )
        if obj > best_1c_obj:
            best_1c_obj = obj
            best_1c_in = t_in
    baseline_1c = MaskingPlusStrictInsideBaseline(
        outside_threshold=best_1b_t, inside_threshold=best_1c_in, pad=2
    )

    # 2. Fit Method v1 strictly on train, then select thresholds strictly on validation
    t_fit0 = time.perf_counter()
    method_v1 = ECOConditionedVerifier(
        outside_threshold=best_1b_t, seed=seed
    ).fit(train_samples)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    best_v1_params = (1.45, 0.55)
    best_v1_obj = (-1.0, -1.0, -1.0)
    sweep_v1: list[dict[str, Any]] = []
    for t_def in (1.15, 1.35, 1.55, 1.80, 2.10):
        for t_app in (0.45, 0.55, 0.65):
            method_v1.inside_defect_threshold = t_def
            method_v1.applied_prob_threshold = t_app
            obj = _quick_val_objective(validation_samples, method_v1)
            sweep_v1.append(
                {
                    "inside_defect_threshold": t_def,
                    "applied_prob_threshold": t_app,
                    "val_balanced_accuracy": obj[0],
                    "val_inside_loc_recall": obj[1],
                    "val_reject_f1": obj[2],
                }
            )
            if obj > best_v1_obj:
                best_v1_obj = obj
                best_v1_params = (t_def, t_app)

    method_v1.inside_defect_threshold, method_v1.applied_prob_threshold = best_v1_params

    verifiers: list[RevisionVerifierProtocol] = [
        baseline_1a,
        baseline_1b,
        baseline_1c,
        method_v1,
    ]

    # Single frozen evaluation pass on the unseen test split
    test_results = {
        v.name: evaluate_revision_predictions(
            test_samples, v, n_bootstrap=n_bootstrap, seed=seed
        )
        for v in verifiers
    }

    stress_results: dict[str, Any] | None = None
    if include_stress_test:
        stressed_test = perturb_and_align_samples(test_samples)
        stress_results = {
            "perturbation": {
                "brightness": "+/-6%",
                "contrast": "0.94",
                "noise_std": 3.2,
                "shift_px": "(+/-2, -/+2)",
                "rotation_degrees": "+/-0.7",
                "re_alignment": "integer phase-correlation (align_to_reference)",
            },
            "methods": {
                v.name: evaluate_revision_predictions(
                    stressed_test, v, n_bootstrap=n_bootstrap, seed=seed + 100
                )
                for v in verifiers
            },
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
            "train_boards": len(train_boards),
            "validation_boards": len(val_boards),
            "test_boards": len(test_boards),
            "n_bootstrap": n_bootstrap,
        },
        dataset=dataset_meta,
        seed=seed,
    )

    return {
        "benchmark": "ECO-Conditioned Bidirectional PCB Revision Verification — Phase B",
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
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_confidence": 0.95,
        },
        "validation_tuning": {
            "no_note_reference": {
                "selected_threshold": best_1a_t,
                "val_balanced_accuracy": best_1a_obj[0],
                "sweep": sweep_1a,
            },
            "simple_eco_masking": {
                "selected_threshold": best_1b_t,
                "val_balanced_accuracy": best_1b_obj[0],
                "sweep": sweep_1b,
            },
            "masking_plus_strict_inside": {
                "selected_outside_threshold": best_1b_t,
                "selected_inside_threshold": best_1c_in,
                "val_balanced_accuracy": best_1c_obj[0],
                "sweep": sweep_1c,
            },
            "eco_conditioned_v1": {
                "fit_time_ms": round(fit_ms, 2),
                "selected_outside_threshold": best_1b_t,
                "selected_inside_defect_threshold": best_v1_params[0],
                "selected_applied_prob_threshold": best_v1_params[1],
                "val_balanced_accuracy": best_v1_obj[0],
                "sweep": sweep_v1,
            },
        },
        "frozen_test_results": test_results,
        "camera_perturbation_stress_test": stress_results,
        "provenance": prov,
    }


def run_revision_phase_b_from_dir(
    root: Path,
    *,
    n_bootstrap: int = 1000,
    include_stress_test: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Load ``train``, ``validation``, and ``test`` from ``root`` and run Phase B benchmark."""

    root = Path(root)
    train_s = load_revision_split(root, "train")
    val_s = load_revision_split(root, "validation")
    test_s = load_revision_split(root, "test")
    return benchmark_revision_phase_b(
        train_samples=train_s,
        validation_samples=val_s,
        test_samples=test_s,
        dataset_root=root,
        n_bootstrap=n_bootstrap,
        include_stress_test=include_stress_test,
        seed=seed,
    )
