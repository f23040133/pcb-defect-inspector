"""Phase E: Patch-NCC outside-ECO head, free-text NL-ECO parsing, uncertainty abstention & 1k scale-up.

Builds directly on Phase C without altering Phase A/B/C modules:
1. ``local_zncc_dissimilarity`` + ``outside_eco_patch_ncc_check`` replace the Phase C
   outside-ECO raw-RGB detector with a local structural Patch-NCC + matched-PSF
   shift-tolerant detector that is invariant to local affine brightness/contrast shifts.
2. ``generate_free_text_eco_note`` + ``parse_free_text_eco`` support messy shop-floor
   technician notes (paraphrases, abbreviations, minor typos, approximate coordinates,
   and coarse quadrant hints).
3. ``SiameseECOVerifierV3`` extends ``SiameseECOVerifier`` with the Patch-NCC outside
   head, optional NL-ECO parsing, per-entry confidence scores, and a board-level
   ``needs_human_review`` abstention band.
4. ``benchmark_revision_phase_e`` runs the strict frozen validation-only protocol across
   the 200-sample pilot and (optionally) a 1,000-sample board-disjoint scale-up pilot.
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .detector import _as_rgb_float, _box_blur, connected_boxes, topk_score
from .protocol import bootstrap_ci, box_iou, precision_recall_f1
from .provenance import file_sha256, provenance
from .revision import (
    AUTHORISED_CHANGE_TYPES,
    AuthorisedChangeType,
    ECOEntry,
    ECONote,
    RevisionSample,
    plan_revision_dataset_samples,
)
from .revision_features import (
    PERTURBATION_LEVELS,
    PHASE_C_ENTRY_CLASSES,
    SiameseECOVerifier,
    _crop_cnn_tensor,
    _localise_inside_defect_mask,
    _outside_eco_shift_tolerant_check,
    _valid_fov_mask,
    perturb_and_register_samples,
    photometric_normalise,
    shift_tolerant_rgb_diff,
)
from .revision_verifier import (
    RevisionPrediction,
    VerdictType,
    _boxes_to_mask,
    _eco_union_mask,
    evaluate_revision_predictions,
    load_revision_split,
)

TriVerdictType = Literal["accept", "reject", "needs_human_review"]


@dataclass(frozen=True)
class RevisionUncertaintyPrediction:
    """Extended prediction with per-entry confidences and human-review abstention band."""

    base: RevisionPrediction
    tri_verdict: TriVerdictType
    board_confidence: float
    outside_confidence: float
    entry_confidences: dict[str, float]
    parse_confidences: dict[str, float]


# ---------------------------------------------------------------------------
# 1. Patch-NCC + matched-PSF shift-tolerant outside-ECO anomaly head
# ---------------------------------------------------------------------------


def local_zncc_dissimilarity(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    radius: int = 4,
    eps: float = 0.012,
) -> np.ndarray:
    """Compute ``1 - ZNCC`` over a ``(2*radius+1)^2`` local window (invariant to local gain/bias)."""

    la = rgb_a.mean(axis=2).astype(np.float32)
    lb = rgb_b.mean(axis=2).astype(np.float32)
    ma = _box_blur(la, radius=radius)
    mb = _box_blur(lb, radius=radius)
    va = np.maximum(_box_blur(la * la, radius=radius) - ma * ma, 0.0)
    vb = np.maximum(_box_blur(lb * lb, radius=radius) - mb * mb, 0.0)
    cov = _box_blur(la * lb, radius=radius) - ma * mb
    zncc = (cov + np.float32(eps)) / np.sqrt((va + np.float32(eps)) * (vb + np.float32(eps)))
    return np.clip(1.0 - zncc, 0.0, 1.0).astype(np.float32)


def outside_eco_patch_ncc_check(
    rgb_a: np.ndarray,
    rgb_b_norm: np.ndarray,
    entries: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 0.16,
    pad: int = 5,
    min_area: int = 36,
    border: int = 10,
) -> tuple[bool, float, np.ndarray, np.ndarray]:
    """Patch-NCC + matched-PSF shift-tolerant outside-ECO anomaly detector."""

    h, w = rgb_a.shape[:2]
    valid = _valid_fov_mask(rgb_b_norm, border=border)
    eco_mask = _eco_union_mask((h, w), entries, pad=pad)

    # Symmetric 3x3 pre-blur matches bilinear resampling PSF across both images.
    sa = _box_blur(rgb_a, radius=1)
    sb = _box_blur(rgb_b_norm, radius=1)
    ncc_d = local_zncc_dissimilarity(sa, sb, radius=4, eps=0.012)
    st_d = shift_tolerant_rgb_diff(sa, sb, radius=1)
    heatmap = np.clip(0.55 * ncc_d + 0.45 * np.clip(st_d * 1.5, 0.0, 1.0), 0.0, 1.0).astype(
        np.float32
    )
    heatmap[eco_mask | (~valid)] = 0.0

    score = topk_score(heatmap, k=128)
    binary = heatmap >= threshold
    boxes = connected_boxes(binary, heatmap, min_area=min_area)
    flagged = bool(boxes and score >= threshold)
    mask = _boxes_to_mask(binary, boxes) if flagged else np.zeros((h, w), dtype=np.uint8)
    return flagged, float(score), heatmap, mask


# ---------------------------------------------------------------------------
# 2. Free-text technician ECO note generator & fuzzy parser
# ---------------------------------------------------------------------------

_PARAPHRASES: dict[AuthorisedChangeType, tuple[str, ...]] = {
    "component_added": (
        "pls populate {desig}",
        "mount new part {desig}",
        "add comp {desig} on empty pads",
        "stuff {desig} (new)",
        "install part {desig}",
    ),
    "component_removed": (
        "DNP {desig}",
        "depopulate {desig} and mark dnp",
        "remove comp {desig}",
        "pull {desig} (do not populate)",
        "omit part {desig}",
    ),
    "component_value_changed": (
        "swap {desig} pkg/val",
        "chg {desig} value to new rev",
        "replace {desig} w/ updated part",
        "sub comp {desig} val",
        "update package on {desig}",
    ),
    "trace_reroute": (
        "reroute trace {desig} lower",
        "re-route copper track {desig}",
        "move net {desig} via bottom channel",
        "jumper trace {desig}",
        "reroute {desig} path",
    ),
    "silkscreen_changed": (
        "fix silk {desig}",
        "update silkscreen text {desig}",
        "chg legend {desig}",
        "revise marking on {desig}",
        "update silk callout {desig}",
    ),
}

_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("populate", "populat"),
    ("depopulate", "depop"),
    ("reroute", "rerout"),
    ("silkscreen", "silkscren"),
    ("component", "compnent"),
    ("replace", "replce"),
    ("remove", "rmv"),
    ("update", "updt"),
    ("trace", "trce"),
    ("legend", "lgnd"),
)

_QUADRANT_NAMES: dict[tuple[int, int], str] = {
    (0, 0): "top-left",
    (0, 1): "top-center",
    (0, 2): "top-right",
    (1, 0): "mid-left",
    (1, 1): "center",
    (1, 2): "mid-right",
    (2, 0): "bottom-left",
    (2, 1): "bottom-center",
    (2, 2): "bottom-right",
}


def _quadrant_for_point(cx: float, cy: float, width: int, height: int) -> str:
    col = 0 if cx < width / 3.0 else (1 if cx < 2.0 * width / 3.0 else 2)
    row = 0 if cy < height / 3.0 else (1 if cy < 2.0 * height / 3.0 else 2)
    return _QUADRANT_NAMES[(row, col)]


def _quadrant_bounds(name: str, width: int, height: int) -> tuple[int, int, int, int]:
    norm = name.lower().strip().replace(" ", "-")
    rev_map = {v: k for k, v in _QUADRANT_NAMES.items()}
    row, col = rev_map.get(norm, (1, 1))
    x0 = max(0, int(round(col * width / 3.0)) - 20)
    x1 = min(width - 1, int(round((col + 1) * width / 3.0)) + 20)
    y0 = max(0, int(round(row * height / 3.0)) - 20)
    y1 = min(height - 1, int(round((row + 1) * height / 3.0)) + 20)
    return (x0, y0, x1, y1)


def generate_free_text_eco_note(
    eco: ECONote | Mapping[str, Any],
    *,
    image_shape: tuple[int, int] = (480, 640),
    seed: int = 0,
    coord_jitter_px: int = 4,
    typo_prob: float = 0.45,
) -> str:
    """Render a realistic free-text technician note with paraphrases, abbreviations, and typos."""

    height, width = image_shape
    rng = np.random.default_rng(seed)
    entries = eco.entries if isinstance(eco, ECONote) else eco.get("entries", [])
    if not entries:
        return "ECO note: no board changes."

    clauses: list[str] = []
    for idx, raw in enumerate(entries):
        if isinstance(raw, ECOEntry):
            ctype: AuthorisedChangeType = raw.change_type
            desig = raw.designator
            bbox = raw.bbox
        else:
            ctype = raw["change_type"]
            desig = str(raw["designator"])
            bbox = (
                int(raw["bbox"][0]),
                int(raw["bbox"][1]),
                int(raw["bbox"][2]),
                int(raw["bbox"][3]),
            )
        templates = _PARAPHRASES[ctype]
        phrase = templates[int(rng.integers(0, len(templates)))].format(desig=desig)

        # Deterministically introduce realistic technician typos / abbreviations
        if float(rng.random()) < typo_prob:
            for src_w, dst_w in _TYPO_SWAPS:
                if src_w in phrase:
                    phrase = phrase.replace(src_w, dst_w, 1)
                    break

        x0, y0, x1, y1 = bbox
        j = lambda v, lim: max(0, min(lim, v + int(rng.integers(-coord_jitter_px, coord_jitter_px + 1))))  # noqa: E731
        jx0, jy0, jx1, jy1 = j(x0, width - 2), j(y0, height - 2), j(x1, width - 1), j(y1, height - 1)
        if jx1 <= jx0:
            jx1 = min(width - 1, jx0 + 12)
        if jy1 <= jy0:
            jy1 = min(height - 1, jy0 + 12)

        loc_style = int(rng.integers(0, 10))
        if loc_style < 4:
            loc_str = f"box ~[{jx0}, {jy0}, {jx1}, {jy1}]"
        elif loc_style < 7:
            loc_str = f"around x={jx0}..{jx1} y={jy0}..{jy1}"
        elif loc_style < 9:
            cx, cy = (jx0 + jx1) // 2, (jy0 + jy1) // 2
            bw, bh = max(10, jx1 - jx0), max(10, jy1 - jy0)
            loc_str = f"near ({cx}, {cy}) {bw}x{bh}"
        else:
            # 10% coarse quadrant hint only (hardest realistic case)
            quad = _quadrant_for_point((x0 + x1) / 2.0, (y0 + y1) / 2.0, width, height)
            loc_str = f"in {quad} quadrant"

        prefix = f"{idx + 1}) " if idx % 2 == 1 else ""
        clauses.append(f"{prefix}{phrase} {loc_str}")

    sep = "; " if len(clauses) > 1 and int(rng.integers(0, 2)) == 0 else " / "
    return f"Tech ECO ({len(clauses)} items): " + sep.join(clauses)


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 3
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


_TYPE_KEYWORDS: dict[AuthorisedChangeType, tuple[str, ...]] = {
    "component_added": ("populate", "populat", "mount", "add", "stuff", "install"),
    "component_removed": ("dnp", "depopulate", "depop", "remove", "rmv", "pull", "omit", "unpopulated"),
    "component_value_changed": ("swap", "swp", "replace", "replce", "pkg", "val", "value", "package", "sub"),
    "trace_reroute": ("reroute", "rerout", "re-route", "trace", "trce", "copper", "track", "net", "jumper", "channel"),
    "silkscreen_changed": ("silk", "silkscreen", "silkscren", "legend", "lgnd", "marking", "callout", "revise"),
}


def _classify_clause_change_type(clause: str) -> tuple[AuthorisedChangeType, float]:
    lowered = re.sub(r"\bdo\s+not\s+populat\w*\b", "dnp", clause.lower())
    tokens = re.findall(r"[a-z0-9-]+", lowered)
    scores: dict[AuthorisedChangeType, float] = {c: 0.0 for c in AUTHORISED_CHANGE_TYPES}
    for tok in tokens:
        if len(tok) < 2:
            continue
        for ctype, keywords in _TYPE_KEYWORDS.items():
            for kw in keywords:
                if tok == kw:
                    scores[ctype] += 2.2
                    break
                if len(tok) >= 4 and len(kw) >= 4 and _edit_distance(tok, kw) <= 1:
                    scores[ctype] += 1.4
                    break
    # Explicit prefix cues (NET- / SILK-)
    if "net-" in lowered:
        scores["trace_reroute"] += 2.5
    if "silk-" in lowered:
        scores["silkscreen_changed"] += 2.5
    if "dnp" in tokens or "depop" in tokens:
        scores["component_removed"] += 2.5
    if "swap" in tokens or "pkg/val" in lowered:
        scores["component_value_changed"] += 2.0

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_type, best_score = ranked[0]
    second_score = ranked[1][1]
    if best_score <= 0.0:
        return "component_value_changed", 0.35
    margin = best_score - second_score
    conf = float(np.clip(0.55 + 0.12 * margin, 0.45, 0.99))
    return best_type, round(conf, 4)


def _refine_quadrant_bbox(
    quad_box: tuple[int, int, int, int],
    rev_a: np.ndarray | None,
    rev_b: np.ndarray | None,
) -> tuple[tuple[int, int, int, int], float]:
    """Localise the strongest local change cluster inside a coarse quadrant hint."""

    qx0, qy0, qx1, qy1 = quad_box
    if rev_a is None or rev_b is None:
        cx, cy = (qx0 + qx1) // 2, (qy0 + qy1) // 2
        return (max(0, cx - 34), max(0, cy - 28), min(qx1, cx + 34), min(qy1, cy + 28)), 0.55

    ra = _as_rgb_float(rev_a)
    rb = photometric_normalise(_as_rgb_float(rev_b), ra)
    sa, sb = _box_blur(ra, radius=1), _box_blur(rb, radius=1)
    ncc_d = local_zncc_dissimilarity(sa, sb, radius=4, eps=0.012)
    sub = ncc_d[qy0 : qy1 + 1, qx0 : qx1 + 1]
    peak = float(np.max(sub)) if sub.size else 0.0
    if peak >= 0.14:
        ys, xs = np.where(sub >= max(0.12, peak * 0.42))
        if len(xs) >= 12:
            x0 = max(0, qx0 + int(np.min(xs)) - 4)
            y0 = max(0, qy0 + int(np.min(ys)) - 4)
            x1 = min(ra.shape[1] - 1, qx0 + int(np.max(xs)) + 4)
            y1 = min(ra.shape[0] - 1, qy0 + int(np.max(ys)) + 4)
            return (x0, y0, x1, y1), 0.78

    cx, cy = (qx0 + qx1) // 2, (qy0 + qy1) // 2
    return (max(0, cx - 34), max(0, cy - 28), min(ra.shape[1] - 1, cx + 34), min(ra.shape[0] - 1, cy + 28)), 0.52


def parse_free_text_eco(
    text: str,
    image_shape: tuple[int, int],
    *,
    rev_a: np.ndarray | None = None,
    rev_b: np.ndarray | None = None,
    eco_id: str = "PARSED-NL-ECO",
    board_id: str = "unknown",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Parse a free-text technician ECO note into structured ECO JSON + per-entry confidences."""

    height, width = image_shape
    cleaned = re.sub(r"^Tech ECO\s*\([^)]*\)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    if "no board changes" in cleaned.lower() or not cleaned:
        return (
            {
                "eco_id": eco_id,
                "board_id": board_id,
                "from_revision": "REV-A",
                "to_revision": "REV-B",
                "natural_language": text,
                "entries": [],
            },
            {},
        )

    raw_clauses = [c.strip() for c in re.split(r"\s*;\s*|\s+/\s+|\n+", cleaned) if c.strip()]
    entries: list[dict[str, Any]] = []
    parse_confs: dict[str, float] = {}

    for idx, clause in enumerate(raw_clauses, start=1):
        eid = f"ECO-{idx:02d}"
        ctype, type_conf = _classify_clause_change_type(clause)

        desig_match = re.search(r"\b((?:NET-|SILK-)?[URCQL]\d+)\b", clause, flags=re.IGNORECASE)
        desig = desig_match.group(1).upper() if desig_match else f"ITEM{idx}"

        bbox: tuple[int, int, int, int]
        loc_conf: float
        m_box = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", clause)
        m_rng = re.search(r"x\s*=\s*(\d+)\s*\.\.\s*(\d+)\s+y\s*=\s*(\d+)\s*\.\.\s*(\d+)", clause, flags=re.IGNORECASE)
        m_ctr = re.search(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(\d+)\s*x\s*(\d+)", clause, flags=re.IGNORECASE)
        m_quad = re.search(
            r"\b(top-left|top-center|top-right|mid-left|center|mid-right|bottom-left|bottom-center|bottom-right)\b",
            clause,
            flags=re.IGNORECASE,
        )

        if m_box:
            bbox = (
                int(m_box.group(1)),
                int(m_box.group(2)),
                int(m_box.group(3)),
                int(m_box.group(4)),
            )
            loc_conf = 0.94
        elif m_rng:
            bbox = (
                int(m_rng.group(1)),
                int(m_rng.group(3)),
                int(m_rng.group(2)),
                int(m_rng.group(4)),
            )
            loc_conf = 0.92
        elif m_ctr:
            cx, cy, bw, bh = int(m_ctr.group(1)), int(m_ctr.group(2)), int(m_ctr.group(3)), int(m_ctr.group(4))
            bbox = (
                max(0, cx - bw // 2),
                max(0, cy - bh // 2),
                min(width - 1, cx + bw // 2),
                min(height - 1, cy + bh // 2),
            )
            loc_conf = 0.88
        elif m_quad:
            qbox = _quadrant_bounds(m_quad.group(1), width, height)
            bbox, loc_conf = _refine_quadrant_bbox(qbox, rev_a, rev_b)
        else:
            bbox, loc_conf = _refine_quadrant_bbox((0, 0, width - 1, height - 1), rev_a, rev_b)
            loc_conf = min(loc_conf, 0.50)

        x0 = max(0, min(width - 2, bbox[0]))
        y0 = max(0, min(height - 2, bbox[1]))
        x1 = max(x0 + 1, min(width - 1, bbox[2]))
        y1 = max(y0 + 1, min(height - 1, bbox[3]))

        entries.append(
            {
                "entry_id": eid,
                "change_type": ctype,
                "designator": desig,
                "bbox": [x0, y0, x1, y1],
                "description": clause,
            }
        )
        parse_confs[eid] = round(float(type_conf * loc_conf), 4)

    return (
        {
            "eco_id": eco_id,
            "board_id": board_id,
            "from_revision": "REV-A",
            "to_revision": "REV-B",
            "natural_language": text,
            "entries": entries,
        },
        parse_confs,
    )


# ---------------------------------------------------------------------------
# 3. SiameseECOVerifierV3: Patch-NCC outside head + NL-ECO + uncertainty band
# ---------------------------------------------------------------------------


class SiameseECOVerifierV3(SiameseECOVerifier):
    """Phase E verifier: Siamese ECO CNN + Patch-NCC outside head + uncertainty abstention."""

    name = "siamese_eco_ncc_v3"

    def __init__(
        self,
        *,
        crop_size: int = 48,
        epochs: int = 18,
        batch_size: int = 64,
        lr: float = 2e-3,
        augment_copies: int = 2,
        outside_threshold: float = 0.16,
        applied_prob_threshold: float = 0.50,
        inside_defect_prob_threshold: float = 0.35,
        abstain_threshold: float = 0.72,
        seed: int = 42,
    ) -> None:
        super().__init__(
            crop_size=crop_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            augment_copies=augment_copies,
            outside_threshold=outside_threshold,
            applied_prob_threshold=applied_prob_threshold,
            inside_defect_prob_threshold=inside_defect_prob_threshold,
            seed=seed,
        )
        self.abstain_threshold = float(abstain_threshold)

    def fit(self, train_samples: Sequence[RevisionSample]) -> SiameseECOVerifierV3:
        super().fit(train_samples)
        return self

    def predict_with_uncertainty(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any] | None = None,
        *,
        free_text_note: str | None = None,
    ) -> RevisionUncertaintyPrediction:
        """Predict board verdict, per-entry confidence, and 3-way ``needs_human_review`` band."""

        import torch

        if self.net_ is None:
            raise RuntimeError("SiameseECOVerifierV3 must be fitted before predict()")

        rgb_a = _as_rgb_float(rev_a_image)
        rgb_b = _as_rgb_float(rev_b_image)
        h, w = rgb_a.shape[:2]

        eco_used: Mapping[str, Any]
        if free_text_note is not None:
            eco_used, parse_confs = parse_free_text_eco(
                free_text_note, (h, w), rev_a=rev_a_image, rev_b=rev_b_image
            )
            pad_out = 7  # slightly wider pad absorbs ±4 px technician bbox rounding
        else:
            if eco is None:
                raise ValueError("Provide either eco dict or free_text_note")
            eco_used = eco
            parse_confs = {str(e["entry_id"]): 1.0 for e in eco.get("entries", [])}
            pad_out = 5

        entries = list(eco_used.get("entries", []))
        valid = _valid_fov_mask(rgb_b, border=10)
        eco_mask = _eco_union_mask((h, w), entries, pad=pad_out)
        rgb_b_norm = photometric_normalise(rgb_b, rgb_a, mask=valid & (~eco_mask))

        out_flagged, out_score, heat_out, pred_mask = outside_eco_patch_ncc_check(
            rgb_a,
            rgb_b_norm,
            entries,
            threshold=self.outside_threshold,
            pad=pad_out,
            min_area=36,
            border=10,
        )
        # Smooth margin-based confidence around outside_threshold
        margin = abs(out_score - self.outside_threshold) / max(self.outside_threshold, 0.05)
        outside_conf = float(np.clip(0.50 + 0.50 * (1.0 - math.exp(-2.2 * margin)), 0.50, 0.995))

        reasons: list[str] = []
        if out_flagged:
            reasons.append("outside_unauthorised_change_or_defect")
        anomaly_map = heat_out.copy()

        entry_predictions: dict[str, str] = {}
        entry_confidences: dict[str, float] = {}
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
                p_conf = parse_confs.get(eid, 1.0)

                if prob_inside_def >= self.inside_defect_prob_threshold:
                    entry_predictions[eid] = "applied_with_inside_defect"
                    entry_confidences[eid] = round(float(prob_inside_def * p_conf), 4)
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
                    entry_confidences[eid] = round(float(prob_applied * p_conf), 4)
                else:
                    non_comp_idx = int(np.argmax(probs[1:4])) + 1
                    pred_cls = PHASE_C_ENTRY_CLASSES[non_comp_idx]
                    entry_predictions[eid] = pred_cls
                    entry_confidences[eid] = round(float(probs[non_comp_idx] * p_conf), 4)
                    reasons.append(f"entry_{pred_cls}:{eid}")

        verdict: VerdictType = "reject" if reasons else "accept"
        score = max(out_score if out_flagged else 0.0, max_risk)
        min_entry_conf = min(entry_confidences.values()) if entry_confidences else 1.0
        board_conf = round(float(min(min_entry_conf, outside_conf)), 4)
        tri_verdict: TriVerdictType = (
            "needs_human_review" if board_conf < self.abstain_threshold else verdict
        )

        base = RevisionPrediction(
            verdict=verdict,
            score=round(float(score), 6),
            anomaly_map=anomaly_map,
            predicted_defect_mask=pred_mask,
            reasons=tuple(reasons),
            entry_predictions=entry_predictions,
        )
        return RevisionUncertaintyPrediction(
            base=base,
            tri_verdict=tri_verdict,
            board_confidence=board_conf,
            outside_confidence=round(outside_conf, 4),
            entry_confidences=entry_confidences,
            parse_confidences=parse_confs,
        )

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        return self.predict_with_uncertainty(rev_a_image, rev_b_image, eco).base


class _FreeTextECOAdapter:
    """Adapter presenting free-text technician notes to ``SiameseECOVerifierV3``."""

    name = "siamese_eco_ncc_v3_nl_eco"

    def __init__(self, verifier: SiameseECOVerifierV3, *, seed_offset: int = 9000) -> None:
        self.verifier = verifier
        self.seed_offset = int(seed_offset)

    def predict(
        self,
        rev_a_image: np.ndarray,
        rev_b_image: np.ndarray,
        eco: Mapping[str, Any],
    ) -> RevisionPrediction:
        note_seed = self.seed_offset + abs(hash(str(eco.get("eco_id", "")))) % 100_000
        note = generate_free_text_eco_note(eco, image_shape=rev_a_image.shape[:2], seed=note_seed)
        return self.verifier.predict_with_uncertainty(
            rev_a_image, rev_b_image, free_text_note=note
        ).base


# ---------------------------------------------------------------------------
# 4. Parser accuracy & abstention risk-coverage evaluation
# ---------------------------------------------------------------------------


def evaluate_nl_eco_parser(
    samples: Sequence[RevisionSample], *, seed_offset: int = 9000
) -> dict[str, Any]:
    """Measure change-type accuracy and bounding-box IoU of ``parse_free_text_eco``."""

    total_entries = 0
    matched_types = 0
    ious: list[float] = []
    confs: list[float] = []
    for sample in samples:
        eco_dict = sample.eco.to_dict()
        note_seed = seed_offset + abs(hash(str(eco_dict.get("eco_id", "")))) % 100_000
        note = generate_free_text_eco_note(
            eco_dict, image_shape=sample.rev_a_image.shape[:2], seed=note_seed
        )
        parsed, pconfs = parse_free_text_eco(
            note,
            sample.rev_a_image.shape[:2],
            rev_a=sample.rev_a_image,
            rev_b=sample.rev_b_image,
        )
        for gt_e, pr_e in zip(sample.eco.entries, parsed["entries"], strict=False):
            total_entries += 1
            if pr_e["change_type"] == gt_e.change_type:
                matched_types += 1
            gt_b = {"x_min": gt_e.bbox[0], "y_min": gt_e.bbox[1], "x_max": gt_e.bbox[2], "y_max": gt_e.bbox[3]}
            pb = pr_e["bbox"]
            pr_b = {"x_min": pb[0], "y_min": pb[1], "x_max": pb[2], "y_max": pb[3]}
            ious.append(box_iou(pr_b, gt_b))
            confs.append(pconfs.get(str(pr_e["entry_id"]), 0.0))

    return {
        "entries_evaluated": total_entries,
        "change_type_accuracy": round(matched_types / max(1, total_entries), 6),
        "mean_bbox_iou": round(float(np.mean(ious)), 6) if ious else 0.0,
        "p10_bbox_iou": round(float(np.percentile(ious, 10)), 6) if ious else 0.0,
        "mean_parse_confidence": round(float(np.mean(confs)), 6) if confs else 0.0,
    }


def evaluate_abstention_tradeoff(
    samples: Sequence[RevisionSample],
    verifier: SiameseECOVerifierV3,
    *,
    use_free_text: bool = False,
    seed_offset: int = 9000,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute coverage vs. accuracy tradeoff, AURC, and fixed-threshold abstention metrics."""

    rows: list[dict[str, Any]] = []
    for sample in samples:
        eco_dict = sample.eco.to_dict()
        if use_free_text:
            note_seed = seed_offset + abs(hash(str(eco_dict.get("eco_id", "")))) % 100_000
            note = generate_free_text_eco_note(
                eco_dict, image_shape=sample.rev_a_image.shape[:2], seed=note_seed
            )
            pred = verifier.predict_with_uncertainty(
                sample.rev_a_image, sample.rev_b_image, free_text_note=note
            )
        else:
            pred = verifier.predict_with_uncertainty(
                sample.rev_a_image, sample.rev_b_image, eco_dict
            )
        gt_reject = sample.labels["verdict"] == "reject"
        pr_reject = pred.base.verdict == "reject"
        rows.append(
            {
                "sample_id": sample.sample_id,
                "hard_case": sample.hard_case,
                "gt_reject": gt_reject,
                "pred_reject": pr_reject,
                "correct": gt_reject == pr_reject,
                "confidence": pred.board_confidence,
                "abstained": pred.tri_verdict == "needs_human_review",
            }
        )

    ordered = sorted(rows, key=lambda r: r["confidence"], reverse=True)
    n = len(ordered)

    def _subset_metrics(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"count": 0, "raw_accuracy": 0.0, "balanced_accuracy": 0.0, "correct_change_far": 0.0}
        raw_acc = sum(1 for r in sub if r["correct"]) / len(sub)
        acc_rows = [r for r in sub if not r["gt_reject"]]
        rej_rows = [r for r in sub if r["gt_reject"]]
        spec = sum(1 for r in acc_rows if not r["pred_reject"]) / len(acc_rows) if acc_rows else 1.0
        sens = sum(1 for r in rej_rows if r["pred_reject"]) / len(rej_rows) if rej_rows else 1.0
        far = sum(1 for r in acc_rows if r["pred_reject"]) / len(acc_rows) if acc_rows else 0.0
        tp = sum(1 for r in sub if r["gt_reject"] and r["pred_reject"])
        fp = sum(1 for r in sub if (not r["gt_reject"]) and r["pred_reject"])
        fn = sum(1 for r in sub if r["gt_reject"] and (not r["pred_reject"]))
        return {
            "count": len(sub),
            "raw_accuracy": round(raw_acc, 6),
            "balanced_accuracy": round(0.5 * (spec + sens), 6),
            "reject_f1": precision_recall_f1(tp, fp, fn)["f1"],
            "correct_change_far": round(far, 6),
            "min_confidence": round(float(min(r["confidence"] for r in sub)), 4),
        }

    coverage_curve: dict[str, Any] = {}
    for target_cov in (1.0, 0.90, 0.80, 0.70):
        k = max(1, int(round(target_cov * n)))
        sub = ordered[:k]
        m = _subset_metrics(sub)
        m["actual_coverage"] = round(k / n, 4)
        coverage_curve[f"cov_{int(round(target_cov * 100))}"] = m

    # AURC (Area Under Risk-Coverage curve, lower is better)
    risks = [
        1.0 - (sum(1 for r in ordered[:k] if r["correct"]) / k)
        for k in range(1, n + 1)
    ]
    aurc = float(np.mean(risks))

    # Fixed validation-calibrated abstain_threshold operating point
    retained = [r for r in rows if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]
    ret_metrics = _subset_metrics(retained)
    ret_acc_ci = (
        bootstrap_ci(
            retained,
            lambda s: sum(1 for r in s if r["correct"]) / len(s),
            n_resamples=n_bootstrap,
            seed=seed,
        )
        if retained
        else None
    )

    return {
        "mode": "free_text_nl_eco" if use_free_text else "structured_eco",
        "abstain_threshold": verifier.abstain_threshold,
        "total_samples": n,
        "aurc": round(aurc, 6),
        "coverage_curve": coverage_curve,
        "operating_point": {
            "coverage": round(len(retained) / max(1, n), 6),
            "abstained_count": len(abstained),
            "retained_metrics": ret_metrics,
            "retained_raw_accuracy_ci": ret_acc_ci,
            "abstained_error_rate": round(
                sum(1 for r in abstained if not r["correct"]) / len(abstained), 6
            )
            if abstained
            else 0.0,
            "retained_error_rate": round(
                sum(1 for r in retained if not r["correct"]) / len(retained), 6
            )
            if retained
            else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# 5. Full Frozen Phase E Benchmark (+ optional 1,000-sample scale-up)
# ---------------------------------------------------------------------------


def _precompute_val_cache(
    samples: Sequence[RevisionSample],
    v2: SiameseECOVerifier,
    v2_t_outs: Sequence[float],
    v3_t_outs: Sequence[float],
) -> list[dict[str, Any]]:
    """Run one forward pass per validation sample to cache exact threshold-independent scores."""

    import torch

    if v2.net_ is None:
        raise RuntimeError("SiameseECOVerifier must be fitted before calibration")

    cache: list[dict[str, Any]] = []
    for sample in samples:
        rgb_a = _as_rgb_float(sample.rev_a_image)
        rgb_b = _as_rgb_float(sample.rev_b_image)
        h, w = rgb_a.shape[:2]
        entries: list[dict[str, Any]] = [e.to_dict() for e in sample.eco.entries]
        valid = _valid_fov_mask(rgb_b, border=10)
        eco_mask = _eco_union_mask((h, w), entries, pad=5)
        rgb_b_norm = photometric_normalise(rgb_b, rgb_a, mask=valid & (~eco_mask))

        _, score2, heat2, _ = _outside_eco_shift_tolerant_check(
            rgb_a, rgb_b_norm, entries, threshold=float(v2_t_outs[0]), pad=5, min_area=36
        )
        v2_flags = {
            float(t): bool(score2 >= t and connected_boxes(heat2 >= t, heat2, min_area=36))
            for t in v2_t_outs
        }

        _, score3, heat3, _ = outside_eco_patch_ncc_check(
            rgb_a, rgb_b_norm, entries, threshold=float(v3_t_outs[0]), pad=5, min_area=36, border=10
        )
        v3_flags = {
            float(t): bool(score3 >= t and connected_boxes(heat3 >= t, heat3, min_area=36))
            for t in v3_t_outs
        }

        entry_probs: list[tuple[float, float]] = []
        entry_loc_hits: list[bool] = []
        is_inside_case = sample.hard_case == "defect_inside_authorised"
        gt_def = sample.defect_mask > 0 if is_inside_case else None
        gt_px = int(np.count_nonzero(gt_def)) if gt_def is not None else 0

        if entries:
            tensors = [
                _crop_cnn_tensor(rgb_a, rgb_b_norm, entry["bbox"], size=v2.crop_size)
                for entry in entries
            ]
            type_ids = [
                AUTHORISED_CHANGE_TYPES.index(entry["change_type"])
                if entry["change_type"] in AUTHORISED_CHANGE_TYPES
                else 0
                for entry in entries
            ]
            with torch.no_grad():
                logits = v2.net_(
                    torch.from_numpy(np.stack(tensors, axis=0)),
                    torch.tensor(type_ids, dtype=torch.long),
                )
                probs_all = torch.softmax(logits, dim=1).cpu().numpy()

            for entry, probs in zip(entries, probs_all, strict=True):
                entry_probs.append((float(probs[0]), float(probs[4])))
                if is_inside_case and gt_def is not None and gt_px > 0:
                    bbox = entry["bbox"]
                    ctype = str(entry["change_type"])
                    x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
                    x1, y1 = min(w - 1, int(bbox[2])), min(h - 1, int(bbox[3]))
                    _, loc_mask = _localise_inside_defect_mask(
                        rgb_a,
                        rgb_b_norm,
                        bbox,
                        pixel_protos=v2.pix_protos_.get(ctype),
                        pixel_mean=v2.pix_mean_,
                        pixel_std=v2.pix_std_,
                        pixel_scale=v2.pix_scale_.get(ctype, 1.0),
                    )
                    ov = int(np.count_nonzero(gt_def[y0 : y1 + 1, x0 : x1 + 1] & (loc_mask > 0)))
                    entry_loc_hits.append(ov >= max(8, int(0.08 * gt_px)))
                else:
                    entry_loc_hits.append(False)

        cache.append(
            {
                "gt_rej": sample.labels["verdict"] == "reject",
                "is_inside_case": is_inside_case,
                "v2_flags": v2_flags,
                "v3_flags": v3_flags,
                "entry_probs": entry_probs,
                "entry_loc_hits": entry_loc_hits,
            }
        )
    return cache


def _cached_val_objective(
    cache: Sequence[Mapping[str, Any]],
    *,
    head: Literal["v2", "v3"],
    t_out: float,
    t_app: float,
    t_in: float,
) -> tuple[float, float, float]:
    """Evaluate exact ``(balanced_accuracy, inside_loc_recall, reject_f1)`` from cached scores."""

    acc_ok = acc_tot = rej_ok = rej_tot = in_loc = in_tot = 0
    tp = fp = fn = 0
    flag_key = "v2_flags" if head == "v2" else "v3_flags"

    for row in cache:
        pr_rej = bool(row[flag_key][float(t_out)])
        loc_hit = False
        for (p_app, p_in), e_loc in zip(row["entry_probs"], row["entry_loc_hits"], strict=True):
            if p_in >= t_in:
                pr_rej = True
                if e_loc:
                    loc_hit = True
            elif p_app < t_app:
                pr_rej = True

        if row["gt_rej"]:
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
        if row["is_inside_case"]:
            in_tot += 1
            if pr_rej and loc_hit:
                in_loc += 1

    spec = acc_ok / max(1, acc_tot)
    sens = rej_ok / max(1, rej_tot)
    bal = 0.5 * (spec + sens)
    f1 = precision_recall_f1(tp, fp, fn)["f1"]
    in_rec = in_loc / max(1, in_tot)
    return (round(bal, 6), round(in_rec, 6), round(f1, 6))


def benchmark_revision_phase_e(
    *,
    train_samples: Sequence[RevisionSample],
    validation_samples: Sequence[RevisionSample],
    test_samples: Sequence[RevisionSample],
    dataset_label: str = "revision-eco-pilot-v1 (200 samples)",
    dataset_root: Path | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    epochs: int = 18,
    augment_copies: int = 2,
    eval_severities: Sequence[str] = ("aligned", "mild", "medium", "hard"),
) -> dict[str, Any]:
    """Train Phase C v2 and Phase E v3 on ``train``, tune on ``validation``, evaluate once on ``test``."""

    train_boards = {s.board_id for s in train_samples}
    val_boards = {s.board_id for s in validation_samples}
    test_boards = {s.board_id for s in test_samples}
    if (train_boards & val_boards) or (train_boards & test_boards) or (val_boards & test_boards):
        raise ValueError("Board leakage detected across train/validation/test splits!")

    val_med, val_reg_stats = perturb_and_register_samples(
        validation_samples, PERTURBATION_LEVELS["medium"], registration="fiducial_homography"
    )
    val_combined = list(validation_samples) + val_med

    # --- Phase C baseline: SiameseECOVerifier (old RGB outside head) ---
    sys.stderr.write(f"[phase-e:{dataset_label}] fitting Phase C siamese_eco_cnn_v2...\n")
    sys.stderr.flush()
    t0 = time.perf_counter()
    v2 = SiameseECOVerifier(
        epochs=epochs, batch_size=64, augment_copies=augment_copies, seed=seed
    ).fit(train_samples)
    v2_fit_ms = (time.perf_counter() - t0) * 1000.0

    v2_t_outs = (0.14, 0.20, 0.26)
    v3_t_outs = (0.13, 0.15, 0.17, 0.19, 0.22)
    sys.stderr.write(f"[phase-e:{dataset_label}] caching validation scores ({len(val_combined)} boards)...\n")
    sys.stderr.flush()
    val_cache = _precompute_val_cache(val_combined, v2, v2_t_outs, v3_t_outs)

    best_v2_out, best_v2_obj = 0.20, (-1.0, -1.0, -1.0)
    for t_out in v2_t_outs:
        obj = _cached_val_objective(val_cache, head="v2", t_out=t_out, t_app=0.55, t_in=0.40)
        if obj > best_v2_obj:
            best_v2_out, best_v2_obj = t_out, obj
    best_v2_p = (best_v2_out, 0.55, 0.40)
    for t_app in (0.45, 0.55, 0.65):
        for t_in in (0.35, 0.50):
            obj = _cached_val_objective(val_cache, head="v2", t_out=best_v2_out, t_app=t_app, t_in=t_in)
            if obj > best_v2_obj:
                best_v2_p, best_v2_obj = (best_v2_out, t_app, t_in), obj
    v2.outside_threshold, v2.applied_prob_threshold, v2.inside_defect_prob_threshold = best_v2_p

    # --- Phase E Method v3: SiameseECOVerifierV3 (Patch-NCC outside head + uncertainty) ---
    # Shares the exact same trained Siamese CNN backbone as v2 so the v2 -> v3 comparison
    # cleanly isolates the Patch-NCC outside-ECO anomaly head upgrade.
    sys.stderr.write(f"[phase-e:{dataset_label}] calibrating Phase E siamese_eco_ncc_v3...\n")
    sys.stderr.flush()
    v3 = SiameseECOVerifierV3(epochs=epochs, batch_size=64, augment_copies=augment_copies, seed=seed)
    v3.net_ = v2.net_
    v3.pix_mean_ = v2.pix_mean_
    v3.pix_std_ = v2.pix_std_
    v3.pix_protos_ = dict(v2.pix_protos_)
    v3.pix_scale_ = dict(v2.pix_scale_)
    v3.parameter_count_ = v2.parameter_count_
    v3_fit_ms = v2_fit_ms

    best_v3_out, best_v3_obj = 0.16, (-1.0, -1.0, -1.0)
    for t_out in v3_t_outs:
        obj = _cached_val_objective(val_cache, head="v3", t_out=t_out, t_app=0.55, t_in=0.40)
        if obj > best_v3_obj:
            best_v3_out, best_v3_obj = t_out, obj
    best_v3_p = (best_v3_out, 0.50, 0.35)
    for t_app in (0.45, 0.55, 0.65):
        for t_in in (0.35, 0.50):
            obj = _cached_val_objective(val_cache, head="v3", t_out=best_v3_out, t_app=t_app, t_in=t_in)
            if obj > best_v3_obj:
                best_v3_p, best_v3_obj = (best_v3_out, t_app, t_in), obj
    v3.outside_threshold, v3.applied_prob_threshold, v3.inside_defect_prob_threshold = best_v3_p

    # Calibrate abstain_threshold on val_med to target ~85% coverage (15th percentile of confidence)
    val_confs = [
        v3.predict_with_uncertainty(s.rev_a_image, s.rev_b_image, s.eco.to_dict()).board_confidence
        for s in val_med
    ]
    v3.abstain_threshold = round(float(np.percentile(val_confs, 15.0)), 4)

    v3_nl = _FreeTextECOAdapter(v3, seed_offset=9000)

    # --- Single frozen evaluation pass on test across requested severities ---
    sys.stderr.write(f"[phase-e:{dataset_label}] evaluating frozen test split...\n")
    sys.stderr.flush()

    severities: dict[str, tuple[list[RevisionSample], dict[str, Any] | None]] = {}
    for sev_name in eval_severities:
        if sev_name == "aligned":
            severities["aligned"] = (list(test_samples), None)
        else:
            reg_s, reg_stats = perturb_and_register_samples(
                test_samples, PERTURBATION_LEVELS[sev_name], registration="fiducial_homography"
            )
            severities[sev_name] = (reg_s, reg_stats)

    results_by_severity: dict[str, Any] = {}
    for sev_idx, (sev_name, (eval_samples, sev_reg_stats)) in enumerate(severities.items()):
        s_seed = seed + 100 * sev_idx
        results_by_severity[sev_name] = {
            "registration_stats": sev_reg_stats,
            "methods": {
                v2.name: evaluate_revision_predictions(
                    eval_samples, v2, n_bootstrap=n_bootstrap, seed=s_seed
                ),
                v3.name: evaluate_revision_predictions(
                    eval_samples, v3, n_bootstrap=n_bootstrap, seed=s_seed
                ),
                v3_nl.name: evaluate_revision_predictions(
                    eval_samples, v3_nl, n_bootstrap=n_bootstrap, seed=s_seed
                ),
            },
        }

    nl_parser_stats = evaluate_nl_eco_parser(severities["medium"][0], seed_offset=9000)
    abstention_structured = evaluate_abstention_tradeoff(
        severities["medium"][0], v3, use_free_text=False, n_bootstrap=n_bootstrap, seed=seed + 50
    )
    abstention_nl = evaluate_abstention_tradeoff(
        severities["medium"][0], v3, use_free_text=True, n_bootstrap=n_bootstrap, seed=seed + 60
    )

    # Check Phase E success bar on medium perturbation
    al_bal = results_by_severity["aligned"]["methods"][v3.name]["overall"]["balanced_accuracy"]
    med_bal = results_by_severity["medium"]["methods"][v3.name]["overall"]["balanced_accuracy"]
    med_far = results_by_severity["medium"]["methods"][v3.name]["headline_metrics"][
        "correct_change_false_alarm_rate"
    ]
    success_bar = {
        "aligned_balanced_accuracy": al_bal,
        "medium_perturbed_balanced_accuracy": med_bal,
        "medium_perturbed_correct_change_far": med_far,
        "meets_aligned_ge_0.95": al_bal >= 0.95,
        "meets_medium_bal_acc_ge_0.85": med_bal >= 0.85,
        "meets_medium_far_lt_0.10": med_far < 0.10,
        "passes_all_phase_e_bars": bool(al_bal >= 0.95 and med_bal >= 0.85 and med_far < 0.10),
    }

    manifest_path = Path(dataset_root) / "manifest.csv" if dataset_root else None
    dataset_meta = (
        {"version": dataset_label, "manifest_sha256": file_sha256(manifest_path)}
        if (manifest_path and manifest_path.is_file())
        else {"version": dataset_label}
    )
    return {
        "benchmark": "ECO-Conditioned Bidirectional PCB Revision Verification — Phase E",
        "dataset": dataset_label,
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
        "validation_tuning": {
            v2.name: {
                "fit_time_ms": round(v2_fit_ms, 2),
                "selected_outside_threshold": best_v2_p[0],
                "selected_applied_prob_threshold": best_v2_p[1],
                "selected_inside_defect_prob_threshold": best_v2_p[2],
                "val_clean_plus_med_bal_acc": best_v2_obj[0],
            },
            v3.name: {
                "fit_time_ms": round(v3_fit_ms, 2),
                "parameters": v3.parameter_count_,
                "selected_outside_threshold": best_v3_p[0],
                "selected_applied_prob_threshold": best_v3_p[1],
                "selected_inside_defect_prob_threshold": best_v3_p[2],
                "selected_abstain_threshold": v3.abstain_threshold,
                "val_clean_plus_med_bal_acc": best_v3_obj[0],
            },
        },
        "results_by_severity": results_by_severity,
        "nl_eco_parser_metrics_on_medium": nl_parser_stats,
        "abstention_tradeoff_on_medium": {
            "structured_eco": abstention_structured,
            "free_text_nl_eco": abstention_nl,
        },
        "success_bar_evaluation": success_bar,
        "provenance": provenance(
            arguments={
                "dataset_label": dataset_label,
                "train_samples": len(train_samples),
                "validation_samples": len(validation_samples),
                "test_samples": len(test_samples),
                "n_bootstrap": n_bootstrap,
            },
            dataset=dataset_meta,
            seed=seed,
        ),
    }


def run_revision_phase_e_from_dir(
    root: Path,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase E frozen benchmark on an exported Phase A dataset directory."""

    root = Path(root)
    return benchmark_revision_phase_e(
        train_samples=load_revision_split(root, "train"),
        validation_samples=load_revision_split(root, "validation"),
        test_samples=load_revision_split(root, "test"),
        dataset_label="revision-eco-pilot-v1 (200 samples)",
        dataset_root=root,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def run_revision_phase_e_scale_1k(
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Generate a board-disjoint 1,000-sample pilot (600/200/200, 120/40/40 boards) and run Phase E."""

    sys.stderr.write("[phase-e:1k] generating 1,000 board-disjoint synthetic samples (600/200/200)...\n")
    sys.stderr.flush()
    all_samples = plan_revision_dataset_samples(
        split_counts={"train": 600, "validation": 200, "test": 200},
        boards_per_split={"train": 120, "validation": 40, "test": 40},
        seed_start=800_000,
        width=width,
        height=height,
    )
    train_s = [s for s in all_samples if s.split == "train"]
    val_s = [s for s in all_samples if s.split == "validation"]
    test_s = [s for s in all_samples if s.split == "test"]
    return benchmark_revision_phase_e(
        train_samples=train_s,
        validation_samples=val_s,
        test_samples=test_s,
        dataset_label="revision-eco-pilot-1k (1000 samples, 200 disjoint boards)",
        dataset_root=None,
        n_bootstrap=n_bootstrap,
        seed=seed,
        epochs=12,
        augment_copies=1,
        eval_severities=("aligned", "medium"),
    )
