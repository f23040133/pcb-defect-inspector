"""ECO-conditioned bidirectional PCB revision verification dataset generator.

Phase A research pilot generator producing paired ``Rev-A`` and ``Rev-B``
synthetic PCB images, structured + natural-language Engineering Change Order
(ECO) notes, pixel-accurate ``authorised_mask`` and ``defect_mask`` targets,
and fine-grained audit labels across seven hard-case categories.

Existing ``synthetic.py`` APIs and RNG sequences remain untouched.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from .provenance import provenance
from .synthetic import DEFECT_TYPES, DefectType

REVISION_DATASET_VERSION = "revision-eco-pilot-v1"

AuthorisedChangeType = Literal[
    "component_added",
    "component_removed",
    "component_value_changed",
    "trace_reroute",
    "silkscreen_changed",
]

AUTHORISED_CHANGE_TYPES: tuple[AuthorisedChangeType, ...] = (
    "component_added",
    "component_removed",
    "component_value_changed",
    "trace_reroute",
    "silkscreen_changed",
)

HardCaseType = Literal[
    "correct_change",
    "missing_authorised_change",
    "partial_change",
    "defect_inside_authorised",
    "defect_outside_authorised",
    "incomplete_note",
    "wrong_note",
]

HARD_CASE_TYPES: tuple[HardCaseType, ...] = (
    "correct_change",
    "missing_authorised_change",
    "partial_change",
    "defect_inside_authorised",
    "defect_outside_authorised",
    "incomplete_note",
    "wrong_note",
)

SplitName = Literal["train", "validation", "test"]
WrongNoteSubtype = Literal["not_present", "wrong_location"]


@dataclass(frozen=True)
class ECOEntry:
    """One itemised change instruction inside an ECO packet (input-only)."""

    entry_id: str
    change_type: AuthorisedChangeType
    designator: str
    bbox: tuple[int, int, int, int]
    description: str

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "change_type": self.change_type,
            "designator": self.designator,
            "bbox": list(self.bbox),
            "description": self.description,
        }


@dataclass(frozen=True)
class ECONote:
    """Structured ECO document paired with a natural-language summary sentence."""

    eco_id: str
    board_id: str
    from_revision: str
    to_revision: str
    entries: tuple[ECOEntry, ...]
    natural_language: str

    def to_dict(self) -> dict[str, object]:
        return {
            "eco_id": self.eco_id,
            "board_id": self.board_id,
            "from_revision": self.from_revision,
            "to_revision": self.to_revision,
            "natural_language": self.natural_language,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class RevisionSample:
    """One paired Rev-A / Rev-B board sample with ECO note, masks, and audit labels."""

    sample_id: str
    board_id: str
    board_seed: int
    sample_seed: int
    split: SplitName
    hard_case: HardCaseType
    rev_a_image: np.ndarray
    rev_b_image: np.ndarray
    authorised_mask: np.ndarray
    defect_mask: np.ndarray
    eco: ECONote
    labels: dict[str, object]


@dataclass(frozen=True)
class _CellPlan:
    index: int
    row: int
    col: int
    bounds: tuple[int, int, int, int]  # (x0, y0, x1, y1) strict cell interior
    role: Literal["populated", "empty_pads", "bare"]
    designator: str
    comp_box: tuple[int, int, int, int]
    color_a: tuple[int, int, int]
    color_b: tuple[int, int, int]
    value_a: str
    value_b: str
    silk_a: str
    silk_b: str


@dataclass(frozen=True)
class _BoardPlan:
    board_id: str
    board_seed: int
    width: int
    height: int
    background: np.ndarray
    cells: tuple[_CellPlan, ...]


@dataclass(frozen=True)
class _CellMod:
    change_type: AuthorisedChangeType | None = None
    completeness: Literal["full", "partial"] = "full"
    missing_component_defect: bool = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    if not np.any(mask):
        return None
    ys, xs = np.where(mask > 0)
    return (int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys)))


def _clamp_box(
    box: tuple[int, int, int, int], bounds: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    bx0, by0, bx1, by1 = bounds
    x0 = max(bx0, min(bx1 - 2, box[0]))
    y0 = max(by0, min(by1 - 2, box[1]))
    x1 = max(x0 + 1, min(bx1, box[2]))
    y1 = max(y0 + 1, min(by1, box[3]))
    return (x0, y0, x1, y1)


def _plan_board(board_id: str, board_seed: int, width: int, height: int) -> _BoardPlan:
    if width < 320 or height < 240:
        raise ValueError("Revision boards must be at least 320x240 pixels")

    rng = np.random.default_rng(board_seed)

    # Deterministic solder-mask background with board border, mounting holes, and
    # inter-cell bus traces that never enter cell interiors.
    base = np.zeros((height, width, 3), dtype=np.float32)
    vertical = np.linspace(0, 14, height, dtype=np.float32)[:, None]
    horizontal = np.linspace(-5, 7, width, dtype=np.float32)[None, :]
    lighting = vertical + horizontal
    base[..., 0] = 18 + lighting * 0.25
    base[..., 1] = 90 + lighting
    base[..., 2] = 56 + lighting * 0.45
    noise = rng.normal(0, 2.0, size=(height, width, 1))
    bg_img = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8), mode="RGB")
    bg_draw = ImageDraw.Draw(bg_img)

    bg_draw.rounded_rectangle(
        [6, 6, width - 7, height - 7], radius=10, outline=(13, 68, 42), width=3
    )
    for hx, hy in [(18, 18), (width - 19, 18), (18, height - 19), (width - 19, height - 19)]:
        bg_draw.ellipse(
            [hx - 7, hy - 7, hx + 7, hy + 7],
            fill=(224, 224, 224),
            outline=(88, 88, 88),
            width=2,
        )
    silk = (230, 236, 224)
    bg_draw.text((32, 10), f"PCB-ECO  {board_id.upper()}", fill=silk)
    bg_draw.text((width - 126, height - 20), "J1  VCC  GND", fill=silk)

    margin_x, margin_y = 24, 26
    cols = 4 if width >= 520 else 3
    rows = 3 if height >= 360 else 2
    cell_w = (width - 2 * margin_x) // cols
    cell_h = (height - 2 * margin_y) // rows

    # Draw static bus lines along cell borders so cells stay strictly isolated.
    bus_color = (32, 126, 78)
    via_outer = (182, 152, 80)
    via_inner = (24, 72, 48)
    for r in range(1, rows):
        by = margin_y + r * cell_h
        bg_draw.line([(margin_x, by), (width - margin_x, by)], fill=bus_color, width=2)
        for c in range(cols):
            vx = margin_x + c * cell_w + cell_w // 2
            bg_draw.ellipse([vx - 4, by - 4, vx + 4, by + 4], fill=via_outer)
            bg_draw.ellipse([vx - 1, by - 1, vx + 1, by + 1], fill=via_inner)
    for c in range(1, cols):
        bx = margin_x + c * cell_w
        bg_draw.line([(bx, margin_y), (bx, height - margin_y)], fill=bus_color, width=2)

    total_cells = rows * cols
    perm = list(map(int, rng.permutation(total_cells)))
    bare_cell = perm[0]
    empty_pad_cells = set(perm[1:3])

    palettes_a = [
        (30, 32, 38),
        (94, 58, 34),
        (46, 48, 56),
        (82, 74, 42),
    ]
    palettes_b = [
        (32, 78, 146),
        (142, 54, 48),
        (124, 118, 44),
        (48, 118, 128),
    ]
    prefixes = ["U", "R", "C", "Q", "L"]
    val_pairs = [("10K", "4K7"), ("100N", "4U7"), ("3V3", "1V8"), ("22R", "100R")]
    silk_pairs = [("5V0-A", "3V3-B"), ("CLK1", "CLK2"), ("SPI0", "I2C1"), ("PWM-L", "PWM-H")]

    cells: list[_CellPlan] = []
    for idx in range(total_cells):
        r, c = divmod(idx, cols)
        x0 = margin_x + c * cell_w + 5
        y0 = margin_y + r * cell_h + 5
        x1 = margin_x + (c + 1) * cell_w - 6
        y1 = margin_y + (r + 1) * cell_h - 6
        cw = x1 - x0
        ch = y1 - y0

        comp_w = int(rng.integers(max(30, cw // 3), max(38, int(cw * 0.56))))
        comp_h = int(rng.integers(max(18, ch // 4), max(24, int(ch * 0.34))))
        cx0 = x0 + max(8, (cw - comp_w) // 2)
        cy0 = y0 + max(18, (ch - comp_h) // 2 - 2)
        comp_box = (cx0, cy0, min(x1 - 8, cx0 + comp_w), min(y1 - 20, cy0 + comp_h))

        role: Literal["populated", "empty_pads", "bare"]
        if idx == bare_cell:
            role = "bare"
        elif idx in empty_pad_cells:
            role = "empty_pads"
        else:
            role = "populated"

        prefix = prefixes[idx % len(prefixes)]
        designator = f"{prefix}{idx + 1}"
        color_idx = int(rng.integers(0, len(palettes_a)))
        val_a, val_b = val_pairs[int(rng.integers(0, len(val_pairs)))]
        silk_a, silk_b = silk_pairs[int(rng.integers(0, len(silk_pairs)))]
        cells.append(
            _CellPlan(
                index=idx,
                row=r,
                col=c,
                bounds=(x0, y0, x1, y1),
                role=role,
                designator=designator,
                comp_box=comp_box,
                color_a=palettes_a[color_idx],
                color_b=palettes_b[color_idx],
                value_a=val_a,
                value_b=val_b,
                silk_a=silk_a,
                silk_b=silk_b,
            )
        )

    return _BoardPlan(
        board_id=board_id,
        board_seed=board_seed,
        width=width,
        height=height,
        background=np.asarray(bg_img, dtype=np.uint8),
        cells=tuple(cells),
    )


def _pin_positions(cx0: int, cx1: int) -> list[int]:
    width = cx1 - cx0
    count = max(3, width // 14)
    step = max(6, (width - 10) // max(1, count - 1))
    return [min(cx1 - 3, cx0 + 5 + i * step) for i in range(count)]


def _draw_pads(draw: ImageDraw.ImageDraw, comp_box: tuple[int, int, int, int]) -> None:
    cx0, cy0, cx1, cy1 = comp_box
    pad_color = (204, 174, 94)
    for px in _pin_positions(cx0, cx1):
        draw.rectangle([px - 3, cy0 - 6, px + 3, cy0 + 2], fill=pad_color)
        draw.rectangle([px - 3, cy1 - 2, px + 3, cy1 + 6], fill=pad_color)


def _draw_pins_and_courtyard(
    draw: ImageDraw.ImageDraw,
    comp_box: tuple[int, int, int, int],
    designator: str,
) -> None:
    cx0, cy0, cx1, cy1 = comp_box
    pin_color = (212, 216, 222)
    silk = (232, 238, 226)
    for px in _pin_positions(cx0, cx1):
        draw.rectangle([px - 2, cy0 - 5, px + 2, cy0 + 1], fill=pin_color)
        draw.rectangle([px - 2, cy1 - 1, px + 2, cy1 + 5], fill=pin_color)
    draw.rectangle([cx0 - 4, cy0 - 7, cx1 + 4, cy1 + 7], outline=silk, width=1)
    draw.text((cx0 - 2, cy0 - 17), designator, fill=silk)


def _draw_body(
    draw: ImageDraw.ImageDraw,
    comp_box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    *,
    upgraded_package: bool = False,
) -> None:
    cx0, cy0, cx1, cy1 = comp_box
    draw.rounded_rectangle(
        [cx0, cy0, cx1, cy1], radius=3, fill=color, outline=(12, 14, 16), width=2
    )
    if upgraded_package:
        band_x = cx0 + max(4, (cx1 - cx0) // 4)
        draw.rectangle([cx0 + 2, cy0 + 2, band_x, cy1 - 2], fill=(232, 210, 118))
        draw.rectangle(
            [cx1 - 5, cy0 + 3, cx1 - 2, cy1 - 3], fill=(232, 210, 118)
        )
    else:
        draw.ellipse([cx0 + 4, cy0 + 4, cx0 + 9, cy0 + 9], outline=(224, 224, 224), width=1)


def _draw_value_plaque(
    draw: ImageDraw.ImageDraw, cell: _CellPlan, value_text: str, *, highlighted: bool = False
) -> None:
    x0, _y0, x1, y1 = cell.bounds
    py = y1 - 12
    px = x0 + 4
    silk = (236, 240, 228)
    if highlighted:
        draw.rectangle([px - 1, py - 1, min(x1 - 4, px + 34), py + 10], outline=silk, width=1)
    draw.text((px + 1, py), value_text, fill=silk)


def _draw_local_trace(
    draw: ImageDraw.ImageDraw, cell: _CellPlan, *, mode: Literal["rev_a", "rev_b_full", "rev_b_partial"]
) -> None:
    x0, y0, x1, y1 = cell.bounds
    p_start = (x0 + 6, y0 + 8)
    p_end = (x1 - 6, y0 + 8)
    trace_color = (42, 152, 94)
    reroute_color = (64, 178, 112)
    pad_color = (198, 170, 92)

    if mode == "rev_a":
        mid_x = (x0 + x1) // 2
        draw.line([p_start, (mid_x, y0 + 4), p_end], fill=trace_color, width=3)
    elif mode == "rev_b_full":
        low_y = y1 - 5
        mid_x = x1 - 10
        draw.line(
            [p_start, (x0 + 6, low_y), (mid_x, low_y), p_end],
            fill=reroute_color,
            width=3,
        )
        draw.ellipse([mid_x - 4, low_y - 4, mid_x + 4, low_y + 4], fill=pad_color)
    # In rev_b_partial, the old upper trace is etched/cut away while the new
    # lower jumper path was omitted (strict pixel subset of rev_b_full).

    for px, py in (p_start, p_end):
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=pad_color)


def _draw_local_silkscreen(
    draw: ImageDraw.ImageDraw, cell: _CellPlan, *, mode: Literal["rev_a", "rev_b_full", "rev_b_partial"]
) -> None:
    _x0, _y0, x1, y1 = cell.bounds
    sx = max(cell.bounds[0] + 40, x1 - 48)
    sy = y1 - 13
    silk = (234, 240, 228)
    text = cell.silk_b if mode == "rev_b_full" else cell.silk_a
    draw.text((sx, sy), text, fill=silk)
    # Polarity / revision marker to the right of the silkscreen label
    bx0, by0 = min(x1 - 11, sx + 34), sy - 1
    if mode in ("rev_b_full", "rev_b_partial"):
        draw.rectangle([bx0, by0, min(x1 - 2, bx0 + 8), by0 + 10], fill=silk)
    else:
        draw.line([(bx0, by0 + 9), (min(x1 - 2, bx0 + 8), by0 + 9)], fill=silk, width=1)


def _render_cell(draw: ImageDraw.ImageDraw, cell: _CellPlan, mod: _CellMod) -> None:
    if cell.role == "bare":
        return

    if cell.role == "empty_pads":
        _draw_pads(draw, cell.comp_box)
        if mod.change_type == "component_added":
            _draw_pins_and_courtyard(draw, cell.comp_box, cell.designator)
            if mod.completeness == "full" and not mod.missing_component_defect:
                _draw_body(draw, cell.comp_box, cell.color_b, upgraded_package=True)
        return

    # cell.role == "populated"
    trace_mode: Literal["rev_a", "rev_b_full", "rev_b_partial"] = "rev_a"
    if mod.change_type == "trace_reroute":
        trace_mode = "rev_b_full" if mod.completeness == "full" else "rev_b_partial"
    _draw_local_trace(draw, cell, mode=trace_mode)

    silk_mode: Literal["rev_a", "rev_b_full", "rev_b_partial"] = "rev_a"
    if mod.change_type == "silkscreen_changed":
        silk_mode = "rev_b_full" if mod.completeness == "full" else "rev_b_partial"
    _draw_local_silkscreen(draw, cell, mode=silk_mode)

    _draw_pads(draw, cell.comp_box)

    if mod.missing_component_defect:
        # Unauthorised missing-component defect leaves empty pads exposed.
        if mod.change_type == "component_value_changed":
            _draw_value_plaque(draw, cell, cell.value_b, highlighted=True)
        else:
            _draw_value_plaque(draw, cell, cell.value_a, highlighted=False)
        return

    if mod.change_type == "component_removed":
        if mod.completeness == "full":
            cx0, cy0, _cx1, _cy1 = cell.comp_box
            draw.text((cx0 + 2, cy0 + 2), "DNP", fill=(230, 234, 214))
            _draw_value_plaque(draw, cell, cell.value_a, highlighted=False)
        else:
            # Partial removal: body sheared off, pins & courtyard left uncleaned.
            _draw_pins_and_courtyard(draw, cell.comp_box, cell.designator)
            _draw_value_plaque(draw, cell, cell.value_a, highlighted=False)
        return

    if mod.change_type == "component_value_changed":
        _draw_pins_and_courtyard(draw, cell.comp_box, cell.designator)
        if mod.completeness == "full":
            _draw_body(draw, cell.comp_box, cell.color_b, upgraded_package=True)
        else:
            # Partial value change: silkscreen plaque updated, old package left mounted.
            _draw_body(draw, cell.comp_box, cell.color_a, upgraded_package=False)
        _draw_value_plaque(draw, cell, cell.value_b, highlighted=True)
        return

    # Unmodified populated component (or trace/silkscreen change on this cell)
    _draw_pins_and_courtyard(draw, cell.comp_box, cell.designator)
    _draw_body(draw, cell.comp_box, cell.color_a, upgraded_package=False)
    _draw_value_plaque(draw, cell, cell.value_a, highlighted=False)


def _render_board(plan: _BoardPlan, mods: dict[int, _CellMod]) -> np.ndarray:
    image = Image.fromarray(plan.background.copy(), mode="RGB")
    draw = ImageDraw.Draw(image)
    default_mod = _CellMod()
    for cell in plan.cells:
        _render_cell(draw, cell, mods.get(cell.index, default_mod))
    return np.array(image, dtype=np.uint8)


def _change_footprint(
    plan: _BoardPlan,
    rev_a: np.ndarray,
    cell: _CellPlan,
    change_type: AuthorisedChangeType,
    completeness: Literal["full", "partial"] = "full",
) -> np.ndarray:
    scratch = _render_board(
        plan, {cell.index: _CellMod(change_type=change_type, completeness=completeness)}
    )
    return np.any(scratch != rev_a, axis=-1)


def _describe_change(
    cell: _CellPlan,
    change_type: AuthorisedChangeType,
    bbox: tuple[int, int, int, int],
) -> tuple[str, str]:
    box_list = list(bbox)
    if change_type == "component_added":
        return (
            cell.designator,
            f"Populate new component {cell.designator} on reserved pads at {box_list}.",
        )
    if change_type == "component_removed":
        return (
            cell.designator,
            f"Depopulate (DNP) component {cell.designator} and mark DNP at {box_list}.",
        )
    if change_type == "component_value_changed":
        return (
            cell.designator,
            f"Replace {cell.designator} package/value ({cell.value_a} -> {cell.value_b}) at {box_list}.",
        )
    if change_type == "trace_reroute":
        net_name = f"NET-{cell.designator}"
        return (
            net_name,
            f"Reroute copper trace {net_name} from upper path to lower via channel at {box_list}.",
        )
    silk_name = f"SILK-{cell.designator}"
    return (
        silk_name,
        f"Update silkscreen callout {silk_name} ({cell.silk_a} -> {cell.silk_b}) at {box_list}.",
    )


def _compose_natural_language(
    eco_id: str, from_rev: str, to_rev: str, entries: list[ECOEntry]
) -> str:
    if not entries:
        return f"{eco_id} ({from_rev} to {to_rev}): No authorised board modifications."
    clauses = [e.description.rstrip(".") for e in entries]
    return f"{eco_id} ({from_rev} to {to_rev}): " + "; ".join(clauses) + "."


def _inject_overlay_defect(
    image: np.ndarray,
    cell: _CellPlan,
    defect_type: DefectType,
    anchor: tuple[int, int],
) -> np.ndarray:
    """Inject solder_bridge, scratch, or burn_mark strictly within ``cell.bounds``."""

    pil_img = Image.fromarray(image.copy(), mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    mask_img = Image.new("L", (image.shape[1], image.shape[0]), 0)
    mask_draw = ImageDraw.Draw(mask_img)

    ax, ay = anchor
    bounds = cell.bounds

    if defect_type == "solder_bridge":
        blob = _clamp_box((ax - 13, ay - 6, ax + 13, ay + 6), bounds)
        inner = _clamp_box((ax - 7, ay - 3, ax + 7, ay + 3), bounds)
        draw.ellipse(list(blob), fill=(216, 220, 224), outline=(144, 148, 154), width=1)
        draw.ellipse(list(inner), fill=(242, 244, 246))
        mask_draw.ellipse(list(blob), fill=255)
    elif defect_type == "scratch":
        p0 = (
            max(bounds[0] + 3, min(bounds[2] - 3, ax - 14)),
            max(bounds[1] + 3, min(bounds[3] - 3, ay - 9)),
        )
        p1 = (
            max(bounds[0] + 3, min(bounds[2] - 3, ax + 14)),
            max(bounds[1] + 3, min(bounds[3] - 3, ay + 9)),
        )
        if p0 == p1:
            p1 = (min(bounds[2] - 2, p0[0] + 8), min(bounds[3] - 2, p0[1] + 6))
        draw.line([p0, p1], fill=(218, 198, 126), width=5)
        draw.line([p0, p1], fill=(248, 234, 176), width=2)
        mask_draw.line([p0, p1], fill=255, width=6)
    elif defect_type == "burn_mark":
        r = min(13, max(6, min(bounds[2] - bounds[0], bounds[3] - bounds[1]) // 6))
        outer = _clamp_box((ax - r, ay - r, ax + r, ay + r), bounds)
        ir = max(2, r // 2)
        inner = _clamp_box((ax - ir, ay - ir, ax + ir, ay + ir), bounds)
        draw.ellipse(list(outer), fill=(34, 22, 16))
        draw.ellipse(list(inner), fill=(12, 9, 8))
        mask_draw.ellipse(list(outer), fill=255)
    else:
        raise ValueError(f"Unsupported overlay defect {defect_type!r}")

    image[:] = np.array(pil_img, dtype=np.uint8)
    return np.array(mask_img, dtype=np.uint8)


def _select_cell_for_change(
    plan: _BoardPlan,
    change_type: AuthorisedChangeType,
    used_indices: set[int],
    rng: np.random.Generator,
) -> _CellPlan:
    target_role = "empty_pads" if change_type == "component_added" else "populated"
    candidates = [
        c for c in plan.cells if c.role == target_role and c.index not in used_indices
    ]
    if not candidates:
        raise RuntimeError(f"No available cell with role={target_role!r} for {change_type!r}")
    choice = candidates[int(rng.integers(0, len(candidates)))]
    used_indices.add(choice.index)
    return choice


def generate_revision_sample(
    *,
    board_seed: int = 500_000,
    sample_seed: int = 1,
    hard_case: HardCaseType = "correct_change",
    board_id: str | None = None,
    sample_id: str | None = None,
    split: SplitName = "train",
    width: int = 640,
    height: int = 480,
    primary_change: AuthorisedChangeType | None = None,
    defect_type: DefectType | None = None,
    wrong_note_subtype: WrongNoteSubtype | None = None,
) -> RevisionSample:
    """Generate one deterministic paired Rev-A / Rev-B ECO verification sample."""

    if hard_case not in HARD_CASE_TYPES:
        raise ValueError(f"Unknown hard_case {hard_case!r}; choose from {HARD_CASE_TYPES}")
    if primary_change is not None and primary_change not in AUTHORISED_CHANGE_TYPES:
        raise ValueError(f"Unknown primary_change {primary_change!r}")
    if defect_type is not None and defect_type not in DEFECT_TYPES:
        raise ValueError(f"Unknown defect_type {defect_type!r}")

    resolved_board_id = board_id or f"board_{board_seed}"
    resolved_sample_id = sample_id or f"{split}_{hard_case}_b{board_seed}_s{sample_seed:04d}"

    plan = _plan_board(resolved_board_id, board_seed, width, height)
    rev_a = _render_board(plan, {})

    rng = np.random.default_rng([board_seed, sample_seed])
    chosen_change: AuthorisedChangeType = (
        primary_change
        if primary_change is not None
        else AUTHORISED_CHANGE_TYPES[int(rng.integers(0, len(AUTHORISED_CHANGE_TYPES)))]
    )
    second_change: AuthorisedChangeType = AUTHORISED_CHANGE_TYPES[
        (AUTHORISED_CHANGE_TYPES.index(chosen_change) + int(rng.integers(1, len(AUTHORISED_CHANGE_TYPES))))
        % len(AUTHORISED_CHANGE_TYPES)
    ]

    used_cells: set[int] = set()
    mods: dict[int, _CellMod] = {}
    auth_bool = np.zeros((height, width), dtype=bool)
    defect_mask = np.zeros((height, width), dtype=np.uint8)
    eco_entries: list[ECOEntry] = []
    entry_audit: list[dict[str, object]] = []
    applied_records: list[dict[str, object]] = []

    chosen_defect: DefectType | None = None
    defect_inside = False
    resolved_wrong_subtype: WrongNoteSubtype | None = None
    eco_compliant = True

    if hard_case == "correct_change":
        num_changes = int(rng.integers(1, 3))
        change_seq = [chosen_change, second_change][:num_changes]
        for idx_c, ctype in enumerate(change_seq, start=1):
            cell = _select_cell_for_change(plan, ctype, used_cells, rng)
            foot = _change_footprint(plan, rev_a, cell, ctype, "full")
            bbox = _mask_bbox(foot)
            assert bbox is not None
            mods[cell.index] = _CellMod(change_type=ctype, completeness="full")
            auth_bool |= foot
            desig, desc = _describe_change(cell, ctype, bbox)
            eid = f"ECO-{idx_c:02d}"
            eco_entries.append(ECOEntry(eid, ctype, desig, bbox, desc))
            entry_audit.append({"entry_id": eid, "status": "applied"})
            px = int(np.count_nonzero(foot))
            applied_records.append(
                {
                    "change_type": ctype,
                    "designator": desig,
                    "bbox": list(bbox),
                    "completeness": "full",
                    "listed_in_eco": True,
                    "applied_pixel_count": px,
                    "expected_pixel_count": px,
                }
            )

    elif hard_case == "missing_authorised_change":
        eco_compliant = False
        # Entry 1 is applied; Entry 2 is authorised in the ECO but omitted on Rev-B.
        cell_applied = _select_cell_for_change(plan, chosen_change, used_cells, rng)
        foot_applied = _change_footprint(plan, rev_a, cell_applied, chosen_change, "full")
        bbox_applied = _mask_bbox(foot_applied)
        assert bbox_applied is not None
        mods[cell_applied.index] = _CellMod(change_type=chosen_change, completeness="full")
        auth_bool |= foot_applied
        desig1, desc1 = _describe_change(cell_applied, chosen_change, bbox_applied)
        eco_entries.append(ECOEntry("ECO-01", chosen_change, desig1, bbox_applied, desc1))
        entry_audit.append({"entry_id": "ECO-01", "status": "applied"})
        px1 = int(np.count_nonzero(foot_applied))
        applied_records.append(
            {
                "change_type": chosen_change,
                "designator": desig1,
                "bbox": list(bbox_applied),
                "completeness": "full",
                "listed_in_eco": True,
                "applied_pixel_count": px1,
                "expected_pixel_count": px1,
            }
        )

        cell_missing = _select_cell_for_change(plan, second_change, used_cells, rng)
        foot_missing = _change_footprint(plan, rev_a, cell_missing, second_change, "full")
        bbox_missing = _mask_bbox(foot_missing)
        assert bbox_missing is not None
        auth_bool |= foot_missing
        desig2, desc2 = _describe_change(cell_missing, second_change, bbox_missing)
        eco_entries.append(ECOEntry("ECO-02", second_change, desig2, bbox_missing, desc2))
        entry_audit.append({"entry_id": "ECO-02", "status": "missing"})

    elif hard_case == "partial_change":
        eco_compliant = False
        cell = _select_cell_for_change(plan, chosen_change, used_cells, rng)
        foot_full = _change_footprint(plan, rev_a, cell, chosen_change, "full")
        foot_part = _change_footprint(plan, rev_a, cell, chosen_change, "partial")
        bbox = _mask_bbox(foot_full)
        assert bbox is not None
        mods[cell.index] = _CellMod(change_type=chosen_change, completeness="partial")
        auth_bool |= foot_full
        desig, desc = _describe_change(cell, chosen_change, bbox)
        eco_entries.append(ECOEntry("ECO-01", chosen_change, desig, bbox, desc))
        entry_audit.append({"entry_id": "ECO-01", "status": "partial"})
        applied_records.append(
            {
                "change_type": chosen_change,
                "designator": desig,
                "bbox": list(bbox),
                "completeness": "partial",
                "listed_in_eco": True,
                "applied_pixel_count": int(np.count_nonzero(foot_part)),
                "expected_pixel_count": int(np.count_nonzero(foot_full)),
            }
        )

    elif hard_case == "defect_inside_authorised":
        defect_inside = True
        chosen_defect = (
            defect_type
            if defect_type is not None
            else DEFECT_TYPES[int(rng.integers(0, len(DEFECT_TYPES)))]
        )
        # When missing_component occurs inside an authorised change, use
        # component_value_changed so Rev-A (populated), Rev-B_ideal (new package),
        # and Rev-B_actual (updated value plaque + knocked-off missing body) are
        # all pairwise distinct and overlap heavily.
        effective_change: AuthorisedChangeType = (
            "component_value_changed"
            if chosen_defect == "missing_component"
            else chosen_change
        )
        cell = _select_cell_for_change(plan, effective_change, used_cells, rng)
        foot_full = _change_footprint(plan, rev_a, cell, effective_change, "full")
        bbox = _mask_bbox(foot_full)
        assert bbox is not None
        auth_bool |= foot_full
        desig, desc = _describe_change(cell, effective_change, bbox)
        eco_entries.append(ECOEntry("ECO-01", effective_change, desig, bbox, desc))
        entry_audit.append({"entry_id": "ECO-01", "status": "applied"})
        px = int(np.count_nonzero(foot_full))
        applied_records.append(
            {
                "change_type": effective_change,
                "designator": desig,
                "bbox": list(bbox),
                "completeness": "full",
                "listed_in_eco": True,
                "applied_pixel_count": px,
                "expected_pixel_count": px,
            }
        )
        if chosen_defect == "missing_component":
            mods[cell.index] = _CellMod(
                change_type=effective_change,
                completeness="full",
                missing_component_defect=True,
            )
        else:
            mods[cell.index] = _CellMod(change_type=effective_change, completeness="full")

    elif hard_case == "defect_outside_authorised":
        defect_inside = False
        chosen_defect = (
            defect_type
            if defect_type is not None
            else DEFECT_TYPES[int(rng.integers(0, len(DEFECT_TYPES)))]
        )
        cell = _select_cell_for_change(plan, chosen_change, used_cells, rng)
        foot_full = _change_footprint(plan, rev_a, cell, chosen_change, "full")
        bbox = _mask_bbox(foot_full)
        assert bbox is not None
        mods[cell.index] = _CellMod(change_type=chosen_change, completeness="full")
        auth_bool |= foot_full
        desig, desc = _describe_change(cell, chosen_change, bbox)
        eco_entries.append(ECOEntry("ECO-01", chosen_change, desig, bbox, desc))
        entry_audit.append({"entry_id": "ECO-01", "status": "applied"})
        px = int(np.count_nonzero(foot_full))
        applied_records.append(
            {
                "change_type": chosen_change,
                "designator": desig,
                "bbox": list(bbox),
                "completeness": "full",
                "listed_in_eco": True,
                "applied_pixel_count": px,
                "expected_pixel_count": px,
            }
        )

    elif hard_case == "incomplete_note":
        eco_compliant = False
        cell1 = _select_cell_for_change(plan, chosen_change, used_cells, rng)
        foot1 = _change_footprint(plan, rev_a, cell1, chosen_change, "full")
        bbox1 = _mask_bbox(foot1)
        assert bbox1 is not None
        mods[cell1.index] = _CellMod(change_type=chosen_change, completeness="full")
        auth_bool |= foot1
        desig1, desc1 = _describe_change(cell1, chosen_change, bbox1)
        eco_entries.append(ECOEntry("ECO-01", chosen_change, desig1, bbox1, desc1))
        entry_audit.append({"entry_id": "ECO-01", "status": "applied"})
        px1 = int(np.count_nonzero(foot1))
        applied_records.append(
            {
                "change_type": chosen_change,
                "designator": desig1,
                "bbox": list(bbox1),
                "completeness": "full",
                "listed_in_eco": True,
                "applied_pixel_count": px1,
                "expected_pixel_count": px1,
            }
        )

        # Second change is physically applied on Rev-B, but omitted from the ECO note.
        cell2 = _select_cell_for_change(plan, second_change, used_cells, rng)
        foot2 = _change_footprint(plan, rev_a, cell2, second_change, "full")
        bbox2 = _mask_bbox(foot2)
        assert bbox2 is not None
        mods[cell2.index] = _CellMod(change_type=second_change, completeness="full")
        desig2, _desc2 = _describe_change(cell2, second_change, bbox2)
        px2 = int(np.count_nonzero(foot2))
        applied_records.append(
            {
                "change_type": second_change,
                "designator": desig2,
                "bbox": list(bbox2),
                "completeness": "full",
                "listed_in_eco": False,
                "applied_pixel_count": px2,
                "expected_pixel_count": px2,
            }
        )

    elif hard_case == "wrong_note":
        eco_compliant = False
        resolved_wrong_subtype = (
            wrong_note_subtype
            if wrong_note_subtype is not None
            else ("wrong_location" if int(rng.integers(0, 2)) == 0 else "not_present")
        )
        if resolved_wrong_subtype == "wrong_location":
            cell_true = _select_cell_for_change(plan, chosen_change, used_cells, rng)
            foot_true = _change_footprint(plan, rev_a, cell_true, chosen_change, "full")
            bbox_true = _mask_bbox(foot_true)
            assert bbox_true is not None
            mods[cell_true.index] = _CellMod(change_type=chosen_change, completeness="full")
            desig_true, _ = _describe_change(cell_true, chosen_change, bbox_true)
            px_true = int(np.count_nonzero(foot_true))
            applied_records.append(
                {
                    "change_type": chosen_change,
                    "designator": desig_true,
                    "bbox": list(bbox_true),
                    "completeness": "full",
                    "listed_in_eco": False,
                    "applied_pixel_count": px_true,
                    "expected_pixel_count": px_true,
                }
            )
            # Pick a disjoint untouched cell for the wrong ECO coordinates.
            untouched = [c for c in plan.cells if c.index not in used_cells]
            wrong_cell = untouched[int(rng.integers(0, len(untouched)))]
            used_cells.add(wrong_cell.index)
            wrong_bbox = wrong_cell.comp_box
            desig_wrong, desc_wrong = _describe_change(wrong_cell, chosen_change, wrong_bbox)
            eco_entries.append(
                ECOEntry("ECO-01", chosen_change, desig_wrong, wrong_bbox, desc_wrong)
            )
            entry_audit.append({"entry_id": "ECO-01", "status": "wrong_location"})
        else:
            # not_present: ECO claims removal/value-change on the bare cell where
            # no component exists on either Rev-A or Rev-B.
            bare_cells = [c for c in plan.cells if c.role == "bare"]
            bare = bare_cells[0]
            used_cells.add(bare.index)
            bogus_type: AuthorisedChangeType = (
                "component_removed"
                if chosen_change not in ("component_removed", "component_value_changed")
                else chosen_change
            )
            bogus_bbox = bare.comp_box
            desig_bogus, desc_bogus = _describe_change(bare, bogus_type, bogus_bbox)
            eco_entries.append(
                ECOEntry("ECO-01", bogus_type, desig_bogus, bogus_bbox, desc_bogus)
            )
            entry_audit.append({"entry_id": "ECO-01", "status": "wrong_not_present"})

    rev_b = _render_board(plan, mods)

    # Inject physical manufacturing defects after board revision rendering.
    if hard_case == "defect_inside_authorised":
        assert chosen_defect is not None
        target_cell_idx = next(iter(mods))
        target_cell = plan.cells[target_cell_idx]
        if chosen_defect == "missing_component":
            ideal_without_defect = _render_board(
                plan,
                {
                    target_cell_idx: _CellMod(
                        change_type="component_value_changed", completeness="full"
                    )
                },
            )
            defect_mask = (np.any(rev_b != ideal_without_defect, axis=-1).astype(np.uint8) * 255)
        else:
            ys, xs = np.where(auth_bool)
            mid_idx = len(xs) // 2
            anchor = (int(xs[mid_idx]), int(ys[mid_idx]))
            defect_mask = _inject_overlay_defect(rev_b, target_cell, chosen_defect, anchor)

    elif hard_case == "defect_outside_authorised":
        assert chosen_defect is not None
        defect_cell = _select_cell_for_change(plan, "component_removed", used_cells, rng)
        if chosen_defect == "missing_component":
            before = rev_b.copy()
            mods_with_missing = {
                **mods,
                defect_cell.index: _CellMod(missing_component_defect=True),
            }
            rev_b = _render_board(plan, mods_with_missing)
            defect_mask = (np.any(rev_b != before, axis=-1).astype(np.uint8) * 255)
        else:
            cx0, cy0, cx1, cy1 = defect_cell.comp_box
            anchor = ((cx0 + cx1) // 2, (cy0 + cy1) // 2)
            defect_mask = _inject_overlay_defect(rev_b, defect_cell, chosen_defect, anchor)

    authorised_mask = (auth_bool.astype(np.uint8) * 255)
    defect_bbox = _mask_bbox(defect_mask)
    eco_id = f"ECO-{resolved_board_id.upper()}-S{sample_seed:04d}"
    eco = ECONote(
        eco_id=eco_id,
        board_id=resolved_board_id,
        from_revision="REV-A",
        to_revision="REV-B",
        entries=tuple(eco_entries),
        natural_language=_compose_natural_language(eco_id, "REV-A", "REV-B", eco_entries),
    )

    verdict: Literal["accept", "reject"] = (
        "accept" if hard_case == "correct_change" else "reject"
    )
    labels: dict[str, object] = {
        "sample_id": resolved_sample_id,
        "board_id": resolved_board_id,
        "board_seed": board_seed,
        "sample_seed": sample_seed,
        "split": split,
        "hard_case": hard_case,
        "verdict": verdict,
        "eco_compliant": eco_compliant,
        "has_unauthorised_defect": chosen_defect is not None,
        "defect_type": chosen_defect,
        "defect_bbox": list(defect_bbox) if defect_bbox is not None else None,
        "defect_inside_authorised": defect_inside,
        "wrong_note_subtype": resolved_wrong_subtype,
        "authorised_pixel_count": int(np.count_nonzero(authorised_mask)),
        "defect_pixel_count": int(np.count_nonzero(defect_mask)),
        "applied_changes": applied_records,
        "eco_entry_audit": entry_audit,
    }

    return RevisionSample(
        sample_id=resolved_sample_id,
        board_id=resolved_board_id,
        board_seed=board_seed,
        sample_seed=sample_seed,
        split=split,
        hard_case=hard_case,
        rev_a_image=rev_a,
        rev_b_image=rev_b,
        authorised_mask=authorised_mask,
        defect_mask=defect_mask,
        eco=eco,
        labels=labels,
    )


def plan_revision_dataset_samples(
    *,
    split_counts: dict[str, int] | None = None,
    boards_per_split: dict[str, int] | None = None,
    seed_start: int = 500_000,
    width: int = 640,
    height: int = 480,
) -> list[RevisionSample]:
    """Generate a deterministic, board-disjoint train/validation/test pilot split."""

    counts = split_counts or {"train": 120, "validation": 40, "test": 40}
    if set(counts) != {"train", "validation", "test"} or any(v <= 0 for v in counts.values()):
        raise ValueError("split_counts must define positive train/validation/test sample counts")

    default_boards = {
        "train": min(counts["train"], max(1, min(24, counts["train"]))),
        "validation": min(counts["validation"], max(1, min(8, counts["validation"]))),
        "test": min(counts["test"], max(1, min(8, counts["test"]))),
    }
    board_counts = boards_per_split or default_boards
    if set(board_counts) != {"train", "validation", "test"} or any(
        v <= 0 for v in board_counts.values()
    ):
        raise ValueError("boards_per_split must define positive train/validation/test board counts")

    split_offsets: dict[SplitName, int] = {
        "train": 0,
        "validation": 100_000,
        "test": 200_000,
    }
    split_order: tuple[SplitName, ...] = ("train", "validation", "test")

    samples: list[RevisionSample] = []
    for split in split_order:
        n_samples = counts[split]
        n_boards = board_counts[split]
        base_offset = seed_start + split_offsets[split]
        for idx in range(n_samples):
            b_idx = idx % n_boards
            board_seed = base_offset + b_idx
            board_id = f"board_{split}_{b_idx:03d}"
            hard_case = HARD_CASE_TYPES[idx % len(HARD_CASE_TYPES)]
            primary_change = AUTHORISED_CHANGE_TYPES[idx % len(AUTHORISED_CHANGE_TYPES)]
            defect_choice: DefectType | None = None
            if hard_case in ("defect_inside_authorised", "defect_outside_authorised"):
                defect_choice = DEFECT_TYPES[(idx // len(HARD_CASE_TYPES)) % len(DEFECT_TYPES)]
            wrong_subtype: WrongNoteSubtype | None = None
            if hard_case == "wrong_note":
                wrong_subtype = (
                    "wrong_location" if (idx // len(HARD_CASE_TYPES)) % 2 == 0 else "not_present"
                )
            sample_seed = idx + 1
            sample_id = f"{split}_{idx:04d}_{hard_case}"
            samples.append(
                generate_revision_sample(
                    board_seed=board_seed,
                    sample_seed=sample_seed,
                    hard_case=hard_case,
                    board_id=board_id,
                    sample_id=sample_id,
                    split=split,
                    width=width,
                    height=height,
                    primary_change=primary_change,
                    defect_type=defect_choice,
                    wrong_note_subtype=wrong_subtype,
                )
            )
    return samples


def export_revision_dataset(
    output_dir: Path,
    *,
    split_counts: dict[str, int] | None = None,
    boards_per_split: dict[str, int] | None = None,
    seed_start: int = 500_000,
    width: int = 640,
    height: int = 480,
) -> dict[str, object]:
    """Export paired Rev-A/Rev-B images, masks, ECO JSONs, labels, and manifest CSV."""

    output_dir = Path(output_dir)
    samples = plan_revision_dataset_samples(
        split_counts=split_counts,
        boards_per_split=boards_per_split,
        seed_start=seed_start,
        width=width,
        height=height,
    )

    manifest_rows: list[dict[str, object]] = []
    split_boards: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    change_type_counter: Counter[str] = Counter()
    defect_counter: Counter[str] = Counter()

    for sample in samples:
        split_dir = output_dir / sample.split
        rev_a_dir = split_dir / "rev_a"
        rev_b_dir = split_dir / "rev_b"
        auth_dir = split_dir / "authorised_masks"
        def_dir = split_dir / "defect_masks"
        eco_dir = split_dir / "eco"
        lbl_dir = split_dir / "labels"
        for directory in (rev_a_dir, rev_b_dir, auth_dir, def_dir, eco_dir, lbl_dir):
            directory.mkdir(parents=True, exist_ok=True)

        rev_a_path = rev_a_dir / f"{sample.sample_id}.png"
        rev_b_path = rev_b_dir / f"{sample.sample_id}.png"
        auth_path = auth_dir / f"{sample.sample_id}.png"
        def_path = def_dir / f"{sample.sample_id}.png"
        eco_path = eco_dir / f"{sample.sample_id}.json"
        lbl_path = lbl_dir / f"{sample.sample_id}.json"

        Image.fromarray(sample.rev_a_image).save(rev_a_path)
        Image.fromarray(sample.rev_b_image).save(rev_b_path)
        Image.fromarray(sample.authorised_mask).save(auth_path)
        Image.fromarray(sample.defect_mask).save(def_path)
        eco_path.write_text(
            json.dumps(sample.eco.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        lbl_path.write_text(
            json.dumps(sample.labels, indent=2) + "\n", encoding="utf-8"
        )

        split_boards[sample.split].add(sample.board_id)
        for entry in sample.eco.entries:
            change_type_counter[entry.change_type] += 1
        if sample.labels["defect_type"] is not None:
            defect_counter[str(sample.labels["defect_type"])] += 1

        manifest_rows.append(
            {
                "split": sample.split,
                "sample_id": sample.sample_id,
                "board_id": sample.board_id,
                "board_seed": sample.board_seed,
                "sample_seed": sample.sample_seed,
                "hard_case": sample.hard_case,
                "verdict": sample.labels["verdict"],
                "eco_compliant": sample.labels["eco_compliant"],
                "has_unauthorised_defect": sample.labels["has_unauthorised_defect"],
                "defect_type": sample.labels["defect_type"] or "none",
                "eco_entry_count": len(sample.eco.entries),
                "authorised_pixels": sample.labels["authorised_pixel_count"],
                "defect_pixels": sample.labels["defect_pixel_count"],
                "rev_a_sha256": _sha256(rev_a_path),
                "rev_b_sha256": _sha256(rev_b_path),
                "authorised_mask_sha256": _sha256(auth_path),
                "defect_mask_sha256": _sha256(def_path),
                "eco_sha256": _sha256(eco_path),
                "labels_sha256": _sha256(lbl_path),
            }
        )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    hard_case_counts = dict(Counter(s.hard_case for s in samples))
    per_split_hard_cases = {
        sp: dict(Counter(s.hard_case for s in samples if s.split == sp))
        for sp in ("train", "validation", "test")
    }
    verdict_counts = dict(Counter(str(s.labels["verdict"]) for s in samples))

    summary: dict[str, object] = {
        "dataset_version": REVISION_DATASET_VERSION,
        "output_dir": str(output_dir),
        "image_size": [width, height],
        "total_samples": len(samples),
        "split_sample_counts": {
            sp: sum(1 for s in samples if s.split == sp)
            for sp in ("train", "validation", "test")
        },
        "split_unique_board_counts": {sp: len(bset) for sp, bset in split_boards.items()},
        "board_disjoint_across_splits": (
            not (split_boards["train"] & split_boards["validation"])
            and not (split_boards["train"] & split_boards["test"])
            and not (split_boards["validation"] & split_boards["test"])
        ),
        "hard_case_counts": hard_case_counts,
        "per_split_hard_case_counts": per_split_hard_cases,
        "verdict_counts": verdict_counts,
        "eco_entry_change_type_counts": dict(change_type_counter),
        "unauthorised_defect_counts": dict(defect_counter),
        "manifest_sha256": _sha256(manifest_path),
        "limitations": [
            (
                "Synthetic 2D Pillow rendering; does not model 3D solder meniscus, "
                "shadows, or camera perspective distortion."
            ),
            (
                "ECO notes use templated engineering grammar; real factory ECO packets "
                "contain PDF tables, free-text typos, and CAD netlists."
            ),
            "Pilot dataset evaluates Phase B conditioning logic before collecting real multi-revision PCB photographs.",
        ],
        "provenance": provenance(),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "DATASET_CARD.md").write_text(
        "# ECO-Conditioned PCB Revision Verification Pilot Dataset Card\n\n"
        f"- Version: `{REVISION_DATASET_VERSION}`\n"
        f"- Total paired samples: {len(samples)} (`train` / `validation` / `test`)\n"
        f"- Resolution: {width}x{height} RGB\n"
        "- Modalities per sample: `rev_a` PNG, `rev_b` PNG, `authorised_masks` PNG, "
        "`defect_masks` PNG, input-only `eco` JSON, ground-truth `labels` JSON\n"
        "- Splits are strictly board-disjoint (`board_id` and `board_seed` never cross splits).\n"
        "- Limitation: synthetic 2D pilot benchmark for algorithm verification; not real factory AOI data.\n",
        encoding="utf-8",
    )
    return summary


def create_revision_sample_figure(
    output_path: Path,
    *,
    seed_start: int = 700_000,
    width: int = 400,
    height: int = 300,
) -> dict[str, object]:
    """Render a 7-row contact sheet (one row per hard-case category) to ``output_path``."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    panel_w, panel_h = 220, 165
    gap = 10
    header_h = 34
    title_h = 38
    row_h = header_h + panel_h + 12
    canvas_w = gap * 4 + panel_w * 3
    canvas_h = title_h + len(HARD_CASE_TYPES) * row_h + 8

    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (gap, 10),
        (
            "ECO-Conditioned PCB Revision Pilot -- 7 Hard-Case Categories "
            "(Col 1: Rev-A | Col 2: Rev-B | Col 3: Masks & Diff)"
        ),
        fill=(236, 240, 246),
    )

    rendered_cases: list[dict[str, object]] = []
    for idx, hard_case in enumerate(HARD_CASE_TYPES):
        ctype = AUTHORISED_CHANGE_TYPES[idx % len(AUTHORISED_CHANGE_TYPES)]
        dtype = (
            DEFECT_TYPES[idx % len(DEFECT_TYPES)]
            if hard_case in ("defect_inside_authorised", "defect_outside_authorised")
            else None
        )
        sample = generate_revision_sample(
            board_seed=seed_start + idx,
            sample_seed=idx + 1,
            hard_case=hard_case,
            board_id=f"fig_b{idx:02d}",
            sample_id=f"fig_{hard_case}",
            split="test",
            width=width,
            height=height,
            primary_change=ctype,
            defect_type=dtype,
            wrong_note_subtype="wrong_location" if hard_case == "wrong_note" else None,
        )

        # Build diagnostic overlay: darkened Rev-B + emerald authorised mask +
        # crimson defect mask + amber unmasked diff + cyan ECO boxes.
        overlay_arr = (sample.rev_b_image.astype(np.float32) * 0.52).astype(np.uint8)
        auth = sample.authorised_mask > 0
        defect = sample.defect_mask > 0
        raw_diff = np.any(sample.rev_b_image != sample.rev_a_image, axis=-1)
        unmasked_diff = raw_diff & (~auth) & (~defect)

        overlay_arr[auth] = np.clip(
            0.35 * overlay_arr[auth] + np.array([26, 210, 145], dtype=np.float32) * 0.65,
            0,
            255,
        ).astype(np.uint8)
        overlay_arr[unmasked_diff] = np.clip(
            0.30 * overlay_arr[unmasked_diff] + np.array([245, 178, 38], dtype=np.float32) * 0.70,
            0,
            255,
        ).astype(np.uint8)
        overlay_arr[defect] = np.clip(
            0.20 * overlay_arr[defect] + np.array([244, 54, 68], dtype=np.float32) * 0.80,
            0,
            255,
        ).astype(np.uint8)

        panels = [
            Image.fromarray(sample.rev_a_image),
            Image.fromarray(sample.rev_b_image),
            Image.fromarray(overlay_arr),
        ]
        for p_img in panels:
            p_draw = ImageDraw.Draw(p_img)
            for entry in sample.eco.entries:
                p_draw.rectangle(list(entry.bbox), outline=(56, 224, 255), width=2)

        y_top = title_h + idx * row_h
        verdict = str(sample.labels["verdict"]).upper()
        badge_color = (34, 154, 96) if verdict == "ACCEPT" else (188, 54, 62)
        draw.rounded_rectangle([gap, y_top + 2, gap + 64, y_top + 20], radius=3, fill=badge_color)
        draw.text((gap + 8, y_top + 5), verdict, fill=(255, 255, 255))
        eco_short = sample.eco.natural_language
        max_chars = max(48, 84 - len(hard_case))
        if len(eco_short) > max_chars:
            eco_short = eco_short[: max_chars - 3] + "..."
        draw.text(
            (gap + 74, y_top + 5),
            f"[{hard_case}] {eco_short}",
            fill=(216, 224, 234),
        )

        for col_i, p_img in enumerate(panels):
            resized = p_img.resize((panel_w, panel_h), Image.Resampling.BILINEAR)
            px = gap + col_i * (panel_w + gap)
            py = y_top + header_h - 8
            canvas.paste(resized, (px, py))

        rendered_cases.append(
            {
                "hard_case": hard_case,
                "verdict": sample.labels["verdict"],
                "eco_natural_language": sample.eco.natural_language,
            }
        )

    canvas.save(output_path)
    return {
        "figure_path": str(output_path),
        "width": canvas_w,
        "height": canvas_h,
        "rows": rendered_cases,
    }
