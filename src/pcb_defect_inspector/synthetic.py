"""Deterministic synthetic PCB generation.

The generator is intentionally lightweight: it uses Pillow drawing primitives
instead of a graphics engine so experiments remain reproducible on a laptop or
in CI. A fixed seed produces the same board layout for the normal reference
and every defect variant, which makes reference-based evaluation meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

DefectType = Literal["missing_component", "solder_bridge", "scratch", "burn_mark"]
DEFECT_TYPES: tuple[DefectType, ...] = (
    "missing_component",
    "solder_bridge",
    "scratch",
    "burn_mark",
)


@dataclass(frozen=True)
class SyntheticPCB:
    """A generated board, its defect mask, and generation metadata."""

    image: np.ndarray
    mask: np.ndarray
    defect_type: DefectType | None
    seed: int
    metadata: dict[str, object]


@dataclass(frozen=True)
class _Component:
    x: int
    y: int
    width: int
    height: int
    color: tuple[int, int, int]
    label: str


def _board_background(rng: np.random.Generator, width: int, height: int) -> Image.Image:
    """Create a green solder-mask background with subtle deterministic noise."""

    base = np.zeros((height, width, 3), dtype=np.float32)
    vertical = np.linspace(0, 14, height, dtype=np.float32)[:, None]
    horizontal = np.linspace(-5, 7, width, dtype=np.float32)[None, :]
    lighting = vertical + horizontal
    base[..., 0] = 18 + lighting * 0.25
    base[..., 1] = 92 + lighting
    base[..., 2] = 58 + lighting * 0.45
    noise = rng.normal(0, 2.2, size=(height, width, 1))
    image = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(image, mode="RGB")


def _plan_components(
    rng: np.random.Generator, width: int, height: int
) -> list[_Component]:
    """Plan a non-overlapping grid of ICs, resistors, and capacitors."""

    components: list[_Component] = []
    palette = [
        (28, 30, 34),
        (42, 44, 50),
        (92, 58, 35),
        (35, 62, 112),
        (105, 105, 112),
    ]
    labels = ["U", "R", "C", "Q", "L"]

    columns = max(4, width // 118)
    rows = max(3, height // 112)
    cell_w = width // columns
    cell_h = height // rows

    for row in range(rows):
        for col in range(columns):
            if rng.random() < 0.16:
                continue
            comp_w = int(rng.integers(max(34, cell_w // 3), max(44, cell_w - 28)))
            comp_h = int(rng.integers(24, max(32, cell_h - 34)))
            x = col * cell_w + int(rng.integers(14, max(15, cell_w - comp_w - 10)))
            y = row * cell_h + int(rng.integers(14, max(15, cell_h - comp_h - 10)))
            label = f"{labels[len(components) % len(labels)]}{len(components) + 1}"
            components.append(
                _Component(
                    x=x,
                    y=y,
                    width=comp_w,
                    height=comp_h,
                    color=palette[int(rng.integers(0, len(palette)))],
                    label=label,
                )
            )
    return components


def _draw_traces(
    draw: ImageDraw.ImageDraw,
    rng: np.random.Generator,
    width: int,
    height: int,
    components: list[_Component],
) -> None:
    trace_color = (34, 132, 82)
    pad_color = (198, 170, 92)

    for _ in range(34):
        x1 = int(rng.integers(18, width - 18))
        y1 = int(rng.integers(18, height - 18))
        x2 = int(rng.integers(18, width - 18))
        y2 = int(rng.integers(18, height - 18))
        # Manhattan routing resembles PCB traces more than diagonal lines.
        draw.line([(x1, y1), (x2, y1), (x2, y2)], fill=trace_color, width=3)
        draw.ellipse([x1 - 4, y1 - 4, x1 + 4, y1 + 4], fill=pad_color)
        draw.ellipse([x2 - 4, y2 - 4, x2 + 4, y2 + 4], fill=pad_color)

    for component in components:
        cx = component.x + component.width // 2
        cy = component.y + component.height // 2
        draw.line([(component.x, cy), (18, cy)], fill=trace_color, width=2)
        draw.line(
            [(component.x + component.width, cy), (width - 18, cy)],
            fill=trace_color,
            width=2,
        )
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=pad_color)


def _draw_vias_and_silkscreen(
    draw: ImageDraw.ImageDraw,
    rng: np.random.Generator,
    width: int,
    height: int,
    components: list[_Component],
) -> None:
    """Add vias, fiducials, test points, and silkscreen markings."""

    via_outer = (184, 154, 82)
    via_inner = (24, 74, 50)
    for _ in range(90):
        x = int(rng.integers(22, width - 22))
        y = int(rng.integers(22, height - 22))
        radius = int(rng.integers(3, 6))
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=via_outer)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=via_inner)

    silkscreen = (232, 238, 226)
    for component in components:
        draw.rectangle(
            [
                component.x - 7,
                component.y - 12,
                component.x + component.width + 7,
                component.y + component.height + 12,
            ],
            outline=silkscreen,
            width=1,
        )
        draw.text(
            (component.x - 5, component.y + component.height + 14),
            component.label,
            fill=silkscreen,
        )
    draw.text((22, height - 24), "MYAN-PCB  REV A", fill=silkscreen)
    draw.text((width - 112, 16), "J1  PWR  GND", fill=silkscreen)
    for x, y in [(52, 52), (width - 52, 52), (52, height - 52)]:
        draw.ellipse([x - 7, y - 7, x + 7, y + 7], outline=silkscreen, width=2)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(220, 220, 220))


def _draw_component(draw: ImageDraw.ImageDraw, component: _Component) -> None:
    x, y = component.x, component.y
    x2, y2 = x + component.width, y + component.height
    pin_color = (205, 208, 212)

    # Pins first so the package body overlaps their inner ends.
    pin_count = max(3, component.width // 16)
    for index in range(pin_count):
        px = x + 6 + index * max(8, (component.width - 12) // max(1, pin_count - 1))
        draw.rectangle([px - 2, y - 7, px + 2, y + 2], fill=pin_color)
        draw.rectangle([px - 2, y2 - 2, px + 2, y2 + 7], fill=pin_color)

    draw.rounded_rectangle(
        [x, y, x2, y2], radius=4, fill=component.color, outline=(12, 14, 16), width=2
    )
    draw.ellipse([x + 6, y + 6, x + 14, y + 14], outline=(225, 225, 225), width=1)
    draw.text((x + 8, y + component.height // 2 - 5), component.label, fill=(232, 232, 232))


def _draw_empty_pads(draw: ImageDraw.ImageDraw, component: _Component) -> None:
    pad_color = (205, 176, 96)
    pin_count = max(3, component.width // 16)
    for index in range(pin_count):
        px = component.x + 6 + index * max(
            8, (component.width - 12) // max(1, pin_count - 1)
        )
        draw.rectangle(
            [px - 4, component.y - 8, px + 4, component.y + 3], fill=pad_color
        )
        draw.rectangle(
            [
                px - 4,
                component.y + component.height - 3,
                px + 4,
                component.y + component.height + 8,
            ],
            fill=pad_color,
        )
    draw.rectangle(
        [
            component.x,
            component.y,
            component.x + component.width,
            component.y + component.height,
        ],
        outline=(230, 230, 210),
        width=1,
    )


def generate_pcb(
    seed: int = 42,
    width: int = 640,
    height: int = 480,
    defect: DefectType | None = None,
) -> SyntheticPCB:
    """Generate one synthetic PCB.

    Args:
        seed: Seed controlling layout and appearance.
        width: Board width in pixels.
        height: Board height in pixels.
        defect: Optional defect to inject. ``None`` creates a normal board.

    Returns:
        A :class:`SyntheticPCB` containing an RGB image and binary mask.
    """

    if width < 240 or height < 180:
        raise ValueError("Synthetic boards must be at least 240x180 pixels")
    if defect is not None and defect not in DEFECT_TYPES:
        raise ValueError(f"Unknown defect {defect!r}; choose from {DEFECT_TYPES}")

    rng = np.random.default_rng(seed)
    image = _board_background(rng, width, height)
    draw = ImageDraw.Draw(image)
    components = _plan_components(rng, width, height)

    # Precompute every defect choice before drawing. This keeps RNG use stable
    # across normal/defective variants with the same seed.
    missing_index = int(rng.integers(0, len(components)))
    bridge_component = components[int(rng.integers(0, len(components)))]
    scratch_start = (
        int(rng.integers(30, width // 2)),
        int(rng.integers(30, height - 30)),
    )
    scratch_end = (
        int(rng.integers(width // 2, width - 30)),
        int(rng.integers(30, height - 30)),
    )
    burn_center = (
        int(rng.integers(70, width - 70)),
        int(rng.integers(60, height - 60)),
    )
    burn_radius = int(rng.integers(24, 48))

    _draw_traces(draw, rng, width, height, components)
    _draw_vias_and_silkscreen(draw, rng, width, height, components)
    draw.rounded_rectangle(
        [8, 8, width - 9, height - 9], radius=12, outline=(13, 70, 44), width=4
    )
    for hole_x, hole_y in [(28, 28), (width - 28, 28), (28, height - 28), (width - 28, height - 28)]:
        draw.ellipse(
            [hole_x - 9, hole_y - 9, hole_x + 9, hole_y + 9],
            fill=(226, 226, 226),
            outline=(90, 90, 90),
            width=2,
        )

    mask_image = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_image)

    for index, component in enumerate(components):
        if defect == "missing_component" and index == missing_index:
            _draw_empty_pads(draw, component)
            mask_draw.rectangle(
                [
                    component.x - 4,
                    component.y - 10,
                    component.x + component.width + 4,
                    component.y + component.height + 10,
                ],
                fill=255,
            )
        else:
            _draw_component(draw, component)

    if defect == "solder_bridge":
        x = bridge_component.x + bridge_component.width // 2
        y = bridge_component.y + bridge_component.height + 8
        blob = [x - 34, y - 10, x + 34, y + 16]
        draw.ellipse(blob, fill=(214, 218, 222), outline=(145, 150, 155), width=2)
        draw.ellipse(
            [x - 18, y - 4, x + 20, y + 10], fill=(238, 240, 242)
        )
        mask_draw.ellipse(blob, fill=255)
    elif defect == "scratch":
        draw.line([scratch_start, scratch_end], fill=(214, 196, 126), width=7)
        draw.line([scratch_start, scratch_end], fill=(246, 232, 174), width=3)
        mask_draw.line([scratch_start, scratch_end], fill=255, width=9)
    elif defect == "burn_mark":
        cx, cy = burn_center
        r = burn_radius
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(35, 24, 18))
        draw.ellipse(
            [cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2],
            fill=(12, 10, 9),
        )
        mask_draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)

    mask = np.asarray(mask_image, dtype=np.uint8)
    bbox: list[int] | None = None
    if np.any(mask):
        ys, xs = np.where(mask > 0)
        bbox = [int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))]

    return SyntheticPCB(
        image=np.asarray(image, dtype=np.uint8),
        mask=mask,
        defect_type=defect,
        seed=seed,
        metadata={
            "width": width,
            "height": height,
            "component_count": len(components),
            "defect_bbox": bbox,
            "defect_pixel_count": int(np.count_nonzero(mask)),
        },
    )
