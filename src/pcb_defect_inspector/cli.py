"""Command-line interface for PCB Defect Inspector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .detector import inspect_against_reference, inspect_image
from .evaluation import evaluate_synthetic
from .synthetic import DEFECT_TYPES, generate_pcb
from .visualize import create_overlay


def _save_image(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _save_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pcb-inspector",
        description="Generate and inspect synthetic printed circuit boards.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate a synthetic PCB")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--width", type=int, default=640)
    generate.add_argument("--height", type=int, default=480)
    generate.add_argument("--defect", choices=DEFECT_TYPES, default=None)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--mask", type=Path, default=None)

    inspect = subparsers.add_parser("inspect", help="Inspect a PCB image")
    inspect.add_argument("--image", type=Path, required=True)
    inspect.add_argument("--reference", type=Path, default=None)
    inspect.add_argument("--threshold", type=float, default=0.18)
    inspect.add_argument("--overlay", type=Path, default=None)
    inspect.add_argument("--report", type=Path, default=None)

    evaluate = subparsers.add_parser(
        "evaluate", help="Run the synthetic reference-based benchmark"
    )
    evaluate.add_argument("--samples-per-defect", type=int, default=10)
    evaluate.add_argument("--seed-start", type=int, default=1000)
    evaluate.add_argument("--threshold", type=float, default=0.18)
    evaluate.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate":
        sample = generate_pcb(
            seed=args.seed,
            width=args.width,
            height=args.height,
            defect=args.defect,
        )
        _save_image(sample.image, args.output)
        if args.mask is not None:
            _save_image(sample.mask, args.mask)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "mask": str(args.mask) if args.mask else None,
                    "defect_type": sample.defect_type,
                    "seed": sample.seed,
                    **sample.metadata,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "inspect":
        image = _load_image(args.image)
        if args.reference is not None:
            result = inspect_against_reference(
                image, _load_image(args.reference), threshold=args.threshold
            )
            method = "reference-difference"
        else:
            result = inspect_image(image, threshold=max(args.threshold, 0.42))
            method = "local-contrast-exploratory"

        report = {"method": method, **result.to_dict()}
        if args.overlay is not None:
            _save_image(create_overlay(image, result), args.overlay)
            report["overlay"] = str(args.overlay)
        if args.report is not None:
            _save_json(report, args.report)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "evaluate":
        report = evaluate_synthetic(
            samples_per_defect=args.samples_per_defect,
            seed_start=args.seed_start,
            threshold=args.threshold,
        )
        if args.output is not None:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
