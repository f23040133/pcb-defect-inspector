"""Command-line interface for PCB Defect Inspector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .benchmark import benchmark_latency, benchmark_models, create_failure_gallery, robustness_benchmark
from .dashboard import generate_dashboard, load_json
from .dataset import export_synthetic_dataset, validate_real_dataset
from .deeppcb import benchmark_deeppcb, sweep_deeppcb_peak_parameters
from .deeppcb_classifier import benchmark_deeppcb_classifier, train_deeppcb_classifier
from .deeppcb_cnn import benchmark_deeppcb_cnn, train_deeppcb_cnn
from .detector import inspect_against_reference, inspect_image
from .dino_patchcore import benchmark_dino_patchcore_deeppcb, download_dinov2_onnx
from .evaluation import evaluate_synthetic
from .models import build_baselines
from .onnx_export import export_reference_detector_onnx
from .revision import create_revision_sample_figure, export_revision_dataset
from .revision_features import run_revision_phase_c_from_dir
from .revision_phase_e import run_revision_phase_e_from_dir, run_revision_phase_e_scale_1k
from .revision_verifier import run_revision_phase_b_from_dir
from .synthetic import DEFECT_TYPES, generate_pcb
from .visa import ablate_visa_dino, benchmark_visa_dino, summarise_visa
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
        description="Generate, inspect, benchmark, and deploy PCB defect inspection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="Generate a synthetic PCB")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--width", type=int, default=640)
    generate.add_argument("--height", type=int, default=480)
    generate.add_argument("--defect", choices=DEFECT_TYPES, default=None)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--mask", type=Path, default=None)

    inspect = sub.add_parser("inspect", help="Inspect a PCB image")
    inspect.add_argument("--image", type=Path, required=True)
    inspect.add_argument("--reference", type=Path, default=None)
    inspect.add_argument("--threshold", type=float, default=0.18)
    inspect.add_argument("--overlay", type=Path, default=None)
    inspect.add_argument("--report", type=Path, default=None)

    evaluate = sub.add_parser("evaluate", help="Run the synthetic reference benchmark")
    evaluate.add_argument("--samples-per-defect", type=int, default=10)
    evaluate.add_argument("--seed-start", type=int, default=1000)
    evaluate.add_argument("--threshold", type=float, default=0.18)
    evaluate.add_argument("--output", type=Path, default=None)

    export_dataset = sub.add_parser("export-dataset", help="Export COCO/YOLO synthetic data")
    export_dataset.add_argument("--output", type=Path, required=True)
    export_dataset.add_argument("--train-per-class", type=int, default=40)
    export_dataset.add_argument("--validation-per-class", type=int, default=10)
    export_dataset.add_argument("--test-per-class", type=int, default=10)
    export_dataset.add_argument("--seed-start", type=int, default=10_000)
    export_dataset.add_argument("--width", type=int, default=640)
    export_dataset.add_argument("--height", type=int, default=480)

    export_rev = sub.add_parser(
        "export-revision-pilot",
        help="Export ECO-conditioned paired Rev-A/Rev-B synthetic pilot dataset",
    )
    export_rev.add_argument("--output", type=Path, required=True)
    export_rev.add_argument("--train-samples", type=int, default=120)
    export_rev.add_argument("--validation-samples", type=int, default=40)
    export_rev.add_argument("--test-samples", type=int, default=40)
    export_rev.add_argument("--seed-start", type=int, default=500_000)
    export_rev.add_argument("--width", type=int, default=640)
    export_rev.add_argument("--height", type=int, default=480)
    export_rev.add_argument("--summary-output", type=Path, default=None)

    rev_fig = sub.add_parser(
        "revision-figure",
        help="Render 7-row contact sheet of ECO revision hard-case categories",
    )
    rev_fig.add_argument("--output", type=Path, required=True)
    rev_fig.add_argument("--seed-start", type=int, default=700_000)

    bench_rev = sub.add_parser(
        "benchmark-revision-pilot",
        help="Run Phase B baselines and ECO-conditioned verifier on an exported revision pilot",
    )
    bench_rev.add_argument("--root", type=Path, required=True)
    bench_rev.add_argument("--bootstrap-resamples", type=int, default=1000)
    bench_rev.add_argument("--seed", type=int, default=42)
    bench_rev.add_argument("--no-stress-test", action="store_true")
    bench_rev.add_argument("--output", type=Path, default=None)

    bench_rev_c = sub.add_parser(
        "benchmark-revision-phase-c",
        help="Run Phase C registration + feature-space ECO verifiers across perturbation severities",
    )
    bench_rev_c.add_argument("--root", type=Path, required=True)
    bench_rev_c.add_argument("--dinov2-model", type=Path, default=None)
    bench_rev_c.add_argument("--no-siamese-cnn", action="store_true")
    bench_rev_c.add_argument("--bootstrap-resamples", type=int, default=1000)
    bench_rev_c.add_argument("--seed", type=int, default=42)
    bench_rev_c.add_argument("--output", type=Path, default=None)

    bench_rev_e = sub.add_parser(
        "benchmark-revision-phase-e",
        help="Run Phase E Patch-NCC outside head, NL-ECO parser, uncertainty abstention & optional 1k scale-up",
    )
    bench_rev_e.add_argument("--root", type=Path, default=None)
    bench_rev_e.add_argument("--scale-1k", action="store_true")
    bench_rev_e.add_argument("--bootstrap-resamples", type=int, default=1000)
    bench_rev_e.add_argument("--seed", type=int, default=42)
    bench_rev_e.add_argument("--output", type=Path, default=None)

    validate = sub.add_parser("validate-dataset", help="Validate a real PCB dataset")
    validate.add_argument("--root", type=Path, required=True)
    validate.add_argument("--output", type=Path, default=None)

    models = sub.add_parser("benchmark-models", help="Compare normal-only baselines")
    models.add_argument("--train-normal", type=int, default=12)
    models.add_argument("--test-per-class", type=int, default=8)
    models.add_argument("--seed-start", type=int, default=30_000)
    models.add_argument("--width", type=int, default=320)
    models.add_argument("--height", type=int, default=240)
    models.add_argument("--output", type=Path, default=None)

    deeppcb = sub.add_parser("benchmark-deeppcb", help="Benchmark on a local DeepPCB copy")
    deeppcb.add_argument("--root", type=Path, required=True,
                         help="DeepPCB repository root or PCBData directory")
    deeppcb.add_argument("--split", choices=["train", "trainval", "test", "all"], default="test")
    deeppcb.add_argument("--limit", type=int, default=None)
    deeppcb.add_argument("--threshold", type=float, default=0.18)
    deeppcb.add_argument("--no-align", action="store_true")
    deeppcb.add_argument("--box-method", choices=["peak", "connected"], default="peak")
    deeppcb.add_argument("--peak-threshold", type=float, default=0.95)
    deeppcb.add_argument("--box-size", type=int, default=48)
    deeppcb.add_argument("--suppression-radius", type=int, default=48)
    deeppcb.add_argument("--max-boxes", type=int, default=20)
    deeppcb.add_argument("--output", type=Path, default=None)

    peak_sweep = sub.add_parser(
        "sweep-deeppcb-peaks", help="Sweep DeepPCB peak-box parameters on group-split validation"
    )
    peak_sweep.add_argument("--root", type=Path, required=True)
    peak_sweep.add_argument("--limit", type=int, default=None)
    peak_sweep.add_argument("--threshold", type=float, default=0.18)
    peak_sweep.add_argument("--no-align", action="store_true")
    peak_sweep.add_argument("--output", type=Path, default=None)

    train_classifier = sub.add_parser(
        "train-deeppcb-classifier", help="Train defect/false-positive classifier"
    )
    train_classifier.add_argument("--root", type=Path, required=True)
    train_classifier.add_argument("--output", type=Path, required=True)
    train_classifier.add_argument("--epochs", type=int, default=600)
    train_classifier.add_argument("--report-output", type=Path, default=None)

    classifier_benchmark = sub.add_parser(
        "benchmark-deeppcb-classifier", help="Benchmark classifier-filtered DeepPCB boxes"
    )
    classifier_benchmark.add_argument("--root", type=Path, required=True)
    classifier_benchmark.add_argument("--model", type=Path, required=True)
    classifier_benchmark.add_argument(
        "--split", choices=["train", "trainval", "test", "all"], default="test"
    )
    classifier_benchmark.add_argument("--limit", type=int, default=None)
    classifier_benchmark.add_argument(
        "--keep-threshold", type=float, default=None,
        help="Optional override; defaults to keep_threshold stored in the .npz model",
    )
    classifier_benchmark.add_argument(
        "--export-predictions", type=Path, default=None,
        help="Optional directory to export x1,y1,x2,y2,confidence,type predictions + submit.zip",
    )
    classifier_benchmark.add_argument("--output", type=Path, default=None)

    train_cnn = sub.add_parser(
        "train-deeppcb-cnn", help="Train Two-Stream Siamese CNN (classification + box refinement)"
    )
    train_cnn.add_argument("--root", type=Path, required=True)
    train_cnn.add_argument("--output", type=Path, required=True)
    train_cnn.add_argument("--epochs", type=int, default=25)
    train_cnn.add_argument("--batch-size", type=int, default=128)
    train_cnn.add_argument("--lr", type=float, default=1e-3)
    train_cnn.add_argument("--seed", type=int, default=42)
    train_cnn.add_argument("--crop-cache", type=Path, default=None)
    train_cnn.add_argument("--report-output", type=Path, default=None)

    cnn_benchmark = sub.add_parser(
        "benchmark-deeppcb-cnn", help="Benchmark Two-Stream Siamese CNN on DeepPCB"
    )
    cnn_benchmark.add_argument("--root", type=Path, required=True)
    cnn_benchmark.add_argument("--model", type=Path, required=True)
    cnn_benchmark.add_argument(
        "--split", choices=["train", "trainval", "test", "all"], default="test"
    )
    cnn_benchmark.add_argument("--limit", type=int, default=None)
    cnn_benchmark.add_argument("--keep-threshold", type=float, default=None)
    cnn_benchmark.add_argument("--no-refine", action="store_true")
    cnn_benchmark.add_argument("--export-predictions", type=Path, default=None)
    cnn_benchmark.add_argument("--output", type=Path, default=None)

    visa = sub.add_parser(
        "inspect-visa", help="Summarise a local VisA PCB dataset copy"
    )
    visa.add_argument("--root", type=Path, required=True)
    visa.add_argument("--output", type=Path, default=None)

    visa_benchmark = sub.add_parser(
        "benchmark-visa", help="Benchmark DINOv2 kNN patch memory on VisA PCB categories"
    )
    visa_benchmark.add_argument("--root", type=Path, required=True)
    visa_benchmark.add_argument("--model", type=Path, required=True)
    visa_benchmark.add_argument(
        "--train-limit", type=int, default=None,
        help="Optional cap on training normals per category (default: all official training normals)",
    )
    visa_benchmark.add_argument("--test-limit", type=int, default=None)
    visa_benchmark.add_argument("--tiles", type=int, default=2)
    visa_benchmark.add_argument("--memory-size", type=int, default=4096)
    visa_benchmark.add_argument("--coreset", choices=["random", "greedy"], default="random")
    visa_benchmark.add_argument("--local-aggregate", action="store_true")
    visa_benchmark.add_argument("--seeds", type=int, nargs="+", default=[7])
    visa_benchmark.add_argument("--pixel-size", type=int, default=128)
    visa_benchmark.add_argument("--categories", nargs="+", default=None)
    visa_benchmark.add_argument("--checkpoint-dir", type=Path, default=None)
    visa_benchmark.add_argument("--output", type=Path, default=None)

    visa_ablation = sub.add_parser(
        "ablate-visa", help="Run 3-seed VisA ablation over tiling, greedy coreset, and local aggregation"
    )
    visa_ablation.add_argument("--root", type=Path, required=True)
    visa_ablation.add_argument("--model", type=Path, required=True)
    visa_ablation.add_argument("--train-limit", type=int, default=100)
    visa_ablation.add_argument("--memory-size", type=int, default=2048)
    visa_ablation.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    visa_ablation.add_argument("--categories", nargs="+", default=None)
    visa_ablation.add_argument("--output", type=Path, default=None)

    download_dino = sub.add_parser(
        "download-dinov2", help="Download Apache-2.0 DINOv2 ViT-S/14 ONNX weights"
    )
    download_dino.add_argument("--output", type=Path, required=True)

    dino_benchmark = sub.add_parser(
        "benchmark-dino-patchcore",
        help="Benchmark DINOv2 template feature difference (or global kNN) on DeepPCB",
    )
    dino_benchmark.add_argument("--root", type=Path, required=True)
    dino_benchmark.add_argument("--model", type=Path, required=True)
    dino_benchmark.add_argument("--train-limit", type=int, default=200)
    dino_benchmark.add_argument("--validation-limit", type=int, default=100)
    dino_benchmark.add_argument("--test-limit", type=int, default=None)
    dino_benchmark.add_argument("--max-memory", type=int, default=4096)
    dino_benchmark.add_argument("--tiles", type=int, default=2)
    dino_benchmark.add_argument(
        "--mode", choices=["template", "global"], default="template"
    )
    dino_benchmark.add_argument("--output", type=Path, default=None)

    robustness = sub.add_parser("robustness", help="Benchmark camera perturbations")
    robustness.add_argument("--samples-per-defect", type=int, default=6)
    robustness.add_argument("--seed-start", type=int, default=40_000)
    robustness.add_argument("--output", type=Path, default=None)

    gallery = sub.add_parser("failure-gallery", help="Create worst-case contact sheet")
    gallery.add_argument("--output", type=Path, required=True)
    gallery.add_argument("--samples-per-defect", type=int, default=8)

    latency = sub.add_parser("latency", help="Measure latency on this device")
    latency.add_argument("--repeats", type=int, default=30)
    latency.add_argument("--output", type=Path, default=None)

    dashboard = sub.add_parser("dashboard", help="Generate HTML dashboard")
    dashboard.add_argument("--output", type=Path, required=True)
    dashboard.add_argument("--model-benchmark", type=Path, default=None)
    dashboard.add_argument("--robustness", type=Path, default=None)
    dashboard.add_argument("--overlay", type=Path, default=None)
    dashboard.add_argument("--failure-gallery", type=Path, default=None)

    onnx = sub.add_parser("export-onnx", help="Export reference detector to ONNX")
    onnx.add_argument("--output", type=Path, required=True)

    serve = sub.add_parser("serve", help="Run the browser-based web inspector")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reference", type=Path, default=None,
                       help="Optional configured normal-reference image")
    return parser


def _latency_report(repeats: int) -> dict[str, object]:
    reference = generate_pcb(seed=777, width=320, height=240)
    defective = generate_pcb(seed=777, width=320, height=240, defect="scratch")
    train = [generate_pcb(seed=800 + i, width=320, height=240).image for i in range(8)]
    functions = {
        "reference_difference": lambda: inspect_against_reference(defective.image, reference.image)
    }
    for name, model in build_baselines().items():
        model.fit(train)
        functions[name] = (lambda fitted: lambda: fitted.inspect(defective.image))(model)
    return benchmark_latency(functions, repeats=repeats)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate":
        sample = generate_pcb(seed=args.seed, width=args.width, height=args.height, defect=args.defect)
        _save_image(sample.image, args.output)
        if args.mask is not None:
            _save_image(sample.mask, args.mask)
        print(json.dumps({"output": str(args.output), "mask": str(args.mask) if args.mask else None,
                          "defect_type": sample.defect_type, "seed": sample.seed, **sample.metadata}, indent=2))
        return 0

    if args.command == "inspect":
        image = _load_image(args.image)
        if args.reference is not None:
            result = inspect_against_reference(image, _load_image(args.reference), threshold=args.threshold)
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
        report = evaluate_synthetic(args.samples_per_defect, args.seed_start, args.threshold)
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "export-dataset":
        report = export_synthetic_dataset(
            args.output,
            samples_per_class={"train": args.train_per_class,
                               "validation": args.validation_per_class,
                               "test": args.test_per_class},
            seed_start=args.seed_start, width=args.width, height=args.height,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "export-revision-pilot":
        report = export_revision_dataset(
            args.output,
            split_counts={
                "train": args.train_samples,
                "validation": args.validation_samples,
                "test": args.test_samples,
            },
            seed_start=args.seed_start,
            width=args.width,
            height=args.height,
        )
        if args.summary_output:
            _save_json(report, args.summary_output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "revision-figure":
        print(
            json.dumps(
                create_revision_sample_figure(args.output, seed_start=args.seed_start),
                indent=2,
            )
        )
        return 0

    if args.command == "benchmark-revision-pilot":
        report = run_revision_phase_b_from_dir(
            args.root,
            n_bootstrap=args.bootstrap_resamples,
            include_stress_test=not args.no_stress_test,
            seed=args.seed,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "benchmark-revision-phase-c":
        report = run_revision_phase_c_from_dir(
            args.root,
            dinov2_model_path=args.dinov2_model,
            include_siamese_cnn=not args.no_siamese_cnn,
            n_bootstrap=args.bootstrap_resamples,
            seed=args.seed,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "benchmark-revision-phase-e":
        if args.scale_1k:
            report = run_revision_phase_e_scale_1k(
                n_bootstrap=args.bootstrap_resamples,
                seed=args.seed,
            )
        else:
            if args.root is None:
                raise SystemExit("Provide --root <exported-pilot-dir> or pass --scale-1k")
            report = run_revision_phase_e_from_dir(
                args.root,
                n_bootstrap=args.bootstrap_resamples,
                seed=args.seed,
            )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "validate-dataset":
        report = validate_real_dataset(args.root)
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 2

    if args.command == "benchmark-models":
        report = benchmark_models(args.train_normal, args.test_per_class, args.seed_start,
                                  args.width, args.height)
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "benchmark-deeppcb":
        report = benchmark_deeppcb(
            args.root,
            split=args.split,
            limit=args.limit,
            threshold=args.threshold,
            align=not args.no_align,
            box_method=args.box_method,
            peak_threshold=args.peak_threshold,
            box_size=args.box_size,
            suppression_radius=args.suppression_radius,
            max_boxes=args.max_boxes,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "sweep-deeppcb-peaks":
        report = sweep_deeppcb_peak_parameters(
            args.root,
            limit=args.limit,
            threshold=args.threshold,
            align=not args.no_align,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "train-deeppcb-classifier":
        report = train_deeppcb_classifier(
            args.root, args.output, epochs=args.epochs
        )
        if args.report_output:
            _save_json(report, args.report_output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "benchmark-deeppcb-classifier":
        report = benchmark_deeppcb_classifier(
            args.root,
            args.model,
            split=args.split,
            limit=args.limit,
            keep_threshold=args.keep_threshold,
            export_predictions_dir=args.export_predictions,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "train-deeppcb-cnn":
        report = train_deeppcb_cnn(
            args.root,
            args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            crop_cache=args.crop_cache,
        )
        if args.report_output:
            _save_json(report, args.report_output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "benchmark-deeppcb-cnn":
        report = benchmark_deeppcb_cnn(
            args.root,
            args.model,
            split=args.split,
            limit=args.limit,
            keep_threshold=args.keep_threshold,
            refine_boxes=not args.no_refine,
            export_predictions_dir=args.export_predictions,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "inspect-visa":
        visa_summary = summarise_visa(args.root)
        if args.output:
            _save_json(visa_summary, args.output)
        print(json.dumps(visa_summary, indent=2))
        return 0

    if args.command == "benchmark-visa":
        import sys

        from .visa import PCB_CATEGORIES

        visa_result = benchmark_visa_dino(
            args.root,
            args.model,
            train_limit=args.train_limit,
            test_limit=args.test_limit,
            tiles=args.tiles,
            memory_size=args.memory_size,
            coreset_method=args.coreset,
            local_aggregate=args.local_aggregate,
            seeds=args.seeds,
            pixel_size=args.pixel_size,
            categories=tuple(args.categories) if args.categories else PCB_CATEGORIES,
            checkpoint_dir=args.checkpoint_dir,
            progress=lambda msg: print(f"[visa] {msg}", file=sys.stderr, flush=True),
        )
        if args.output:
            _save_json(visa_result, args.output)
        print(json.dumps(visa_result, indent=2))
        return 0

    if args.command == "ablate-visa":
        import sys

        from .visa import PCB_CATEGORIES

        ablation = ablate_visa_dino(
            args.root,
            args.model,
            train_limit=args.train_limit,
            memory_size=args.memory_size,
            seeds=args.seeds,
            categories=tuple(args.categories) if args.categories else PCB_CATEGORIES,
            progress=lambda msg: print(f"[visa-ablation] {msg}", file=sys.stderr, flush=True),
        )
        if args.output:
            _save_json(ablation, args.output)
        print(json.dumps(ablation, indent=2))
        return 0

    if args.command == "download-dinov2":
        path = download_dinov2_onnx(args.output)
        print(json.dumps({"model": str(path), "licence": "Apache-2.0"}, indent=2))
        return 0

    if args.command == "benchmark-dino-patchcore":
        report = benchmark_dino_patchcore_deeppcb(
            args.root,
            args.model,
            train_limit=args.train_limit,
            validation_limit=args.validation_limit,
            test_limit=args.test_limit,
            max_memory=args.max_memory,
            tiles=args.tiles,
            mode=args.mode,
        )
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "robustness":
        report = robustness_benchmark(args.samples_per_defect, args.seed_start)
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "failure-gallery":
        print(json.dumps(create_failure_gallery(args.output, args.samples_per_defect), indent=2))
        return 0

    if args.command == "latency":
        report = _latency_report(args.repeats)
        if args.output:
            _save_json(report, args.output)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "dashboard":
        output = generate_dashboard(
            args.output,
            model_benchmark=load_json(args.model_benchmark),
            robustness=load_json(args.robustness),
            overlay_path=args.overlay,
            failure_gallery_path=args.failure_gallery,
        )
        print(json.dumps({"dashboard": str(output)}, indent=2))
        return 0

    if args.command == "export-onnx":
        print(json.dumps({"onnx_model": str(export_reference_detector_onnx(args.output))}, indent=2))
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError as exc:
            raise SystemExit(
                "Install web dependencies with: pip install 'pcb-defect-inspector[api]'"
            ) from exc
        from .api import create_app

        print(f"PCB Defect Inspector web test: http://{args.host}:{args.port}/")
        uvicorn.run(create_app(args.reference), host=args.host, port=args.port)
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
