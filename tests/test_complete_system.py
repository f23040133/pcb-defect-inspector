import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.alignment import align_to_reference, estimate_translation
from pcb_defect_inspector.benchmark import benchmark_latency, benchmark_models, robustness_benchmark
from pcb_defect_inspector.dashboard import generate_dashboard
from pcb_defect_inspector.dataset import export_synthetic_dataset, validate_real_dataset
from pcb_defect_inspector.features import FrozenViTFeatureExtractor, extract_patch_features
from pcb_defect_inspector.metrics import aupro, average_precision, roc_auc
from pcb_defect_inspector.models import build_baselines
from pcb_defect_inspector.synthetic import generate_pcb
from pcb_defect_inspector.transforms import AugmentationConfig, augment_pair, translate_pair


class CompleteSystemTests(unittest.TestCase):
    def test_metrics_are_correct_on_separable_scores(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertEqual(roc_auc(labels, scores), 1.0)
        self.assertEqual(average_precision(labels, scores), 1.0)
        heatmap = np.array([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32)
        mask = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        self.assertGreater(aupro([heatmap], [mask]), 0.9)

    def test_augmentation_and_alignment_recover_translation(self):
        sample = generate_pcb(seed=12, width=320, height=240, defect="scratch")
        shifted, shifted_mask = translate_pair(sample.image, sample.mask, 6, -4)
        dx, dy, response = estimate_translation(shifted, sample.image)
        self.assertEqual((dx, dy), (-6, 4))
        self.assertGreater(response, 0)
        aligned, info = align_to_reference(shifted, sample.image)
        self.assertEqual(aligned.shape, sample.image.shape)
        self.assertEqual(info["dx"], -6)
        augmented, augmented_mask = augment_pair(
            sample.image,
            sample.mask,
            AugmentationConfig(brightness=1.1, noise_std=2, rotation_degrees=1, perspective=0.02),
        )
        self.assertEqual(augmented.shape, sample.image.shape)
        self.assertEqual(augmented_mask.shape, sample.mask.shape)
        self.assertGreater(np.count_nonzero(shifted_mask), 0)

    def test_dataset_export_and_real_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            summary = export_synthetic_dataset(
                root,
                samples_per_class={"train": 1, "validation": 1, "test": 1},
                width=320,
                height=240,
            )
            self.assertEqual(summary["total_images"], 15)
            coco = json.loads((root / "train" / "annotations_coco.json").read_text())
            self.assertEqual(len(coco["images"]), 5)
            self.assertEqual(len(coco["annotations"]), 4)
            self.assertTrue((root / "manifest.csv").is_file())

            real = Path(tmp) / "real"
            (real / "images").mkdir(parents=True)
            (real / "masks").mkdir()
            sample = generate_pcb(seed=3, width=320, height=240)
            Image.fromarray(sample.image).save(real / "images" / "board1.png")
            Image.fromarray(sample.mask).save(real / "masks" / "board1.png")
            with (real / "metadata.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["file_name", "label", "board_id", "split", "consent"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "file_name": "board1.png",
                        "label": "normal",
                        "board_id": "board-1",
                        "split": "train",
                        "consent": "yes",
                    }
                )
            self.assertTrue(validate_real_dataset(real)["valid"])

    def test_normal_only_baselines_and_vit_adapter(self):
        train = [generate_pcb(seed=100 + i, width=320, height=240).image for i in range(6)]
        defective = generate_pcb(seed=200, width=320, height=240, defect="burn_mark").image
        for model in build_baselines().values():
            model.fit(train)
            result = model.inspect(defective)
            self.assertEqual(result.heatmap.shape, (240, 320))
            self.assertGreaterEqual(result.score, 0)

        features = extract_patch_features(train[0], patch_size=16)
        self.assertEqual(features.grid_shape, (15, 20))
        extractor = FrozenViTFeatureExtractor(
            lambda image: np.zeros((4, 4, 8), dtype=np.float32)
        )
        self.assertEqual(extractor.extract(train[0]).values.shape, (4, 4, 8))

    def test_benchmarks_dashboard_and_latency(self):
        models = benchmark_models(train_normal=4, test_per_class=2, width=320, height=240)
        self.assertEqual(set(models["models"]), {"patchcore_lite", "padim", "prototype_residual"})
        robustness = robustness_benchmark(samples_per_defect=1)
        self.assertIn("shift_6px_aligned", robustness["conditions"])
        latency = benchmark_latency({"noop": lambda: None}, warmup=1, repeats=3)
        self.assertIn("p95_ms", latency["results"]["noop"])
        with tempfile.TemporaryDirectory() as tmp:
            output = generate_dashboard(Path(tmp) / "index.html", models, robustness)
            text = output.read_text()
            self.assertIn("PCB Defect Inspector", text)
            self.assertIn("Digital-twin conveyor", text)


if __name__ == "__main__":
    unittest.main()
