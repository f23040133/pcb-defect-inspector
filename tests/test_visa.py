import csv
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.visa import (
    LAYOUT_ORIGINAL,
    METHOD_NAME,
    benchmark_visa_dino,
    discover_visa_samples,
    load_mask,
    load_official_split,
    summarise_visa,
)


@dataclass
class _FakeFeatureMap:
    values: np.ndarray


class _MeanChannelExtractor:
    """Tiny deterministic extractor: encodes each 4x4 grid cell's RGB mean as a 4-D token."""

    def __init__(self, grid: int = 4) -> None:
        self.grid = grid

    def extract(self, image: np.ndarray) -> _FakeFeatureMap:
        h, w = image.shape[:2]
        cell_h = max(1, h // self.grid)
        cell_w = max(1, w // self.grid)
        tokens = np.zeros((self.grid, self.grid, 4), dtype=np.float32)
        for gy in range(self.grid):
            for gx in range(self.grid):
                patch = image[gy * cell_h : (gy + 1) * cell_h, gx * cell_w : (gx + 1) * cell_w]
                mean_rgb = patch.mean(axis=(0, 1)) / 255.0
                # Put a constant bias in channel 3 so normal (zero RGB) tokens have unit norm.
                tokens[gy, gx, :3] = mean_rgb
                tokens[gy, gx, 3] = 1.0
        return _FakeFeatureMap(values=tokens)


def _save_rgb(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


class VisATests(unittest.TestCase):
    def test_one_class_layout_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in [
                "pcb1/train/good/000.jpg",
                "pcb1/test/good/001.jpg",
                "pcb1/test/bad/002.jpg",
                "pcb1/ground_truth/bad/002.png",
            ]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            samples = discover_visa_samples(root)
            self.assertEqual(len(samples), 3)
            anomaly = [s for s in samples if s.label == "anomaly"][0]
            self.assertIsNotNone(anomaly.mask)
            summary = summarise_visa(root)
            self.assertEqual(summary["categories"]["pcb1"]["test_anomaly"], 1)
            self.assertEqual(summary["licence"], "CC BY 4.0")

    def test_original_layout_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in [
                "pcb2/Data/Images/Normal/000.JPG",
                "pcb2/Data/Images/Anomaly/001.JPG",
                "pcb2/Data/Masks/Anomaly/001.png",
            ]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            samples = discover_visa_samples(root)
            self.assertEqual(len(samples), 2)
            self.assertTrue(all(s.split == "unsplit" for s in samples))

    def test_official_split_keys_by_relative_path_and_rejects_unmapped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Same filename 000.JPG in both Normal and Anomaly — must not collide.
            for rel in [
                "pcb1/Data/Images/Normal/000.JPG",
                "pcb1/Data/Images/Normal/001.JPG",
                "pcb1/Data/Images/Anomaly/000.JPG",
                "pcb1/Data/Masks/Anomaly/000.png",
            ]:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            csv_path = root / "split_csv" / "1cls.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["object", "split", "label", "image", "mask"])
                writer.writerow(["pcb1", "train", "normal", "pcb1/Data/Images/Normal/000.JPG", ""])
                writer.writerow(["pcb1", "test", "normal", "pcb1/Data/Images/Normal/001.JPG", ""])
                writer.writerow([
                    "pcb1", "test", "anomaly",
                    "pcb1/Data/Images/Anomaly/000.JPG",
                    "pcb1/Data/Masks/Anomaly/000.png",
                ])

            samples = load_official_split(root, categories=("pcb1",))
            self.assertEqual(len(samples), 3)
            self.assertEqual(
                {(s.split, s.label, s.image.name) for s in samples},
                {
                    ("train", "normal", "000.JPG"),
                    ("test", "normal", "001.JPG"),
                    ("test", "anomaly", "000.JPG"),
                },
            )

            # Adding an unmapped image on disk must fail loudly.
            extra = root / "pcb1/Data/Images/Normal/999.JPG"
            extra.write_bytes(b"x")
            with self.assertRaises(ValueError):
                load_official_split(root, categories=("pcb1",))

    def test_load_mask_uses_nearest_without_dilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            mask_path = Path(tmp) / "mask.png"
            # 16x16 mask with a crisp 8x8 quadrant (25% positive).
            raw = np.zeros((16, 16), dtype=bool)
            raw[:8, :8] = True
            _save_mask(mask_path, raw)
            resized = load_mask(mask_path, size=32)
            self.assertEqual(resized.shape, (32, 32))
            self.assertEqual(int(resized.sum()), 16 * 16)
            self.assertFalse(resized[16, 16])

            zeros = load_mask(None, size=16)
            self.assertEqual(zeros.shape, (16, 16))
            self.assertFalse(zeros.any())

    def test_benchmark_includes_normal_test_images_in_pixel_metrics(self):
        def _build_fixture(root: Path, normal_has_false_positive: bool) -> None:
            blank = np.zeros((32, 32, 3), dtype=np.uint8)
            anomaly = blank.copy()
            anomaly[:8, :8, 0] = 255  # bright red defect in top-left cell
            mask = np.zeros((32, 32), dtype=bool)
            mask[:8, :8] = True

            normal_test = blank.copy()
            if normal_has_false_positive:
                normal_test[16:, 16:, 1] = 255  # big green false-positive blob on normal image

            _save_rgb(root / "pcb1/Data/Images/Normal/000.png", blank)
            _save_rgb(root / "pcb1/Data/Images/Normal/001.png", normal_test)
            _save_rgb(root / "pcb1/Data/Images/Anomaly/000.png", anomaly)
            _save_mask(root / "pcb1/Data/Masks/Anomaly/000.png", mask)

            csv_path = root / "split_csv" / "1cls.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["object", "split", "label", "image", "mask"])
                writer.writerow(["pcb1", "train", "normal", "pcb1/Data/Images/Normal/000.png", ""])
                writer.writerow(["pcb1", "test", "normal", "pcb1/Data/Images/Normal/001.png", ""])
                writer.writerow([
                    "pcb1", "test", "anomaly",
                    "pcb1/Data/Images/Anomaly/000.png",
                    "pcb1/Data/Masks/Anomaly/000.png",
                ])

        with tempfile.TemporaryDirectory() as clean_tmp, tempfile.TemporaryDirectory() as fp_tmp:
            _build_fixture(Path(clean_tmp), normal_has_false_positive=False)
            _build_fixture(Path(fp_tmp), normal_has_false_positive=True)

            extractor = _MeanChannelExtractor(grid=4)
            clean = benchmark_visa_dino(
                Path(clean_tmp),
                categories=("pcb1",),
                extractor=extractor,
                seeds=(7, 11),
                pixel_size=32,
                top_k=2,
            )
            noisy = benchmark_visa_dino(
                Path(fp_tmp),
                categories=("pcb1",),
                extractor=extractor,
                seeds=(7, 11),
                pixel_size=32,
                top_k=2,
            )

            self.assertEqual(clean["method"], METHOD_NAME)
            self.assertEqual(clean["dataset_layout"]["layout"], LAYOUT_ORIGINAL)
            self.assertEqual(clean["categories"]["pcb1"]["pixel_metric_images"], 2)
            self.assertEqual(clean["categories"]["pcb1"]["test_images"], 2)
            self.assertEqual(set(clean["categories"]["pcb1"]["per_seed"].keys()), {"7", "11"})
            # False positives on the normal test image must lower pixel AUROC and AUPRO.
            self.assertGreater(
                clean["categories"]["pcb1"]["pixel_auroc"]["mean"],
                noisy["categories"]["pcb1"]["pixel_auroc"]["mean"],
            )
            self.assertGreater(
                clean["categories"]["pcb1"]["aupro"]["mean"],
                noisy["categories"]["pcb1"]["aupro"]["mean"],
            )

    def test_greedy_kcenter_coreset_covers_distant_clusters(self):
        from pcb_defect_inspector.visa import greedy_kcenter_coreset

        # 50 tokens near [1, 0, 0] and 1 outlier token at [0, 1, 0].
        cluster = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (50, 1))
        outlier = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
        tokens = np.vstack([cluster, outlier])
        coreset = greedy_kcenter_coreset(tokens, size=2, rng=np.random.default_rng(7))
        self.assertEqual(coreset.shape, (2, 3))
        # Greedy k-centre must select the distant outlier in 2 picks.
        self.assertTrue(any(np.allclose(row, outlier[0]) for row in coreset))


if __name__ == "__main__":
    unittest.main()
