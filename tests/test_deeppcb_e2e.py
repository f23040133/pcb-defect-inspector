import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.classifier import SoftmaxClassifier
from pcb_defect_inspector.deeppcb import benchmark_deeppcb, sweep_deeppcb_peak_parameters
from pcb_defect_inspector.deeppcb_classifier import (
    benchmark_deeppcb_classifier,
    train_deeppcb_classifier,
)
from pcb_defect_inspector.dino_patchcore import benchmark_dino_patchcore_deeppcb
from pcb_defect_inspector.features import PatchFeatures


class _TinyExtractor:
    def __init__(self, grid: int = 4) -> None:
        self.grid = grid

    def extract(self, image: np.ndarray) -> PatchFeatures:
        h, w = image.shape[:2]
        cell_h, cell_w = max(1, h // self.grid), max(1, w // self.grid)
        tokens = np.zeros((self.grid, self.grid, 4), dtype=np.float32)
        for gy in range(self.grid):
            for gx in range(self.grid):
                patch = image[gy * cell_h : (gy + 1) * cell_h, gx * cell_w : (gx + 1) * cell_w]
                tokens[gy, gx, :3] = patch.mean(axis=(0, 1)) / 255.0
                tokens[gy, gx, 3] = 1.0
        return PatchFeatures(values=tokens, patch_size=cell_h, image_shape=(h, w))


def _create_synthetic_deeppcb(root: Path) -> None:
    """Build a tiny 3-group DeepPCB fixture with trainval and test splits."""

    trainval_lines: list[str] = []
    test_lines: list[str] = []
    for g_idx, group_name in enumerate(("group00001", "group00002", "group00003"), start=1):
        sub = f"{g_idx:05d}"
        img_dir = root / "PCBData" / group_name / sub
        ann_dir = root / "PCBData" / group_name / f"{sub}_not"
        img_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            stem = f"{sub}{i:03d}"
            template = np.full((64, 64, 3), 20, dtype=np.uint8)
            template[8:56, 8:14] = 200
            defective = template.copy()
            # Bright defect patch matching class_id 1 or 2.
            x0, y0 = 24, 24
            defective[y0 : y0 + 16, x0 : x0 + 16] = 250
            Image.fromarray(template).save(img_dir / f"{stem}_temp.jpg")
            Image.fromarray(defective).save(img_dir / f"{stem}_test.jpg")
            cid = 1 if i % 2 == 0 else 2
            (ann_dir / f"{stem}.txt").write_text(
                f"{x0} {y0} {x0 + 16} {y0 + 16} {cid}\n", encoding="utf-8"
            )
            line = f"{group_name}/{sub}/{stem}.jpg {group_name}/{sub}_not/{stem}.txt\n"
            if i < 3:
                trainval_lines.append(line)
            else:
                test_lines.append(line)
    (root / "PCBData" / "trainval.txt").write_text("".join(trainval_lines), encoding="utf-8")
    (root / "PCBData" / "test.txt").write_text("".join(test_lines), encoding="utf-8")


class DeepPCBE2ETests(unittest.TestCase):
    def test_peak_sweep_classifier_train_benchmark_and_official_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DeepPCB"
            _create_synthetic_deeppcb(root)

            sweep = sweep_deeppcb_peak_parameters(
                root, peak_thresholds=(0.8, 0.95), box_sizes=(32, 48)
            )
            self.assertIn("selected", sweep)
            self.assertEqual(set(sweep["train_groups"]) & set(sweep["validation_groups"]), set())
            self.assertIn("provenance", sweep)

            ref_report = benchmark_deeppcb(root, split="test")
            self.assertIn("bootstrap_95_ci", ref_report["box_metrics"]["iou_0.33"])
            self.assertTrue(ref_report["group_overlap"]["all_test_groups_seen_in_trainval"])

            model_path = Path(tmp) / "clf.npz"
            train_report = train_deeppcb_classifier(
                root, model_path, epochs=40, keep_thresholds=(0.3, 0.5, 0.7)
            )
            self.assertFalse(train_report["validation_includes_gt_crops"])
            self.assertEqual(
                set(train_report["train_groups"]) & set(train_report["validation_groups"]), set()
            )
            self.assertEqual(len(train_report["validation_box_f1_sweep_iou_0.33"]), 3)
            loaded = SoftmaxClassifier.load(model_path)
            self.assertAlmostEqual(loaded.keep_threshold, train_report["selected_keep_threshold"])

            export_dir = Path(tmp) / "preds"
            test_report = benchmark_deeppcb_classifier(
                root, model_path, split="test", export_predictions_dir=export_dir
            )
            self.assertEqual(test_report["keep_threshold_source"], "model_npz")
            self.assertAlmostEqual(test_report["keep_threshold"], loaded.keep_threshold)
            self.assertIn("official_class_aware_eval", test_report)
            self.assertIn("bootstrap_95_ci", test_report["box_metrics"]["iou_0.33"])
            zip_path = export_dir / "submit.zip"
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path) as archive:
                self.assertEqual(len(archive.namelist()), 3)

            # Also exercise DINOv2 global mode end to end with fake extractor.
            dino_global = benchmark_dino_patchcore_deeppcb(
                root, tiles=1, mode="global", extractor=_TinyExtractor(grid=4)
            )
            self.assertIsNotNone(dino_global["memory_bank_size"])
            self.assertIn("bootstrap_95_ci", dino_global["box_metrics"]["iou_0.33"])


if __name__ == "__main__":
    unittest.main()
