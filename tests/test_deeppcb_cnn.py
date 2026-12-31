import tempfile
import unittest
from pathlib import Path

from pcb_defect_inspector.deeppcb_cnn import (
    apply_box_delta,
    benchmark_deeppcb_cnn,
    train_deeppcb_cnn,
)
from tests.test_deeppcb_e2e import _create_synthetic_deeppcb

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@unittest.skipIf(torch is None, "PyTorch not installed")
class DeepPCBSiameseCNNTests(unittest.TestCase):
    def test_apply_box_delta_identity_and_clamping(self):
        box = {"x_min": 10, "y_min": 10, "x_max": 57, "y_max": 57}
        same = apply_box_delta(box, [0.0, 0.0, 0.0, 0.0], (64, 64))
        self.assertEqual(same["x_min"], 10)
        self.assertEqual(same["x_max"], 57)

        clamped = apply_box_delta(box, [10.0, -10.0, 10.0, -10.0], (64, 64))
        self.assertGreaterEqual(clamped["x_min"], 0)
        self.assertLessEqual(clamped["x_max"], 63)
        self.assertLess(clamped["x_min"], clamped["x_max"])

    def test_train_and_benchmark_siamese_cnn_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DeepPCB"
            _create_synthetic_deeppcb(root)
            model_path = Path(tmp) / "siamese.pt"
            train_report = train_deeppcb_cnn(
                root, model_path, epochs=2, batch_size=8, keep_thresholds=(0.3, 0.5)
            )
            self.assertTrue(model_path.is_file())
            self.assertFalse(train_report["validation_includes_gt_crops"])
            self.assertEqual(len(train_report["epoch_logs"]), 2)
            self.assertEqual(
                set(train_report["train_groups"]) & set(train_report["validation_groups"]), set()
            )

            test_report = benchmark_deeppcb_cnn(root, model_path, split="test")
            self.assertEqual(test_report["keep_threshold_source"], "model_pt")
            self.assertIn("official_class_aware_eval", test_report)
            self.assertIn("bootstrap_95_ci", test_report["box_metrics"]["iou_0.33"])


if __name__ == "__main__":
    unittest.main()
