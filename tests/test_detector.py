import unittest

from pcb_defect_inspector.detector import inspect_against_reference
from pcb_defect_inspector.evaluation import evaluate_synthetic
from pcb_defect_inspector.synthetic import generate_pcb
from pcb_defect_inspector.visualize import create_overlay


class DetectorTests(unittest.TestCase):
    def test_identical_reference_is_normal(self) -> None:
        reference = generate_pcb(seed=23)
        result = inspect_against_reference(reference.image, reference.image)
        self.assertEqual(result.verdict, "normal")
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.boxes, [])

    def test_scratch_is_detected_and_localized(self) -> None:
        reference = generate_pcb(seed=29)
        defective = generate_pcb(seed=29, defect="scratch")
        result = inspect_against_reference(defective.image, reference.image)
        self.assertEqual(result.verdict, "defect")
        self.assertGreater(result.score, result.threshold)
        self.assertTrue(result.boxes)

    def test_overlay_preserves_shape(self) -> None:
        reference = generate_pcb(seed=31)
        defective = generate_pcb(seed=31, defect="burn_mark")
        result = inspect_against_reference(defective.image, reference.image)
        overlay = create_overlay(defective.image, result)
        self.assertEqual(overlay.shape, defective.image.shape)

    def test_shape_mismatch_is_rejected(self) -> None:
        reference = generate_pcb(seed=37)
        smaller = generate_pcb(seed=37, width=320, height=240)
        with self.assertRaises(ValueError):
            inspect_against_reference(smaller.image, reference.image)

    def test_small_synthetic_evaluation_runs(self) -> None:
        report = evaluate_synthetic(samples_per_defect=2, seed_start=500)
        self.assertEqual(report["defective_boards"], 8)
        self.assertEqual(report["normal_false_positives"], 0)
        self.assertGreaterEqual(report["defect_detection_rate"], 0.75)


if __name__ == "__main__":
    unittest.main()
