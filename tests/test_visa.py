import tempfile
import unittest
from pathlib import Path

from pcb_defect_inspector.visa import discover_visa_samples, summarise_visa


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


if __name__ == "__main__":
    unittest.main()
