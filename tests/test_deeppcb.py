import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.deeppcb import (
    benchmark_deeppcb,
    discover_deeppcb_samples,
    parse_deeppcb_annotation,
)


class DeepPCBTests(unittest.TestCase):
    def _make_fixture(self, root: Path) -> Path:
        data = root / "PCBData"
        group = data / "group00001"
        images = group / "00001"
        annotations = group / "00001_not"
        images.mkdir(parents=True)
        annotations.mkdir(parents=True)
        template = np.full((120, 160, 3), 240, dtype=np.uint8)
        tested = template.copy()
        tested[40:65, 60:95] = 20
        Image.fromarray(template).save(images / "00001000_temp.jpg")
        Image.fromarray(tested).save(images / "00001000_test.jpg")
        (annotations / "00001000.txt").write_text("60,40,94,64,2\n", encoding="utf-8")
        (data / "test.txt").write_text(
            "group00001/00001/00001000_test.jpg\n", encoding="utf-8"
        )
        return root

    def test_annotation_parser_accepts_comma_and_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boxes.txt"
            path.write_text("1,2,10,20,1\n30 40 50 60 6\n", encoding="utf-8")
            boxes = parse_deeppcb_annotation(path)
            self.assertEqual([box["class_name"] for box in boxes], ["open", "pin-hole"])

    def test_discovery_and_benchmark_on_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._make_fixture(Path(tmp))
            samples = discover_deeppcb_samples(root, split="test")
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].boxes[0]["class_name"], "short")
            report = benchmark_deeppcb(root, split="test", threshold=0.18)
            self.assertEqual(report["samples"], 1)
            self.assertEqual(report["image_detection_rate"], 1.0)
            self.assertEqual(report["box_metrics"]["iou_0.33"]["recall"], 1.0)
            self.assertIn("research-use", report["limitations"][0])


if __name__ == "__main__":
    unittest.main()
