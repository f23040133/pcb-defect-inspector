import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.dino_patchcore import (
    DEFAULT_MODEL_URL,
    TEMPLATE_METHOD_NAME,
    DinoPatchCore,
    DinoV2OnnxExtractor,
    benchmark_dino_patchcore_deeppcb,
)


@dataclass
class _FakeFeatureMap:
    values: np.ndarray
    patch_size: int = 8
    image_shape: tuple[int, int] = (32, 32)


class _TinyExtractor:
    def __init__(self, grid: int = 4) -> None:
        self.grid = grid

    def extract(self, image: np.ndarray) -> _FakeFeatureMap:
        h, w = image.shape[:2]
        cell_h, cell_w = max(1, h // self.grid), max(1, w // self.grid)
        tokens = np.zeros((self.grid, self.grid, 4), dtype=np.float32)
        for gy in range(self.grid):
            for gx in range(self.grid):
                patch = image[gy * cell_h : (gy + 1) * cell_h, gx * cell_w : (gx + 1) * cell_w]
                tokens[gy, gx, :3] = patch.mean(axis=(0, 1)) / 255.0
                tokens[gy, gx, 3] = 1.0
        return _FakeFeatureMap(values=tokens, patch_size=cell_h, image_shape=(h, w))


class DinoPatchCoreTests(unittest.TestCase):
    def test_default_model_is_dinov2_onnx(self):
        self.assertIn("dinov2-small", DEFAULT_MODEL_URL)
        self.assertTrue(DEFAULT_MODEL_URL.endswith("model_quantized.onnx"))

    def test_missing_model_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            DinoV2OnnxExtractor(Path("/tmp/does-not-exist-dinov2.onnx"))

    def test_template_mode_reports_honest_name_and_no_memory_bank_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "PCBData" / "group00001"
            (group / "00001").mkdir(parents=True)
            (group / "00001_not").mkdir(parents=True)

            template = np.zeros((64, 64, 3), dtype=np.uint8)
            defective = template.copy()
            defective[16:32, 16:32, 0] = 255

            # Create enough samples so the hash split has at least one validation sample.
            trainval_lines = []
            for idx in range(10):
                stem = f"00001{idx:03d}"
                Image.fromarray(template).save(group / "00001" / f"{stem}_temp.jpg")
                Image.fromarray(defective).save(group / "00001" / f"{stem}_test.jpg")
                (group / "00001_not" / f"{stem}.txt").write_text(
                    "16 16 32 32 1\n", encoding="utf-8"
                )
                trainval_lines.append(
                    f"group00001/00001/{stem}.jpg group00001/00001_not/{stem}.txt\n"
                )
            (root / "PCBData" / "trainval.txt").write_text(
                "".join(trainval_lines), encoding="utf-8"
            )
            (root / "PCBData" / "test.txt").write_text(trainval_lines[0], encoding="utf-8")

            inspector = DinoPatchCore(extractor=_TinyExtractor(grid=4))
            heat = inspector.template_heatmap(defective, template)
            self.assertEqual(heat.shape, (64, 64))
            self.assertEqual(inspector.last_reference_tokens, 16)

            report = benchmark_dino_patchcore_deeppcb(
                root,
                tiles=2,
                mode="template",
                extractor=_TinyExtractor(grid=4),
            )
            self.assertEqual(report["method"], TEMPLATE_METHOD_NAME)
            self.assertIsNone(report["memory_bank_size"])
            self.assertEqual(report["reference_tokens_per_image"], 16)
            self.assertEqual(report["supervision"], "template")


if __name__ == "__main__":
    unittest.main()
