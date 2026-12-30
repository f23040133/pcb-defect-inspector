import unittest
from pathlib import Path

from pcb_defect_inspector.dino_patchcore import DEFAULT_MODEL_URL, DinoV2OnnxExtractor


class DinoPatchCoreTests(unittest.TestCase):
    def test_default_model_is_dinov2_onnx(self):
        self.assertIn("dinov2-small", DEFAULT_MODEL_URL)
        self.assertTrue(DEFAULT_MODEL_URL.endswith("model_quantized.onnx"))

    def test_missing_model_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            DinoV2OnnxExtractor(Path("/tmp/does-not-exist-dinov2.onnx"))


if __name__ == "__main__":
    unittest.main()
