import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcb_defect_inspector.detector import inspect_against_reference
from pcb_defect_inspector.onnx_export import export_reference_detector_onnx
from pcb_defect_inspector.synthetic import generate_pcb

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


@unittest.skipIf(ort is None, "onnxruntime not installed")
class OnnxExportParityTests(unittest.TestCase):
    def _run_parity(self, image: np.ndarray, reference: np.ndarray) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = export_reference_detector_onnx(Path(tmp) / "ref.onnx")
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            img_nchw = (image.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            ref_nchw = (reference.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            onnx_heat, onnx_score = session.run(
                None, {"image": img_nchw, "reference": ref_nchw}
            )

        py_result = inspect_against_reference(image, reference)
        np.testing.assert_allclose(onnx_heat[0, 0], py_result.heatmap, atol=1e-4)
        self.assertAlmostEqual(float(onnx_score[0]), float(py_result.score), delta=1e-4)

    def test_onnx_matches_python_detector_with_5x5_blur(self):
        ref = generate_pcb(seed=11, width=240, height=180)
        defective = generate_pcb(seed=11, width=240, height=180, defect="scratch")
        self._run_parity(defective.image, ref.image)

    def test_onnx_handles_tiny_images_below_256_pixels(self):
        rng = np.random.default_rng(7)
        ref = rng.integers(0, 255, size=(10, 12, 3), dtype=np.uint8)
        defective = ref.copy()
        defective[3:6, 4:7, 0] = 255
        self._run_parity(defective, ref)


if __name__ == "__main__":
    unittest.main()
