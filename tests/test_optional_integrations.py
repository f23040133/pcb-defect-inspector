import importlib.util
import tempfile
import unittest
from pathlib import Path

from pcb_defect_inspector.api import create_app
from pcb_defect_inspector.onnx_export import export_reference_detector_onnx


class OptionalIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "FastAPI not installed")
    def test_fastapi_health_route_exists(self):
        app = create_app()
        routes = {route.path for route in app.routes}
        self.assertIn("/", routes)
        self.assertIn("/health", routes)
        self.assertIn("/inspect", routes)
        self.assertIn("/api/inspect", routes)
        self.assertIn("/api/demo", routes)

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "ONNX not installed")
    def test_onnx_export_creates_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = export_reference_detector_onnx(Path(tmp) / "detector.onnx")
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
