import io
import unittest

import numpy as np
from PIL import Image

from pcb_defect_inspector.synthetic import generate_pcb
from pcb_defect_inspector.web import (
    decode_upload,
    demo_payload,
    inspect_payload,
    render_web_inspector,
)


def png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


class WebInspectorTests(unittest.TestCase):
    def test_web_page_has_upload_and_demo_controls(self):
        page = render_web_inspector("0.9.1")
        self.assertIn("Test PCB image", page)
        self.assertIn("Normal reference", page)
        self.assertIn("Run synthetic demo", page)
        self.assertIn("/api/inspect", page)

    def test_decode_upload_validates_and_reports_image(self):
        sample = generate_pcb(seed=12, width=320, height=240)
        array, info = decode_upload(png_bytes(sample.image), label="test image")
        self.assertEqual(array.shape, (240, 320, 3))
        self.assertEqual(info["format"], "PNG")
        self.assertFalse(info["resized"])
        with self.assertRaises(ValueError):
            decode_upload(b"not an image", label="test image")

    def test_inspect_payload_returns_visual_results(self):
        reference = generate_pcb(seed=42, width=320, height=240)
        defective = generate_pcb(seed=42, width=320, height=240, defect="scratch")
        payload = inspect_payload(defective.image, reference.image)
        self.assertEqual(payload["method"], "reference-difference")
        self.assertEqual(payload["verdict"], "defect")
        self.assertGreater(payload["box_count"], 0)
        self.assertTrue(payload["images"]["overlay"].startswith("data:image/png;base64,"))
        self.assertTrue(payload["images"]["heatmap"].startswith("data:image/png;base64,"))
        self.assertIn("latency_ms", payload)

    def test_demo_payload_is_labelled_synthetic(self):
        payload = demo_payload("burn_mark", seed=7)
        self.assertEqual(payload["demo"]["defect_type"], "burn_mark")
        self.assertIn("Synthetic demo only", payload["demo"]["note"])
        with self.assertRaises(ValueError):
            demo_payload("unknown")


if __name__ == "__main__":
    unittest.main()
