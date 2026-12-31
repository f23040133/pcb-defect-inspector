import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.detector import connected_boxes
from pcb_defect_inspector.synthetic import generate_pcb
from pcb_defect_inspector.web import (
    MAX_UPLOAD_BYTES,
    decode_upload,
    load_benchmark_results,
    render_web_inspector,
)

try:
    from fastapi.testclient import TestClient

    from pcb_defect_inspector.api import create_app
except Exception:  # pragma: no cover
    TestClient = None  # type: ignore[assignment]
    create_app = None  # type: ignore[assignment]


def _png_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


class DeploymentSecurityTests(unittest.TestCase):
    def test_connected_boxes_handles_1600x1600_all_white_quickly(self):
        mask = np.ones((1600, 1600), dtype=bool)
        heat = np.full((1600, 1600), 0.9, dtype=np.float32)
        started = time.perf_counter()
        boxes = connected_boxes(mask, heat)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 1.5)
        self.assertEqual(len(boxes), 1)

    def test_decompression_bomb_rejected_with_value_error(self):
        # Craft a tiny PNG header claiming 20000x20000 pixels (400M > 40M limit).
        # Pillow raises DecompressionBombError or rejects before allocating full image.
        bomb = Image.new("1", (10000, 5000))
        buf = io.BytesIO()
        bomb.save(buf, format="PNG")
        with self.assertRaises(ValueError):
            decode_upload(buf.getvalue(), label="test image")

    def test_web_page_avoids_filename_innerhtml_xss(self):
        page = render_web_inspector("0.10.0")
        self.assertNotIn("drop.innerHTML", page)
        self.assertIn("label.textContent=file.name", page)

    def test_load_benchmark_results_reads_from_json_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "deeppcb-test-full.json").write_text(
                json.dumps(
                    {"box_metrics": {"iou_0.33": {"precision": 0.511, "recall": 0.811, "f1": 0.622}}}
                ),
                encoding="utf-8",
            )
            results = load_benchmark_results(root)
            self.assertEqual(results[0]["f1_iou_0.33"], 0.622)

    @unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
    def test_compact_device_endpoint_and_upload_limits(self):
        app = create_app()
        client = TestClient(app)

        ref = generate_pcb(seed=42, width=240, height=180)
        defective = generate_pcb(seed=42, width=240, height=180, defect="scratch")
        resp = client.post(
            "/api/inspect/device",
            files={
                "image": ("board.png", _png_bytes(defective.image), "image/png"),
                "reference": ("ref.png", _png_bytes(ref.image), "image/png"),
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["verdict"], "defect")
        self.assertNotIn("images", data)
        self.assertNotIn("benchmark_results", data)
        self.assertLess(len(resp.content), 2048)

        # Oversized upload rejected with 422 before buffering indefinitely.
        oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
        resp_big = client.post(
            "/api/inspect/device",
            files={"image": ("huge.png", oversized, "image/png")},
        )
        self.assertEqual(resp_big.status_code, 422)

        # Decompression bomb rejected with HTTP 422 (not HTTP 500).
        bomb = Image.new("1", (10000, 5000))
        buf = io.BytesIO()
        bomb.save(buf, format="PNG")
        resp_bomb = client.post(
            "/api/inspect/device",
            files={"image": ("bomb.png", buf.getvalue(), "image/png")},
        )
        self.assertEqual(resp_bomb.status_code, 422)


if __name__ == "__main__":
    unittest.main()
