"""FastAPI web inspector and inference service.

Install with ``pip install 'pcb-defect-inspector[api]'`` and run::

    pcb-inspector serve --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000/ to test PCB images in the browser.
The JSON API remains available for scripts and the ESP32-CAM client
(use ``/api/inspect/device`` for compact responses without base64 images).
"""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .web import (
    MAX_UPLOAD_BYTES,
    decode_upload,
    demo_payload,
    inspect_payload,
    render_web_inspector,
)

UPLOAD_CHUNK_BYTES = 256 * 1024


async def _read_upload_limited(upload: Any, *, label: str, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Stream an upload in chunks and abort immediately if it exceeds ``max_bytes``."""

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"The {label} file is larger than {max_bytes // (1024 * 1024)} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(reference_path: Path | None = None) -> Any:
    """Create the FastAPI application, importing FastAPI only when requested."""

    try:
        from fastapi import FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.responses import HTMLResponse
        from starlette.concurrency import run_in_threadpool
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dependencies with: pip install 'pcb-defect-inspector[api]'"
        ) from exc

    app = FastAPI(
        title="PCB Defect Inspector",
        version=__version__,
        description=(
            "Browser-based PCB image testing plus reference-based and "
            "exploratory single-image inspection API."
        ),
    )
    configured_reference = None
    if reference_path is not None:
        with Image.open(reference_path) as image:
            configured_reference = np.asarray(image.convert("RGB"), dtype=np.uint8)

    @app.middleware("http")
    async def security_headers(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_inspector() -> str:
        return render_web_inspector(__version__)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "web_inspector": True,
            "reference_configured": configured_reference is not None,
            "uploads_stored": False,
        }

    def _decode_and_inspect(
        image_bytes: bytes,
        reference_bytes: bytes | None,
        threshold: float,
        align: bool,
        compact: bool,
    ) -> dict[str, Any]:
        inspected, image_info = decode_upload(image_bytes, label="test image")
        if reference_bytes is not None:
            reference_array, reference_info = decode_upload(
                reference_bytes, label="reference image"
            )
        elif configured_reference is not None:
            reference_array = configured_reference
            reference_info = {"source": "configured-reference"}
        else:
            reference_array = None
            reference_info = None
        return inspect_payload(
            inspected,
            reference_array,
            threshold=threshold,
            align=align,
            image_info=image_info,
            reference_info=reference_info,
            compact=compact,
        )

    async def run_inspection(
        image: UploadFile,
        reference: UploadFile | None,
        threshold: float,
        align: bool,
        *,
        compact: bool = False,
    ) -> dict[str, Any]:
        try:
            image_bytes = await _read_upload_limited(image, label="test image")
            reference_bytes = (
                await _read_upload_limited(reference, label="reference image")
                if reference is not None
                else None
            )
            return await run_in_threadpool(
                _decode_and_inspect,
                image_bytes,
                reference_bytes,
                threshold,
                align,
                compact,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/inspect")
    async def inspect_web(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(default=None),
        threshold: float = Form(default=0.18),
        align: bool = Form(default=True),
    ) -> dict[str, Any]:
        """Inspect an uploaded image and return visual result images."""

        return await run_inspection(image, reference, threshold, align, compact=False)

    @app.post("/api/inspect/device")
    async def inspect_device(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(default=None),
        threshold: float = Form(default=0.18),
        align: bool = Form(default=True),
    ) -> dict[str, Any]:
        """Compact JSON endpoint for microcontrollers (ESP32-CAM); omits base64 images."""

        return await run_inspection(image, reference, threshold, align, compact=True)

    @app.post("/inspect")
    async def inspect_api(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(default=None),
        threshold: float = Form(default=0.18),
        align: bool = Form(default=True),
        compact: bool = Form(default=False),
    ) -> dict[str, Any]:
        """Backward-compatible inspection endpoint used by device clients."""

        return await run_inspection(image, reference, threshold, align, compact=compact)

    @app.post("/api/demo")
    async def synthetic_demo(defect: str = "scratch", seed: int = 42) -> dict[str, Any]:
        try:
            return await run_in_threadpool(demo_payload, defect=defect, seed=seed)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


try:
    app = create_app()
except RuntimeError:
    app = None
