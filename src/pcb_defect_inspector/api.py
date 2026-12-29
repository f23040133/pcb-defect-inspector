"""FastAPI web inspector and inference service.

Install with ``pip install 'pcb-defect-inspector[api]'`` and run::

    pcb-inspector serve --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000/ to test PCB images in the browser.
The JSON API remains available for scripts and the ESP32-CAM client.
"""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .web import decode_upload, demo_payload, inspect_payload, render_web_inspector


def create_app(reference_path: Path | None = None) -> Any:
    """Create the FastAPI application, importing FastAPI only when requested."""

    try:
        from fastapi import FastAPI, File, Form, HTTPException, UploadFile
        from fastapi.responses import HTMLResponse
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

    async def run_inspection(
        image: UploadFile,
        reference: UploadFile | None,
        threshold: float,
        align: bool,
    ) -> dict[str, Any]:
        try:
            inspected, image_info = decode_upload(await image.read(), label="test image")
            if reference is not None:
                reference_array, reference_info = decode_upload(
                    await reference.read(), label="reference image"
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

        return await run_inspection(image, reference, threshold, align)

    @app.post("/inspect")
    async def inspect_api(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(default=None),
        threshold: float = Form(default=0.18),
        align: bool = Form(default=True),
    ) -> dict[str, Any]:
        """Backward-compatible inspection endpoint used by device clients."""

        return await run_inspection(image, reference, threshold, align)

    @app.post("/api/demo")
    def synthetic_demo(defect: str = "scratch", seed: int = 42) -> dict[str, Any]:
        try:
            return demo_payload(defect=defect, seed=seed)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


try:
    app = create_app()
except RuntimeError:
    app = None
