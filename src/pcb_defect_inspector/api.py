"""Optional FastAPI inference service.

Install with ``pip install 'pcb-defect-inspector[api]'`` and run::

    uvicorn pcb_defect_inspector.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .detector import inspect_against_reference, inspect_image


def _decode_image(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def create_app(reference_path: Path | None = None) -> Any:
    """Create the FastAPI application, importing FastAPI only when requested."""

    try:
        from fastapi import FastAPI, File, HTTPException, UploadFile
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dependencies with: pip install 'pcb-defect-inspector[api]'"
        ) from exc

    app = FastAPI(
        title="PCB Defect Inspector API",
        version=__version__,
        description="Reference-based and exploratory single-image PCB inspection.",
    )
    configured_reference = None
    if reference_path is not None:
        with Image.open(reference_path) as image:
            configured_reference = np.asarray(image.convert("RGB"), dtype=np.uint8)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "reference_configured": configured_reference is not None,
        }

    @app.post("/inspect")
    async def inspect(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(default=None),
        threshold: float = 0.18,
    ) -> dict[str, object]:
        try:
            inspected = _decode_image(await image.read())
            reference_array = (
                _decode_image(await reference.read())
                if reference is not None
                else configured_reference
            )
            if reference_array is not None:
                result = inspect_against_reference(
                    inspected, reference_array, threshold=threshold
                )
                method = "reference-difference"
            else:
                result = inspect_image(inspected, threshold=max(threshold, 0.42))
                method = "local-contrast-exploratory"
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"method": method, **result.to_dict()}

    return app


try:
    app = create_app()
except RuntimeError:
    app = None
