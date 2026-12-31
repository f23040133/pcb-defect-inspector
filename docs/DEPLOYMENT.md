# Deployment Guide

## Local CLI

```bash
pip install -e .
pcb-inspector inspect --image board.png --reference reference.png --overlay overlay.png
```

## Docker

```bash
docker compose up --build
```

Open <http://127.0.0.1:8000/>. Compose binds the service to localhost only,
runs the container with a read-only filesystem, and drops privilege escalation.
Stop it with `docker compose down`.

## Browser web inspector

```bash
pip install -e '.[api]'
pcb-inspector serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. Upload a test PCB image and, for the strongest
result, a normal reference image of the same board design from the same camera
position and lighting. The page reports verdict, score, threshold, bounding
boxes, heatmap, overlay, alignment shift, warnings, and latency. It also has a
one-click synthetic demo.

Uploads are validated (JPG/PNG/WebP/BMP, maximum 12 MB), EXIF orientation is
applied, large images are downscaled to at most 1600 pixels on the longest
side, and image bytes are processed in memory without being stored.

## FastAPI service

```bash
curl http://127.0.0.1:8000/health
curl -F image=@board.png -F reference=@reference.png \
  -F threshold=0.18 -F align=true http://127.0.0.1:8000/api/inspect
# Compact device response (<2 KB, omits base64 images) for microcontrollers:
curl -F image=@board.png -F reference=@reference.png \
  http://127.0.0.1:8000/api/inspect/device
```

Uploads are streamed with an immediate 12 MB cap, decompression bombs (>40M pixels) are rejected with HTTP 422, and CPU-bound inspection runs in FastAPI's threadpool. The prototype service has no authentication. Bind to `127.0.0.1` for local testing. For network use, place it behind an authenticated reverse proxy and complete a security review.

## Dashboard

```bash
pcb-inspector dashboard \
  --output outputs/dashboard.html \
  --model-benchmark outputs/model-benchmark.json \
  --robustness outputs/robustness.json \
  --overlay assets/demo-overlay.png \
  --failure-gallery assets/failure-gallery.png
```

The dashboard is a self-contained HTML file with benchmark tables, visuals, and an animated conveyor digital-twin simulation.

## ONNX

```bash
pip install -e '.[onnx]'
pcb-inspector export-onnx --output models/reference-detector.onnx
```

Inputs are float32 NCHW `image` and `reference` tensors in [0, 1]. Outputs are a one-channel `heatmap` (with 5×5 edge-padded `AveragePool` matching Python `_box_blur` at `atol=1e-4`) and scalar `score` (with small-image `TopK` guard). Bounding-box extraction remains host-side post-processing.

## Raspberry Pi

1. Use a fixed camera mount and controlled lighting.
2. Start with 320x240 or 640x480 images.
3. Benchmark with `pcb-inspector latency --repeats 100` on the Pi itself.
4. Prefer reference difference or prototype residual for the first deployment.
5. Record temperature, throttling, camera exposure, and end-to-end latency, not model time alone.

No Raspberry Pi latency claim is made until measured on Myan's hardware.

## ESP32-CAM

`firmware/esp32_cam_inspector/` contains an **untested firmware draft** that captures JPEG frames and posts them to the API. It has not yet been compiled or validated on physical hardware; hardware validation requires the board, camera mount, lighting rig, and real PCB images.

## Production checklist

- Real validation and test sets collected by physical board
- Threshold selected on validation data
- Alignment/fiducial check before inspection
- Image-quality rejection for blur, glare, and occlusion
- Logging with image hash, model version, score, verdict, and latency
- Human review path for uncertain boards
- Rollback plan and model/version registry
- Security review before network exposure
