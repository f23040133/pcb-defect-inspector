# Deployment Guide

## Local CLI

```bash
pip install -e .
pcb-inspector inspect --image board.png --reference reference.png --overlay overlay.png
```

## FastAPI service

```bash
pip install -e '.[api]'
uvicorn pcb_defect_inspector.api:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
curl -F image=@board.png -F reference=@reference.png http://127.0.0.1:8000/inspect
```

The prototype API has no authentication. Run it only on a trusted network or place it behind an authenticated reverse proxy.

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

Inputs are float32 NCHW `image` and `reference` tensors in [0, 1]. Outputs are a one-channel `heatmap` and scalar `score`. Bounding-box extraction remains host-side post-processing.

## Raspberry Pi

1. Use a fixed camera mount and controlled lighting.
2. Start with 320x240 or 640x480 images.
3. Benchmark with `pcb-inspector latency --repeats 100` on the Pi itself.
4. Prefer reference difference or prototype residual for the first deployment.
5. Record temperature, throttling, camera exposure, and end-to-end latency, not model time alone.

No Raspberry Pi latency claim is made until measured on Myan's hardware.

## ESP32-CAM

The firmware package is in `firmware/esp32_cam_inspector/`. It captures JPEG frames and posts them to the API. Physical validation requires the board, camera mount, lighting rig, and real PCB images.

## Production checklist

- Real validation and test sets collected by physical board
- Threshold selected on validation data
- Alignment/fiducial check before inspection
- Image-quality rejection for blur, glare, and occlusion
- Logging with image hash, model version, score, verdict, and latency
- Human review path for uncertain boards
- Rollback plan and model/version registry
- Security review before network exposure
