"""Interactive web inspector UI and image-inspection payload helpers.

The web page is intentionally dependency-free on the client side. It talks to
the FastAPI endpoints in :mod:`pcb_defect_inspector.api`, so the same service
can be used from a browser, curl, or the ESP32-CAM firmware.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .alignment import align_to_reference
from .detector import inspect_against_reference, inspect_image
from .synthetic import DEFECT_TYPES, generate_pcb
from .visualize import create_overlay

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1600
MAX_DECODED_PIXELS = 40_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
_RESULTS_DIR = Path(__file__).resolve().parents[2] / "docs" / "results"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return None


def load_benchmark_results(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load headline benchmark metrics from ``docs/results/*.json`` (with safe fallback)."""

    base = results_dir or _RESULTS_DIR
    ref = _read_json(base / "deeppcb-test-full.json")
    clf = _read_json(base / "deeppcb-classifier-test-full.json")
    visa = _read_json(base / "visa-benchmark.json")
    dino = _read_json(base / "dino-patchcore-test-full.json")

    def _box(doc: dict[str, Any] | None, key: str, fallback: float) -> float:
        try:
            assert doc is not None
            return round(float(doc["box_metrics"]["iou_0.33"][key]), 3)
        except (AssertionError, KeyError, TypeError, ValueError):
            return fallback

    def _visa_metric(key: str, fallback: float) -> float:
        try:
            assert visa is not None
            entry = visa["mean"][key]
            val = entry["mean"] if isinstance(entry, dict) else entry
            return round(float(val), 3)
        except (AssertionError, KeyError, TypeError, ValueError):
            return fallback

    clf_acc = 0.857
    if clf and clf.get("matched_class_accuracy_iou_0.33") is not None:
        clf_acc = round(float(clf["matched_class_accuracy_iou_0.33"]), 3)

    return [
        {
            "method": "Classical reference difference",
            "supervision": "template",
            "dataset": "DeepPCB official test (500 images, class-agnostic box F1 @ IoU 0.33)",
            "precision": _box(ref, "precision", 0.489),
            "recall": _box(ref, "recall", 0.807),
            "f1_iou_0.33": _box(ref, "f1", 0.609),
        },
        {
            "method": "Reference + defect classifier (best)",
            "supervision": "template + labelled",
            "dataset": "DeepPCB official test (500 images, class-agnostic box F1 @ IoU 0.33)",
            "precision": _box(clf, "precision", 0.872),
            "recall": _box(clf, "recall", 0.786),
            "f1_iou_0.33": _box(clf, "f1", 0.827),
            "matched_class_accuracy": clf_acc,
        },
        {
            "method": "DINOv2 kNN patch memory (normal-only)",
            "supervision": "none",
            "dataset": "VisA PCB1-PCB4 official test (all train normals, 3 seeds)",
            "image_auroc_mean": _visa_metric("image_auroc", 0.872),
            "pixel_auroc_mean": _visa_metric("pixel_auroc", 0.965),
            "aupro_mean": _visa_metric("aupro", 0.814),
        },
        {
            "method": "DINOv2 template feature difference",
            "supervision": "template",
            "dataset": "DeepPCB official test (500 images, class-agnostic box F1 @ IoU 0.33)",
            "precision": _box(dino, "precision", 0.630),
            "recall": _box(dino, "recall", 0.693),
            "f1_iou_0.33": _box(dino, "f1", 0.660),
        },
    ]


BENCHMARK_RESULTS: list[dict[str, Any]] = load_benchmark_results()


def decode_upload(payload: bytes, *, label: str = "image") -> tuple[np.ndarray, dict[str, Any]]:
    """Decode and validate an uploaded image.

    Images are converted to RGB, EXIF orientation is applied, decompression
    bombs are rejected with ``ValueError``, and very large images are downscaled
    for predictable CPU latency. Uploaded bytes are never written to disk.
    """

    if not payload:
        raise ValueError(f"The {label} file is empty")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError(f"The {label} file is larger than 12 MB")
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_DECODED_PIXELS
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            image_format = (opened.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                raise ValueError(
                    f"Unsupported {label} format. Use JPG, PNG, WebP, or BMP."
                )
            if opened.width * opened.height > MAX_DECODED_PIXELS:
                raise ValueError(f"The {label} image exceeds the maximum safe pixel limit")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            original_size = image.size
            if max(image.size) > MAX_IMAGE_DIMENSION:
                image.thumbnail(
                    (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
                    Image.Resampling.LANCZOS,
                )
            array = np.asarray(image, dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise ValueError(f"The {label} image exceeds the maximum safe pixel limit") from exc
    except UnidentifiedImageError as exc:
        raise ValueError(f"The {label} file is not a readable image") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    if array.shape[0] < 32 or array.shape[1] < 32:
        raise ValueError(f"The {label} image must be at least 32x32 pixels")
    return array, {
        "format": image_format,
        "original_width": original_size[0],
        "original_height": original_size[1],
        "processed_width": int(array.shape[1]),
        "processed_height": int(array.shape[0]),
        "resized": original_size != (array.shape[1], array.shape[0]),
    }


def _png_data_uri(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _heatmap_image(heatmap: np.ndarray) -> np.ndarray:
    """Render a heatmap with a simple black-purple-orange-white palette."""

    value = np.clip(heatmap, 0, 1).astype(np.float32)
    red = np.clip(value * 2.2, 0, 1)
    green = np.clip(value * 1.7 - 0.35, 0, 1)
    blue = np.clip(0.65 - np.abs(value - 0.35) * 1.8, 0, 1)
    return (np.stack([red, green, blue], axis=2) * 255).astype(np.uint8)


def inspect_payload(
    image: np.ndarray,
    reference: np.ndarray | None = None,
    *,
    threshold: float = 0.18,
    align: bool = True,
    image_info: dict[str, Any] | None = None,
    reference_info: dict[str, Any] | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    """Inspect arrays and return a JSON-ready payload with visual outputs.

    When ``compact=True`` (used by ``/api/inspect/device`` for ESP32-CAM),
    base64 images and benchmark summary tables are omitted to keep the
    response well under 2 KB.
    """

    if not 0.01 <= threshold <= 0.95:
        raise ValueError("Threshold must be between 0.01 and 0.95")
    started = time.perf_counter()
    warnings: list[str] = []
    alignment: dict[str, Any] | None = None
    inspected = np.asarray(image, dtype=np.uint8)

    if reference is not None:
        reference_array = np.asarray(reference, dtype=np.uint8)
        if reference_array.shape[:2] != inspected.shape[:2]:
            reference_array = np.asarray(
                Image.fromarray(reference_array).resize(
                    (inspected.shape[1], inspected.shape[0]),
                    Image.Resampling.LANCZOS,
                ),
                dtype=np.uint8,
            )
            warnings.append(
                "Reference image was resized to match the test image. "
                "For reliable inspection, use the same camera position and scale."
            )
        if align:
            inspected, alignment = align_to_reference(inspected, reference_array)
            if abs(int(alignment["dx"])) > 40 or abs(int(alignment["dy"])) > 40:
                warnings.append(
                    "Large alignment shift detected. Check camera position and board placement."
                )
        result = inspect_against_reference(
            inspected, reference_array, threshold=threshold
        )
        method = "reference-difference"
        confidence_note = (
            "Reference-based result. Best when the reference is the same board design, "
            "captured from the same position and lighting."
        )
    else:
        result = inspect_image(inspected, threshold=max(threshold, 0.42))
        method = "local-contrast-exploratory"
        warnings.append(
            "No reference image was supplied. This exploratory mode can flag normal "
            "components and silkscreen; upload a normal reference for a stronger test."
        )
        confidence_note = "Exploratory single-image result; human review is required."

    boxes = [
        {
            **box,
            "label": "anomaly",
            "confidence": round(min(float(box.get("peak_score", 0.0)), 1.0), 6),
        }
        for box in result.boxes
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000
    payload: dict[str, Any] = {
        "method": method,
        **result.to_dict(),
        "boxes": boxes,
        "box_count": len(boxes),
        "latency_ms": round(elapsed_ms, 2),
        "alignment": alignment,
    }
    if compact:
        return payload

    overlay = create_overlay(inspected, result)
    payload.update(
        {
            "benchmark_results": load_benchmark_results(),
            "warnings": warnings,
            "confidence_note": confidence_note,
            "image_info": image_info,
            "reference_info": reference_info,
            "images": {
                "processed": _png_data_uri(inspected),
                "overlay": _png_data_uri(overlay),
                "heatmap": _png_data_uri(_heatmap_image(result.heatmap)),
                "reference": _png_data_uri(reference_array) if reference is not None else None,
            },
        }
    )
    return payload


def demo_payload(defect: str = "scratch", seed: int = 42) -> dict[str, Any]:
    """Generate a synthetic pair and inspect it for the one-click web demo."""

    if defect not in DEFECT_TYPES:
        raise ValueError(f"Defect must be one of: {', '.join(DEFECT_TYPES)}")
    reference = generate_pcb(seed=seed, width=640, height=480)
    defective = generate_pcb(seed=seed, width=640, height=480, defect=defect)
    payload = inspect_payload(
        defective.image,
        reference.image,
        threshold=0.18,
        align=True,
        image_info={"source": "synthetic-demo", "defect_type": defect, "seed": seed},
        reference_info={"source": "synthetic-demo", "seed": seed},
    )
    payload["demo"] = {
        "defect_type": defect,
        "seed": seed,
        "mask": _png_data_uri(defective.mask),
        "note": "Synthetic demo only; not a real-PCB performance claim.",
    }
    return payload


def render_web_inspector(version: str) -> str:
    """Return the complete interactive web-inspector page."""

    results = load_benchmark_results()
    ref_f1 = results[0]["f1_iou_0.33"]
    clf_f1 = results[1]["f1_iou_0.33"]
    clf_acc = round(float(results[1]["matched_class_accuracy"]) * 100, 1)
    visa_auroc = results[2]["image_auroc_mean"]
    visa_aupro = results[2]["aupro_mean"]
    dino_f1 = results[3]["f1_iou_0.33"]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCB Defect Inspector — Web Test</title>
<style>
:root{{--bg:#06110c;--panel:#0d2017;--panel2:#10291d;--line:#24513d;--text:#edf7f1;--muted:#a9c4b4;--accent:#39d98a;--danger:#ff6b6b;--warn:#ffd166}}
*{{box-sizing:border-box}} body{{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;background:radial-gradient(circle at 85% -10%,#175c3a,var(--bg) 52%);color:var(--text)}}
main{{max-width:1240px;margin:auto;padding:34px 20px 64px}} .eyebrow{{color:var(--accent);letter-spacing:.16em;text-transform:uppercase;font-weight:800;font-size:.78rem}}
h1{{font-size:clamp(2.2rem,6vw,4.6rem);line-height:.95;margin:.25rem 0}} .lead{{color:var(--muted);max-width:780px;font-size:1.05rem;line-height:1.6}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;margin:24px 0}} .card{{background:rgba(13,32,23,.94);border:1px solid var(--line);border-radius:20px;padding:20px;box-shadow:0 18px 45px rgba(0,0,0,.28)}}
.drop{{border:1.5px dashed #3d7a5c;border-radius:16px;padding:18px;text-align:center;background:#0a1a12;transition:.2s}} .drop.drag{{border-color:var(--accent);background:#123524}}
.drop img,.result img{{width:100%;max-height:360px;object-fit:contain;border-radius:14px;background:#04100a;border:1px solid var(--line)}} .placeholder{{padding:52px 12px;color:var(--muted)}}
label{{font-weight:750}} input[type=file]{{width:100%;margin-top:12px;color:var(--muted)}} select,input[type=range]{{width:100%;margin:10px 0 18px}}
button{{border:0;border-radius:999px;padding:13px 20px;font-weight:850;cursor:pointer;background:var(--accent);color:#04120b}} button.secondary{{background:transparent;color:var(--accent);border:1px solid var(--accent)}} button:disabled{{opacity:.55;cursor:wait}}
.actions{{display:flex;gap:12px;flex-wrap:wrap}} .muted{{color:var(--muted);line-height:1.55}} .status{{display:none;margin-top:18px;padding:16px;border-radius:14px;background:var(--panel2);border:1px solid var(--line)}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}} .metric{{background:#0a1a12;border:1px solid var(--line);border-radius:14px;padding:14px}} .metric b{{display:block;font-size:1.45rem;margin-top:4px}}
.verdict-defect{{color:var(--danger)}} .verdict-normal{{color:var(--accent)}} .verdict-review{{color:var(--warn)}} .warning{{color:var(--warn)}} code{{color:#b7ffd8}} pre{{overflow:auto;background:#04100a;border:1px solid var(--line);border-radius:14px;padding:14px;color:#c9f5da}}
footer{{color:var(--muted);margin-top:28px}} a{{color:var(--accent)}}
</style>
</head>
<body><main>
<p class="eyebrow">Myan Uddin · Computer Vision · v{version}</p>
<h1>PCB Defect Inspector</h1>
<p class="lead">Upload a PCB photo, add a normal reference photo of the same board design, and run the inspection in your browser. The result shows the verdict, anomaly score, heatmap, bounding boxes, alignment shift, and latency.</p>

<section class="grid">
  <div class="card">
    <h2>1. Test PCB image</h2>
    <div class="drop" id="imageDrop"><div class="placeholder">Drag &amp; drop the board to inspect<br><small>JPG, PNG, WebP or BMP · max 12 MB</small></div></div>
    <input id="imageInput" type="file" accept="image/jpeg,image/png,image/webp,image/bmp">
  </div>
  <div class="card">
    <h2>2. Normal reference <small class="muted">(recommended)</small></h2>
    <div class="drop" id="referenceDrop"><div class="placeholder">Drag &amp; drop a defect-free reference<br><small>Same board, camera position and lighting</small></div></div>
    <input id="referenceInput" type="file" accept="image/jpeg,image/png,image/webp,image/bmp">
  </div>
  <div class="card">
    <h2>3. Inspection settings</h2>
    <label for="threshold">Threshold: <span id="thresholdValue">0.18</span></label>
    <input id="threshold" type="range" min="0.05" max="0.60" step="0.01" value="0.18">
    <label><input id="align" type="checkbox" checked> Align test image to reference</label>
    <p class="muted">Lower threshold = more sensitive. Higher threshold = fewer false alarms. Without a reference, the tool uses an exploratory local-contrast mode.</p>
    <div class="actions">
      <button id="inspectButton">Inspect image</button>
      <button class="secondary" id="demoButton">Run synthetic demo</button>
    </div>
    <p class="muted">Demo defect:
      <select id="demoDefect"><option>scratch</option><option>missing_component</option><option>solder_bridge</option><option>burn_mark</option></select>
    </p>
  </div>
</section>

<section class="card result" id="resultCard" hidden>
  <p class="eyebrow">Inspection result</p>
  <h2 id="verdictTitle">Result</h2>
  <p class="muted" id="confidenceNote"></p>
  <div class="metrics" id="metrics"></div>
  <div id="warnings"></div>
  <div class="grid">
    <div><h3>Overlay</h3><img id="overlayImage" alt="Anomaly overlay"></div>
    <div><h3>Heatmap</h3><img id="heatmapImage" alt="Anomaly heatmap"></div>
    <div><h3>Processed image</h3><img id="processedImage" alt="Processed PCB"></div>
  </div>
  <h3>Bounding boxes</h3><pre id="boxesJson">[]</pre>
</section>
<div class="status" id="status"></div>

<section class="card">
  <p class="eyebrow">Benchmark evidence</p>
  <h2>Model comparison (DeepPCB official test &amp; VisA PCB)</h2>
  <div class="metrics">
    <div class="metric"><span class="muted">Classical reference F1 (template)</span><b>{ref_f1:.3f}</b></div>
    <div class="metric"><span class="muted">Reference + classifier F1 (template + labelled)</span><b>{clf_f1:.3f}</b></div>
    <div class="metric"><span class="muted">DINOv2 template feature diff F1 (template)</span><b>{dino_f1:.3f}</b></div>
    <div class="metric"><span class="muted">Classifier class accuracy</span><b>{clf_acc:.1f}%</b></div>
    <div class="metric"><span class="muted">VisA DINOv2 kNN image AUROC (normal-only)</span><b>{visa_auroc:.3f}</b></div>
    <div class="metric"><span class="muted">VisA DINOv2 kNN AUPRO @0.3 (normal-only)</span><b>{visa_aupro:.3f}</b></div>
  </div>
  <p class="muted">DeepPCB numbers are class-agnostic box F1 at IoU 0.33 on 500 official test images (for context, the DeepPCB authors report 98.6% mAP / 98.2% class-aware F-score with supervised detectors). The web demo runs the classical reference method with generic &ldquo;anomaly&rdquo; boxes; trained classifier weights are not redistributed. VisA numbers are 3-seed means over all official training normals and all test images (including normal all-zero masks). These are research benchmarks, not factory performance.</p>
</section>

<footer>
  <p>API docs: <a href="/docs">/docs</a> · Health: <a href="/health">/health</a> · Uploaded images are processed in memory and are not stored by this service.</p>
  <p>Synthetic demo results are pipeline evidence, not factory-performance claims. Real-board use requires validation on photographed boards.</p>
</footer>
</main>
<script>
const state={{image:null,reference:null}};
const $=id=>document.getElementById(id);
function bindDrop(dropId,inputId,key){{
  const drop=$(dropId),input=$(inputId);
  const setFile=file=>{{ if(!file)return; state[key]=file; const url=URL.createObjectURL(file); drop.textContent=''; const img=document.createElement('img'); img.src=url; img.alt='Selected PCB'; const label=document.createElement('p'); label.className='muted'; label.textContent=file.name; drop.appendChild(img); drop.appendChild(label); }};
  input.addEventListener('change',()=>setFile(input.files[0]));
  ['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{{ev.preventDefault();drop.classList.add('drag')}}));
  ['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{{ev.preventDefault();drop.classList.remove('drag')}}));
  drop.addEventListener('drop',ev=>setFile(ev.dataTransfer.files[0]));
  drop.addEventListener('click',()=>input.click());
}}
bindDrop('imageDrop','imageInput','image');
bindDrop('referenceDrop','referenceInput','reference');
$('threshold').addEventListener('input',e=>$('thresholdValue').textContent=Number(e.target.value).toFixed(2));
function showStatus(text){{$('status').style.display='block';$('status').textContent=text;}}
function render(data){{
  $('resultCard').hidden=false;
  const verdict=data.verdict.toUpperCase();
  $('verdictTitle').innerHTML=`Verdict: <span class="verdict-${{data.verdict}}">${{verdict}}</span>`;
  $('confidenceNote').textContent=data.confidence_note+(data.demo?` Demo defect: ${{data.demo.defect_type}}.`:'');
  const align=data.alignment?`${{data.alignment.dx}}, ${{data.alignment.dy}} px`:'—';
  $('metrics').innerHTML=[
    ['Anomaly score',data.score.toFixed(3)],['Threshold',data.threshold.toFixed(2)],
    ['Boxes',data.box_count],['Method',data.method],['Alignment shift',align],['Latency',`${{data.latency_ms}} ms`]
  ].map(([k,v])=>`<div class="metric"><span class="muted">${{k}}</span><b>${{v}}</b></div>`).join('');
  $('warnings').innerHTML=(data.warnings||[]).map(w=>`<p class="warning">⚠ ${{w}}</p>`).join('');
  $('overlayImage').src=data.images.overlay;
  $('heatmapImage').src=data.images.heatmap;
  $('processedImage').src=data.images.processed;
  $('boxesJson').textContent=JSON.stringify(data.boxes,null,2);
  $('resultCard').scrollIntoView({{behavior:'smooth',block:'start'}});
}}
async function postJson(url,options){{
  const response=await fetch(url,options);
  const data=await response.json().catch(()=>({{detail:'Unexpected server response'}}));
  if(!response.ok) throw new Error(data.detail||`Request failed (${{response.status}})`);
  return data;
}}
$('inspectButton').addEventListener('click',async()=>{{
  if(!state.image){{showStatus('Please choose a test PCB image first.');return;}}
  const form=new FormData();
  form.append('image',state.image);
  if(state.reference) form.append('reference',state.reference);
  form.append('threshold',$('threshold').value);
  form.append('align',$('align').checked);
  $('inspectButton').disabled=true; showStatus('Inspecting image…');
  try{{ render(await postJson('/api/inspect',{{method:'POST',body:form}})); showStatus('Inspection complete.'); }}
  catch(error){{ showStatus(`Error: ${{error.message}}`); }}
  finally{{ $('inspectButton').disabled=false; }}
}});
$('demoButton').addEventListener('click',async()=>{{
  $('demoButton').disabled=true; showStatus('Generating and inspecting synthetic demo…');
  try{{
    const defect=encodeURIComponent($('demoDefect').value);
    render(await postJson(`/api/demo?defect=${{defect}}`,{{method:'POST'}}));
    showStatus('Synthetic demo complete.');
  }}catch(error){{ showStatus(`Error: ${{error.message}}`); }}
  finally{{ $('demoButton').disabled=false; }}
}});
</script>
</body></html>"""
