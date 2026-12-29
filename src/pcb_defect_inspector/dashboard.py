"""Self-contained inspection dashboard and conveyor simulation generation."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any


def _image_data_uri(path: Path | None) -> str:
    if path is None or not Path(path).is_file():
        return ""
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/{suffix};base64,{encoded}"


def _table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "<p class='muted'>No data supplied.</p>"
    columns = list(rows[0])
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body = ""
    for row in rows:
        body += "<tr>" + "".join(
            f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns
        ) + "</tr>"
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def generate_dashboard(
    output_path: Path,
    model_benchmark: dict[str, Any] | None = None,
    robustness: dict[str, Any] | None = None,
    overlay_path: Path | None = None,
    failure_gallery_path: Path | None = None,
) -> Path:
    """Generate a polished, dependency-free HTML dashboard."""

    model_rows = []
    if model_benchmark:
        for name, values in model_benchmark.get("models", {}).items():
            model_rows.append({"model": name, **values})
    robustness_rows = []
    if robustness:
        for name, values in robustness.get("conditions", {}).items():
            robustness_rows.append({"condition": name, **values})
    overlay_uri = _image_data_uri(overlay_path)
    gallery_uri = _image_data_uri(failure_gallery_path)
    overlay_html = (
        f"<img class='visual' src='{overlay_uri}' alt='Anomaly overlay'>" if overlay_uri else ""
    )
    gallery_html = (
        f"<img class='visual' src='{gallery_uri}' alt='Failure-case gallery'>"
        if gallery_uri
        else ""
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCB Defect Inspector Dashboard</title>
<style>
:root {{ color-scheme: dark; --bg:#07110d; --panel:#0e2018; --line:#24513d; --text:#edf7f1; --muted:#a9c4b4; --accent:#39d98a; --danger:#ff6b6b; }}
* {{ box-sizing:border-box; }} body {{ margin:0; font-family:Inter,system-ui,sans-serif; background:radial-gradient(circle at top right,#123c29,var(--bg) 55%); color:var(--text); }}
main {{ max-width:1180px; margin:auto; padding:32px 20px 56px; }} h1 {{ font-size:clamp(2rem,5vw,4rem); margin:0; }} h2 {{ margin-top:0; }}
.eyebrow {{ color:var(--accent); letter-spacing:.16em; text-transform:uppercase; font-weight:700; }} .muted {{ color:var(--muted); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:18px; margin:24px 0; }}
.card {{ background:rgba(14,32,24,.92); border:1px solid var(--line); border-radius:18px; padding:20px; box-shadow:0 18px 45px rgba(0,0,0,.25); }}
.visual {{ width:100%; border-radius:14px; border:1px solid var(--line); }} .table-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:.92rem; }} th,td {{ padding:10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }} th {{ color:var(--accent); }}
.conveyor {{ position:relative; height:150px; overflow:hidden; border-radius:16px; background:repeating-linear-gradient(90deg,#132a20 0 46px,#0b1c15 46px 52px); border:1px solid var(--line); }}
.board {{ position:absolute; top:28px; width:150px; height:92px; border-radius:10px; background:linear-gradient(135deg,#16734a,#0b4d31); border:2px solid #d8b96a; animation:move 9s linear infinite; }}
.board::before {{ content:"MYAN-PCB"; position:absolute; left:12px; top:10px; font-size:.72rem; letter-spacing:.12em; }}
.board::after {{ content:""; position:absolute; width:42px; height:28px; left:48px; top:34px; background:#20242a; border-radius:4px; box-shadow:-34px 8px #315f9c,42px 6px #6b4a2f; }}
.board:nth-child(2) {{ animation-delay:-3s; }} .board:nth-child(3) {{ animation-delay:-6s; border-color:var(--danger); }}
@keyframes move {{ from {{ left:-170px; }} to {{ left:calc(100% + 20px); }} }}
button {{ background:var(--accent); color:#04120b; border:0; border-radius:999px; padding:10px 16px; font-weight:800; cursor:pointer; }}
</style>
</head>
<body><main>
<p class="eyebrow">Myan Uddin · Computer Vision</p>
<h1>PCB Defect Inspector</h1>
<p class="muted">Synthetic defect generation, anomaly localization, robustness analysis, and edge-deployment research. Synthetic metrics are pipeline evidence, not factory-performance claims.</p>
<section class="grid">
<div class="card"><h2>Inspection overlay</h2>{overlay_html or '<p class="muted">Generate an overlay with the CLI to populate this panel.</p>'}</div>
<div class="card"><h2>Digital-twin conveyor</h2><div class="conveyor" id="conveyor"><div class="board"></div><div class="board"></div><div class="board"></div></div><p class="muted">Animated simulation for communicating the inspection workflow; it does not control physical hardware.</p><button onclick="toggleConveyor()">Pause / resume</button></div>
</section>
<section class="card"><h2>Model comparison</h2>{_table(model_rows)}</section>
<section class="card" style="margin-top:18px"><h2>Robustness</h2>{_table(robustness_rows)}</section>
<section class="card" style="margin-top:18px"><h2>Failure-case gallery</h2>{gallery_html or '<p class="muted">No gallery supplied.</p>'}</section>
</main>
<script>
let running=true;
function toggleConveyor(){{ running=!running; document.querySelectorAll('.board').forEach(b=>b.style.animationPlayState=running?'running':'paused'); }}
</script>
</body></html>
"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))
