# Real PCB Capture and Annotation Protocol

## Capture setup

- Use one board product per dataset version.
- Fix the camera, board jig, focus, exposure, white balance, and lighting.
- Include fiducials or board corners in every frame.
- Record camera model, lens, distance, resolution, lighting, and board revision.
- Capture normal boards across multiple physical units and sessions.
- Photograph each defect under the same setup; do not change lighting to make defects easier.

## Defect taxonomy

Initial labels:

- `normal`
- `missing_component`
- `solder_bridge`
- `scratch`
- `burn_mark`
- `other_defect` with a written description

Add a label only when its visual definition and annotation boundary can be written down.

## Mask rules

- Annotate the visible defect extent, not the whole component unless the component is missing.
- For a missing component, annotate the empty footprint and exposed pads.
- For a solder bridge, annotate the conductive material connecting pads/traces.
- For a scratch, annotate the damaged track/surface region.
- For a burn mark, annotate discoloured or damaged material.
- Mark uncertain pixels in review notes instead of guessing silently.
- A second reviewer checks at least 10% of masks and every ambiguous case.

## Metadata

`metadata.csv` must contain:

```csv
file_name,label,board_id,split,consent
board001.png,normal,physical-board-01,train,yes
```

Recommended extra columns: `session_id`, `camera`, `lighting`, `board_revision`, `annotator`, `reviewer`, `notes`.

## Split rules

- Split by physical `board_id`, never by image alone.
- Keep one untouched test set.
- Tune thresholds on validation data only.
- Report per-defect and per-session metrics.
- Preserve failed and ambiguous examples in a failure gallery.

## Validation

```bash
pcb-inspector validate-dataset --root data/real/pcb-v1
```

The validator checks image/mask pairs, dimensions, metadata, consent, duplicate content, invalid splits, and board leakage.
