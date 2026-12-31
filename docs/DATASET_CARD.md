# Dataset Card

## Synthetic PCB dataset

- Version: `synthetic-pcb-v1`
- Generator: deterministic Pillow/NumPy renderer
- Classes: normal, missing component, solder bridge, scratch, burn mark
- Annotations: pixel masks, COCO bounding boxes, YOLO bounding boxes
- Metadata: seed, split, label, augmentation, mask size, SHA-256 checksums
- Splits: disjoint generator seeds for train, validation, and test

Export example:

```bash
pcb-inspector export-dataset \
  --output data/exported/synthetic-pcb-v1 \
  --train-per-class 40 \
  --validation-per-class 10 \
  --test-per-class 10
```

## Intended use

Pipeline verification, baseline development, augmentation studies, and reproducible failure analysis before real data collection.

## Limitations

The generator does not model real solder reflectance, component height, shadows, lens distortion, motion blur, dust, flux residue, or the full diversity of PCB layouts and defects. Synthetic performance must not be reported as real-world accuracy.

## Real dataset

No real PCB images are redistributed in this release. The repository includes an annotation protocol and validator for a future consented dataset. Board-level split separation and consent metadata are mandatory.

## ECO-conditioned revision pilot dataset (`revision-eco-pilot-v1`)

For paired `Rev-A` / `Rev-B` boards conditioned on structured Engineering Change Orders (ECOs) across 7 hard-case categories, see [`docs/REVISION_DATASET_CARD.md`](REVISION_DATASET_CARD.md) and [`docs/REVISION_AWARE.md`](REVISION_AWARE.md).
