# Error Analysis — DeepPCB

This analysis uses the existing result JSONs in `docs/results/` only; no new
benchmark run was performed for this document. All figures are the official
500-image DeepPCB test split, **class-agnostic box F1 / recall at IoU 0.33**
unless stated. This is not factory performance or official class-aware mAP
(for context, the DeepPCB authors report 98.6% mAP / 98.2% class-aware F-score
at IoU 0.33 with supervised detectors).

## Per-class recall: where defects are missed

| Class | Classical (template) | + Classifier (template + labelled) | DINOv2 template diff (template) | Classifier misses |
|---|---:|---:|---:|---:|
| copper | 0.892 | 0.888 | 0.894 | 52 / 464 |
| short | 0.900 | 0.868 | 0.542 | 63 / 478 |
| open | 0.841 | 0.819 | 0.637 | 119 / 659 |
| spur | 0.749 | 0.739 | 0.754 | 126 / 483 |
| mousebite | 0.746 | 0.705 | 0.659 | 173 / 586 |
| pin-hole | 0.719 | 0.704 | 0.704 | 139 / 470 |

Total classifier false negatives: 672 of 3,140 boxes. Mousebite (173) and
pin-hole (139) together account for 46% of all misses, while copper and
short are nearly saturated.

## What the numbers say

1. **The classifier trades a little recall for a lot of precision.**
   False positives fell 2,654 → 362 and precision rose 0.489 → 0.872, while
   recall fell 0.807 → 0.786 (class-agnostic box F1 0.609 → 0.827 at IoU 0.33).
   Every class lost some recall after filtering, most in mousebite (−0.041)
   and short (−0.031). The filter rejects some true small defects whose crop
   features look like background.
2. **Small, low-contrast defects are the bottleneck.** Mousebite and
   pin-hole are small edge/hole defects; in binarised DeepPCB imagery their
   difference signal is a few pixels, close to trace-edge alignment noise.
   The fixed 48-pixel candidate box also dilutes their crop features.
3. **Localisation, not detection, limits IoU 0.50.** Class-agnostic box F1
   drops from 0.827 (IoU 0.33) to 0.475 (IoU 0.50). Fixed-size peak boxes
   rarely match the true defect extent, so tighter box regression would gain
   more than a better classifier at strict IoU.
4. **DINO features fail differently.** DINOv2 template feature difference is
   best on copper (0.894) and spur (0.754) but worst on short (0.542) and
   open (0.637): thin trace interruptions vanish at 224x224 tile resolution,
   while larger texture changes survive. This complementarity suggests an
   ensemble or a DINO-feature classifier rather than either method alone.
5. **Validation crop accuracy (0.845) overstates box quality.** Matched-box
   class accuracy on test is 0.857, but 672 defects never survive candidate
   generation + filtering, so candidate recall is the ceiling.

## Concrete next experiments

1. **Multi-scale candidates:** add 32-pixel peak boxes alongside 48-pixel
   ones, selected on trainval validation; expect mousebite/pin-hole recall
   gains at some precision cost.
2. **Class-aware keep thresholds:** lower the keep threshold for predicted
   mousebite/pin-hole only, tuned on validation, to recover filter losses.
3. **Box refinement:** shrink/grow kept boxes to the connected difference
   component inside them; target IoU 0.50 F1.
4. **DINO-feature classifier:** replace handcrafted crop features with
   DINOv2 token pooling over the candidate box; compare validation accuracy
   against 0.845 before any test run.
5. **Normal-board false-positive protocol:** DeepPCB test images all contain
   defects, so false-alarm rate on defect-free boards is still unmeasured;
   VisA test normals and own photographed boards should fill this gap.
6. **Hard-negative mining:** retrain the classifier with false positives
   from trainval added as extra background crops.

Each experiment must select parameters on trainval validation and report the
frozen official-test result once, following `docs/QUALITY_GATES.md`.
