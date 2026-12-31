"""Tests for the ECO-conditioned bidirectional PCB revision dataset generator."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_defect_inspector.protocol import box_iou
from pcb_defect_inspector.revision import (
    AUTHORISED_CHANGE_TYPES,
    HARD_CASE_TYPES,
    create_revision_sample_figure,
    export_revision_dataset,
    generate_revision_sample,
)
from pcb_defect_inspector.synthetic import DEFECT_TYPES


def _bbox_dict(box: list[int] | tuple[int, int, int, int]) -> dict[str, int]:
    return {
        "x_min": int(box[0]),
        "y_min": int(box[1]),
        "x_max": int(box[2]),
        "y_max": int(box[3]),
    }


class RevisionGeneratorTests(unittest.TestCase):
    def test_determinism_across_hard_cases(self) -> None:
        for idx, hard_case in enumerate(HARD_CASE_TYPES):
            first = generate_revision_sample(
                board_seed=510_000 + idx,
                sample_seed=idx + 3,
                hard_case=hard_case,
                width=320,
                height=240,
            )
            second = generate_revision_sample(
                board_seed=510_000 + idx,
                sample_seed=idx + 3,
                hard_case=hard_case,
                width=320,
                height=240,
            )
            np.testing.assert_array_equal(first.rev_a_image, second.rev_a_image)
            np.testing.assert_array_equal(first.rev_b_image, second.rev_b_image)
            np.testing.assert_array_equal(first.authorised_mask, second.authorised_mask)
            np.testing.assert_array_equal(first.defect_mask, second.defect_mask)
            self.assertEqual(first.eco.to_dict(), second.eco.to_dict())
            self.assertEqual(first.labels, second.labels)

        different_board = generate_revision_sample(
            board_seed=510_999,
            sample_seed=3,
            hard_case="correct_change",
            width=320,
            height=240,
        )
        baseline = generate_revision_sample(
            board_seed=510_000,
            sample_seed=3,
            hard_case="correct_change",
            width=320,
            height=240,
        )
        self.assertFalse(np.array_equal(different_board.rev_a_image, baseline.rev_a_image))

    def test_all_five_authorised_change_types_mask_and_eco_consistency(self) -> None:
        leaked_keys = {"verdict", "hard_case", "status", "eco_compliant", "has_unauthorised_defect"}
        for idx, change_type in enumerate(AUTHORISED_CHANGE_TYPES):
            sample = generate_revision_sample(
                board_seed=520_000 + idx,
                sample_seed=1,
                hard_case="correct_change",
                width=360,
                height=260,
                primary_change=change_type,
            )
            self.assertEqual(sample.labels["verdict"], "accept")
            self.assertTrue(sample.labels["eco_compliant"])
            self.assertFalse(sample.labels["has_unauthorised_defect"])
            self.assertEqual(int(np.count_nonzero(sample.defect_mask)), 0)
            self.assertTrue(set(np.unique(sample.authorised_mask)).issubset({0, 255}))
            self.assertGreater(int(np.count_nonzero(sample.authorised_mask)), 0)

            # In correct_change, every pixel difference between Rev-A and Rev-B
            # must match authorised_mask exactly.
            pixel_diff = np.any(sample.rev_b_image != sample.rev_a_image, axis=-1)
            np.testing.assert_array_equal(pixel_diff, sample.authorised_mask > 0)

            # Every modified pixel must lie within at least one ECO entry bbox.
            in_any_box = np.zeros_like(pixel_diff)
            self.assertEqual(sample.eco.entries[0].change_type, change_type)
            for entry in sample.eco.entries:
                x0, y0, x1, y1 = entry.bbox
                in_any_box[y0 : y1 + 1, x0 : x1 + 1] = True
                self.assertIn(entry.designator, entry.description)
            self.assertTrue(np.all(pixel_diff <= in_any_box))

            # Ensure no ground-truth label leakage inside input ECO JSON.
            eco_dict = sample.eco.to_dict()
            self.assertTrue(leaked_keys.isdisjoint(eco_dict.keys()))
            self.assertIn("REV-A to REV-B", str(eco_dict["natural_language"]))
            for raw_entry in eco_dict["entries"]:  # type: ignore[attr-defined]
                self.assertTrue(leaked_keys.isdisjoint(raw_entry.keys()))

    def test_partial_change_is_strict_pixel_subset_for_all_five_change_types(self) -> None:
        for idx, change_type in enumerate(AUTHORISED_CHANGE_TYPES):
            sample = generate_revision_sample(
                board_seed=530_000 + idx,
                sample_seed=2,
                hard_case="partial_change",
                width=360,
                height=260,
                primary_change=change_type,
            )
            self.assertEqual(sample.labels["verdict"], "reject")
            self.assertFalse(sample.labels["eco_compliant"])
            self.assertEqual(int(np.count_nonzero(sample.defect_mask)), 0)

            diff = np.any(sample.rev_b_image != sample.rev_a_image, axis=-1)
            auth = sample.authorised_mask > 0
            self.assertTrue(np.all(diff <= auth), msg=f"Partial overflow on {change_type}")
            ratio = int(np.count_nonzero(diff)) / max(1, int(np.count_nonzero(auth)))
            self.assertGreater(ratio, 0.08, msg=f"Partial change too empty for {change_type}")
            self.assertLess(ratio, 0.90, msg=f"Partial change too complete for {change_type}")

    def test_missing_authorised_change_leaves_omitted_entry_unchanged(self) -> None:
        sample = generate_revision_sample(
            board_seed=540_001,
            sample_seed=5,
            hard_case="missing_authorised_change",
            width=360,
            height=260,
        )
        self.assertEqual(sample.labels["verdict"], "reject")
        self.assertFalse(sample.labels["eco_compliant"])
        self.assertEqual(int(np.count_nonzero(sample.defect_mask)), 0)
        self.assertEqual(len(sample.eco.entries), 2)

        audits = {
            item["entry_id"]: item["status"]
            for item in sample.labels["eco_entry_audit"]  # type: ignore[attr-defined]
        }
        self.assertEqual(audits["ECO-01"], "applied")
        self.assertEqual(audits["ECO-02"], "missing")

        missing_entry = sample.eco.entries[1]
        x0, y0, x1, y1 = missing_entry.bbox
        np.testing.assert_array_equal(
            sample.rev_a_image[y0 : y1 + 1, x0 : x1 + 1],
            sample.rev_b_image[y0 : y1 + 1, x0 : x1 + 1],
        )
        self.assertGreater(
            int(np.count_nonzero(sample.authorised_mask[y0 : y1 + 1, x0 : x1 + 1])), 0
        )

    def test_defect_inside_vs_outside_authorised_for_all_four_defect_families(self) -> None:
        for idx, defect in enumerate(DEFECT_TYPES):
            inside = generate_revision_sample(
                board_seed=550_000 + idx,
                sample_seed=7,
                hard_case="defect_inside_authorised",
                width=360,
                height=260,
                defect_type=defect,
            )
            self.assertEqual(inside.labels["verdict"], "reject")
            self.assertTrue(inside.labels["eco_compliant"])
            self.assertTrue(inside.labels["has_unauthorised_defect"])
            self.assertTrue(inside.labels["defect_inside_authorised"])
            self.assertEqual(inside.labels["defect_type"], defect)
            self.assertGreater(int(np.count_nonzero(inside.defect_mask)), 0)
            overlap_in = int(
                np.count_nonzero((inside.defect_mask > 0) & (inside.authorised_mask > 0))
            )
            self.assertGreater(overlap_in, 0, msg=f"Expected inside overlap for {defect}")

            outside = generate_revision_sample(
                board_seed=550_100 + idx,
                sample_seed=7,
                hard_case="defect_outside_authorised",
                width=360,
                height=260,
                defect_type=defect,
            )
            self.assertEqual(outside.labels["verdict"], "reject")
            self.assertTrue(outside.labels["eco_compliant"])
            self.assertTrue(outside.labels["has_unauthorised_defect"])
            self.assertFalse(outside.labels["defect_inside_authorised"])
            self.assertEqual(outside.labels["defect_type"], defect)
            self.assertGreater(int(np.count_nonzero(outside.defect_mask)), 0)
            overlap_out = int(
                np.count_nonzero((outside.defect_mask > 0) & (outside.authorised_mask > 0))
            )
            self.assertEqual(overlap_out, 0, msg=f"Expected zero overlap outside for {defect}")

    def test_incomplete_and_wrong_note_hard_cases(self) -> None:
        inc = generate_revision_sample(
            board_seed=560_001,
            sample_seed=4,
            hard_case="incomplete_note",
            width=360,
            height=260,
        )
        self.assertEqual(inc.labels["verdict"], "reject")
        self.assertFalse(inc.labels["eco_compliant"])
        self.assertEqual(len(inc.eco.entries), 1)
        applied = inc.labels["applied_changes"]  # type: ignore[assignment]
        self.assertEqual(len(applied), 2)  # type: ignore[arg-type]
        diff = np.any(inc.rev_b_image != inc.rev_a_image, axis=-1)
        unlisted_pixels = int(np.count_nonzero(diff & (inc.authorised_mask == 0)))
        self.assertGreater(unlisted_pixels, 0)
        self.assertEqual(int(np.count_nonzero(inc.defect_mask)), 0)

        wrong_loc = generate_revision_sample(
            board_seed=560_002,
            sample_seed=4,
            hard_case="wrong_note",
            wrong_note_subtype="wrong_location",
            width=360,
            height=260,
        )
        self.assertEqual(wrong_loc.labels["verdict"], "reject")
        self.assertEqual(wrong_loc.labels["wrong_note_subtype"], "wrong_location")
        self.assertEqual(int(np.count_nonzero(wrong_loc.authorised_mask)), 0)
        listed_box = wrong_loc.eco.entries[0].bbox
        true_box = wrong_loc.labels["applied_changes"][0]["bbox"]  # type: ignore[index]
        self.assertEqual(box_iou(_bbox_dict(listed_box), _bbox_dict(true_box)), 0.0)
        wx0, wy0, wx1, wy1 = listed_box
        np.testing.assert_array_equal(
            wrong_loc.rev_a_image[wy0 : wy1 + 1, wx0 : wx1 + 1],
            wrong_loc.rev_b_image[wy0 : wy1 + 1, wx0 : wx1 + 1],
        )

        wrong_np = generate_revision_sample(
            board_seed=560_003,
            sample_seed=4,
            hard_case="wrong_note",
            wrong_note_subtype="not_present",
            width=360,
            height=260,
        )
        self.assertEqual(wrong_np.labels["verdict"], "reject")
        self.assertEqual(wrong_np.labels["wrong_note_subtype"], "not_present")
        self.assertEqual(int(np.count_nonzero(wrong_np.authorised_mask)), 0)
        np.testing.assert_array_equal(wrong_np.rev_a_image, wrong_np.rev_b_image)

    def test_split_disjointness_export_manifest_checksums_and_figure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pilot"
            summary = export_revision_dataset(
                out_dir,
                split_counts={"train": 14, "validation": 7, "test": 7},
                boards_per_split={"train": 4, "validation": 2, "test": 2},
                width=320,
                height=240,
            )
            self.assertEqual(summary["total_samples"], 28)
            self.assertTrue(summary["board_disjoint_across_splits"])
            self.assertTrue((out_dir / "DATASET_CARD.md").is_file())
            self.assertTrue((out_dir / "dataset_summary.json").is_file())

            with (out_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 28)

            boards_by_split: dict[str, set[str]] = {
                "train": set(),
                "validation": set(),
                "test": set(),
            }
            seeds_by_split: dict[str, set[str]] = {
                "train": set(),
                "validation": set(),
                "test": set(),
            }
            cases_by_split: dict[str, set[str]] = {
                "train": set(),
                "validation": set(),
                "test": set(),
            }
            for row in rows:
                sp = row["split"]
                sid = row["sample_id"]
                boards_by_split[sp].add(row["board_id"])
                seeds_by_split[sp].add(row["board_seed"])
                cases_by_split[sp].add(row["hard_case"])

                rev_a_p = out_dir / sp / "rev_a" / f"{sid}.png"
                eco_p = out_dir / sp / "eco" / f"{sid}.json"
                lbl_p = out_dir / sp / "labels" / f"{sid}.json"
                self.assertEqual(
                    hashlib.sha256(rev_a_p.read_bytes()).hexdigest(), row["rev_a_sha256"]
                )
                self.assertEqual(
                    hashlib.sha256(eco_p.read_bytes()).hexdigest(), row["eco_sha256"]
                )
                self.assertEqual(
                    hashlib.sha256(lbl_p.read_bytes()).hexdigest(), row["labels_sha256"]
                )
                eco_payload = json.loads(eco_p.read_text(encoding="utf-8"))
                self.assertIn("entries", eco_payload)
                self.assertIn("natural_language", eco_payload)

            self.assertFalse(boards_by_split["train"] & boards_by_split["validation"])
            self.assertFalse(boards_by_split["train"] & boards_by_split["test"])
            self.assertFalse(boards_by_split["validation"] & boards_by_split["test"])
            self.assertFalse(seeds_by_split["train"] & seeds_by_split["validation"])
            self.assertFalse(seeds_by_split["train"] & seeds_by_split["test"])
            self.assertFalse(seeds_by_split["validation"] & seeds_by_split["test"])
            for sp in ("train", "validation", "test"):
                self.assertEqual(cases_by_split[sp], set(HARD_CASE_TYPES))

            fig_path = Path(tmp) / "figure.png"
            fig_meta = create_revision_sample_figure(fig_path, width=320, height=240)
            self.assertTrue(fig_path.is_file())
            self.assertEqual(len(fig_meta["rows"]), 7)  # type: ignore[arg-type]
            with Image.open(fig_path) as img:
                self.assertEqual(img.size, (fig_meta["width"], fig_meta["height"]))

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_revision_sample(width=200, height=150)
        with self.assertRaises(ValueError):
            generate_revision_sample(hard_case="bogus")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            export_revision_dataset(Path("/tmp/unused"), split_counts={"train": 5})


if __name__ == "__main__":
    unittest.main()
