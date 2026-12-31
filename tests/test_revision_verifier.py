"""Unit tests for Phase B revision baselines and ECO-conditioned verifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pcb_defect_inspector.detector import _as_rgb_float
from pcb_defect_inspector.revision import (
    export_revision_dataset,
    generate_revision_sample,
    plan_revision_dataset_samples,
)
from pcb_defect_inspector.revision_verifier import (
    ECOConditionedVerifier,
    MaskingPlusStrictInsideBaseline,
    NoNoteReferenceBaseline,
    SimpleECOMaskingBaseline,
    benchmark_revision_phase_b,
    extract_entry_compliance_features,
    load_revision_split,
    perturb_and_align_samples,
    run_revision_phase_b_from_dir,
)


class RevisionVerifierTests(unittest.TestCase):
    def test_baselines_behaviour_on_canonical_cases(self) -> None:
        correct = generate_revision_sample(
            board_seed=510_001,
            sample_seed=1,
            hard_case="correct_change",
            width=360,
            height=260,
            primary_change="component_added",
        )
        inside_def = generate_revision_sample(
            board_seed=510_002,
            sample_seed=2,
            hard_case="defect_inside_authorised",
            width=360,
            height=260,
            primary_change="trace_reroute",
            defect_type="burn_mark",
        )
        outside_def = generate_revision_sample(
            board_seed=510_003,
            sample_seed=3,
            hard_case="defect_outside_authorised",
            width=360,
            height=260,
            primary_change="silkscreen_changed",
            defect_type="solder_bridge",
        )
        missing = generate_revision_sample(
            board_seed=510_004,
            sample_seed=4,
            hard_case="missing_authorised_change",
            width=360,
            height=260,
        )
        wrong_np = generate_revision_sample(
            board_seed=510_005,
            sample_seed=5,
            hard_case="wrong_note",
            wrong_note_subtype="not_present",
            width=360,
            height=260,
        )

        # 1a: No-note reference detector false-alarms on authorised changes and misses not_present
        b1a = NoNoteReferenceBaseline(threshold=0.18)
        self.assertEqual(
            b1a.predict(correct.rev_a_image, correct.rev_b_image, correct.eco.to_dict()).verdict,
            "reject",
        )
        self.assertEqual(
            b1a.predict(wrong_np.rev_a_image, wrong_np.rev_b_image, wrong_np.eco.to_dict()).verdict,
            "accept",
        )

        # 1b: Simple ECO masking accepts correct_change and catches outside_def,
        # but is blind to inside_def and missing/wrong_not_present
        b1b = SimpleECOMaskingBaseline(threshold=0.18, pad=2)
        self.assertEqual(
            b1b.predict(correct.rev_a_image, correct.rev_b_image, correct.eco.to_dict()).verdict,
            "accept",
        )
        self.assertEqual(
            b1b.predict(
                outside_def.rev_a_image, outside_def.rev_b_image, outside_def.eco.to_dict()
            ).verdict,
            "reject",
        )
        self.assertEqual(
            b1b.predict(
                inside_def.rev_a_image, inside_def.rev_b_image, inside_def.eco.to_dict()
            ).verdict,
            "accept",
        )
        # Keep only the missing entry so no applied entry exists; masking stays blind
        only_missing_eco = {
            **missing.eco.to_dict(),
            "entries": [missing.eco.entries[0].to_dict(), missing.eco.entries[1].to_dict()],
        }
        self.assertEqual(
            b1b.predict(missing.rev_a_image, missing.rev_b_image, only_missing_eco).verdict,
            "accept",
        )

        # 1c: Strict inside baseline catches outside defect and triggers inside when threshold is low
        b1c_high = MaskingPlusStrictInsideBaseline(outside_threshold=0.18, inside_threshold=0.95)
        self.assertEqual(
            b1c_high.predict(
                correct.rev_a_image, correct.rev_b_image, correct.eco.to_dict()
            ).verdict,
            "accept",
        )
        b1c_low = MaskingPlusStrictInsideBaseline(outside_threshold=0.18, inside_threshold=0.20)
        pred_low = b1c_low.predict(
            inside_def.rev_a_image, inside_def.rev_b_image, inside_def.eco.to_dict()
        )
        self.assertEqual(pred_low.verdict, "reject")
        self.assertIn("strict_inside_spike", pred_low.reasons)

    def test_entry_compliance_features_and_unfitted_guards(self) -> None:
        sample = generate_revision_sample(
            board_seed=515_001,
            sample_seed=1,
            hard_case="missing_authorised_change",
            width=320,
            height=240,
        )
        rgb_a = _as_rgb_float(sample.rev_a_image)
        rgb_b = _as_rgb_float(sample.rev_b_image)
        feat_applied = extract_entry_compliance_features(rgb_a, rgb_b, sample.eco.entries[0].bbox)
        feat_missing = extract_entry_compliance_features(rgb_a, rgb_b, sample.eco.entries[1].bbox)
        self.assertEqual(feat_applied.shape, (22,))
        self.assertTrue(np.all(np.isfinite(feat_applied)))
        self.assertGreater(float(feat_applied[0]), 0.05)
        self.assertEqual(float(feat_missing[0]), 0.0)

        verifier = ECOConditionedVerifier()
        with self.assertRaises(RuntimeError):
            verifier.predict(sample.rev_a_image, sample.rev_b_image, sample.eco.to_dict())
        with self.assertRaises(ValueError):
            verifier.fit([])

    def test_eco_conditioned_verifier_learns_bidirectional_checks(self) -> None:
        splits = plan_revision_dataset_samples(
            split_counts={"train": 35, "validation": 14, "test": 14},
            boards_per_split={"train": 7, "validation": 3, "test": 3},
            width=320,
            height=240,
        )
        train_s = [s for s in splits if s.split == "train"]
        verifier = ECOConditionedVerifier(coreset_size=48, seed=7).fit(train_s)

        # Evaluate on unseen board_seed=880_000+ samples
        clean_ok = generate_revision_sample(
            board_seed=880_001,
            sample_seed=1,
            hard_case="correct_change",
            width=320,
            height=240,
            primary_change="trace_reroute",
        )
        pred_ok = verifier.predict(
            clean_ok.rev_a_image, clean_ok.rev_b_image, clean_ok.eco.to_dict()
        )
        self.assertEqual(pred_ok.verdict, "accept")

        inside_burn = generate_revision_sample(
            board_seed=880_002,
            sample_seed=2,
            hard_case="defect_inside_authorised",
            width=320,
            height=240,
            primary_change="trace_reroute",
            defect_type="burn_mark",
        )
        pred_in = verifier.predict(
            inside_burn.rev_a_image, inside_burn.rev_b_image, inside_burn.eco.to_dict()
        )
        self.assertEqual(pred_in.verdict, "reject")
        overlap = int(
            np.count_nonzero(
                (pred_in.predicted_defect_mask > 0) & (inside_burn.defect_mask > 0)
            )
        )
        self.assertGreater(overlap, 0)

        missing = generate_revision_sample(
            board_seed=880_003,
            sample_seed=3,
            hard_case="missing_authorised_change",
            width=320,
            height=240,
        )
        pred_miss = verifier.predict(
            missing.rev_a_image, missing.rev_b_image, missing.eco.to_dict()
        )
        self.assertEqual(pred_miss.verdict, "reject")

        wrong_np = generate_revision_sample(
            board_seed=880_004,
            sample_seed=4,
            hard_case="wrong_note",
            wrong_note_subtype="not_present",
            width=320,
            height=240,
        )
        pred_wnp = verifier.predict(
            wrong_np.rev_a_image, wrong_np.rev_b_image, wrong_np.eco.to_dict()
        )
        self.assertEqual(pred_wnp.verdict, "reject")

    def test_board_leakage_guard_and_perturbation_helper(self) -> None:
        s1 = generate_revision_sample(
            board_seed=501_000, board_id="shared_board", split="train", width=320, height=240
        )
        s2 = generate_revision_sample(
            board_seed=501_001, board_id="val_board", split="validation", width=320, height=240
        )
        s3 = generate_revision_sample(
            board_seed=501_000, board_id="shared_board", split="test", width=320, height=240
        )
        with self.assertRaises(ValueError):
            benchmark_revision_phase_b(
                train_samples=[s1],
                validation_samples=[s2],
                test_samples=[s3],
                n_bootstrap=10,
                include_stress_test=False,
            )

        perturbed = perturb_and_align_samples([s1])
        self.assertEqual(len(perturbed), 1)
        self.assertEqual(perturbed[0].rev_b_image.shape, s1.rev_b_image.shape)

    def test_end_to_end_disk_export_load_and_phase_b_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rev_pilot"
            export_revision_dataset(
                root,
                split_counts={"train": 21, "validation": 7, "test": 7},
                boards_per_split={"train": 3, "validation": 2, "test": 2},
                width=320,
                height=240,
            )
            loaded_test = load_revision_split(root, "test")
            self.assertEqual(len(loaded_test), 7)

            report = run_revision_phase_b_from_dir(
                root, n_bootstrap=25, include_stress_test=True, seed=11
            )
            self.assertTrue(report["protocol"]["board_disjoint_across_splits"])
            self.assertEqual(report["protocol"]["threshold_selection_split"], "validation_only")
            for method_key in (
                "no_note_reference",
                "simple_eco_masking",
                "masking_plus_strict_inside",
                "eco_conditioned_v1",
            ):
                self.assertIn(method_key, report["frozen_test_results"])
                m_res = report["frozen_test_results"][method_key]
                self.assertIn("balanced_accuracy_ci", m_res["overall"])
                self.assertIn(
                    "correct_change_false_alarm_rate_ci", m_res["headline_metrics"]
                )
                self.assertIn(
                    "defect_inside_authorised_localisation_recall_ci",
                    m_res["headline_metrics"],
                )
                self.assertIn(
                    "missing_or_partial_detection_rate_ci", m_res["headline_metrics"]
                )
            self.assertIsNotNone(report["camera_perturbation_stress_test"])
            self.assertIn("provenance", report)


if __name__ == "__main__":
    unittest.main()
