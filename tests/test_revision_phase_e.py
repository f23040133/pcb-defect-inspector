"""Unit tests for Phase E: Patch-NCC outside head, NL-ECO parser, and uncertainty abstention."""

from __future__ import annotations

import unittest

import numpy as np

from pcb_defect_inspector.detector import _as_rgb_float
from pcb_defect_inspector.revision import (
    AUTHORISED_CHANGE_TYPES,
    generate_revision_sample,
    plan_revision_dataset_samples,
)
from pcb_defect_inspector.revision_phase_e import (
    SiameseECOVerifierV3,
    benchmark_revision_phase_e,
    evaluate_abstention_tradeoff,
    evaluate_nl_eco_parser,
    generate_free_text_eco_note,
    local_zncc_dissimilarity,
    outside_eco_patch_ncc_check,
    parse_free_text_eco,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class PhaseEPatchNCCAndNLECOTests(unittest.TestCase):
    def test_local_zncc_is_invariant_to_affine_lighting_and_flags_outside_defects(self) -> None:
        rng = np.random.default_rng(19)
        base = rng.uniform(0.15, 0.80, size=(80, 80, 3)).astype(np.float32)
        lit = np.clip(base * 0.88 + 0.09, 0.0, 1.0).astype(np.float32)
        dissim = local_zncc_dissimilarity(base, lit, radius=4, eps=0.012)
        self.assertLess(float(dissim[6:-6, 6:-6].max()), 0.05)

        clean = generate_revision_sample(
            board_seed=810_001, sample_seed=1, hard_case="correct_change", width=360, height=260
        )
        out_def = generate_revision_sample(
            board_seed=810_002,
            sample_seed=2,
            hard_case="defect_outside_authorised",
            defect_type="burn_mark",
            width=360,
            height=260,
        )
        flagged_ok, sc_ok, _, _ = outside_eco_patch_ncc_check(
            _as_rgb_float(clean.rev_a_image),
            _as_rgb_float(clean.rev_b_image),
            clean.eco.to_dict()["entries"],  # type: ignore[arg-type]
            threshold=0.16,
        )
        flagged_def, sc_def, _, mask_def = outside_eco_patch_ncc_check(
            _as_rgb_float(out_def.rev_a_image),
            _as_rgb_float(out_def.rev_b_image),
            out_def.eco.to_dict()["entries"],  # type: ignore[arg-type]
            threshold=0.16,
        )
        self.assertFalse(flagged_ok)
        self.assertLess(sc_ok, 0.05)
        self.assertTrue(flagged_def)
        self.assertGreater(sc_def, 0.16)
        self.assertGreater(int(np.count_nonzero((mask_def > 0) & (out_def.defect_mask > 0))), 0)

    def test_free_text_eco_generation_and_fuzzy_parsing_across_all_change_types(self) -> None:
        for idx, ctype in enumerate(AUTHORISED_CHANGE_TYPES):
            sample = generate_revision_sample(
                board_seed=820_000 + idx,
                sample_seed=idx + 1,
                hard_case="correct_change",
                primary_change=ctype,
                width=400,
                height=300,
            )
            note = generate_free_text_eco_note(
                sample.eco, image_shape=sample.rev_a_image.shape[:2], seed=50 + idx
            )
            parsed, confs = parse_free_text_eco(
                note,
                sample.rev_a_image.shape[:2],
                rev_a=sample.rev_a_image,
                rev_b=sample.rev_b_image,
            )
            self.assertEqual(len(parsed["entries"]), len(sample.eco.entries))
            self.assertEqual(parsed["entries"][0]["change_type"], ctype)
            for eid, conf in confs.items():
                self.assertGreater(conf, 0.0)
                self.assertLessEqual(conf, 1.0)
                self.assertTrue(eid.startswith("ECO-"))

        # Explicit messy technician note with typos + quadrant hint
        messy = "Tech ECO (2 items): pls populat U3 box ~[40, 50, 110, 120] / rerout NET-R2 in top-right quadrant"
        parsed_m, confs_m = parse_free_text_eco(messy, (300, 400))
        self.assertEqual(len(parsed_m["entries"]), 2)
        self.assertEqual(parsed_m["entries"][0]["change_type"], "component_added")
        self.assertEqual(parsed_m["entries"][1]["change_type"], "trace_reroute")
        self.assertEqual(parsed_m["entries"][0]["bbox"], [40, 50, 110, 120])
        self.assertGreater(confs_m["ECO-01"], confs_m["ECO-02"])

        empty_p, empty_c = parse_free_text_eco("ECO note: no board changes.", (300, 400))
        self.assertEqual(empty_p["entries"], [])
        self.assertEqual(empty_c, {})

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_siamese_v3_uncertainty_abstention_and_phase_e_protocol(self) -> None:
        splits = plan_revision_dataset_samples(
            split_counts={"train": 21, "validation": 7, "test": 7},
            boards_per_split={"train": 3, "validation": 2, "test": 2},
            width=320,
            height=240,
        )
        train_s = [s for s in splits if s.split == "train"]
        val_s = [s for s in splits if s.split == "validation"]
        test_s = [s for s in splits if s.split == "test"]

        v3 = SiameseECOVerifierV3(epochs=2, augment_copies=1, seed=7).fit(train_s)
        u_struct = v3.predict_with_uncertainty(
            test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict()
        )
        self.assertIn(u_struct.tri_verdict, ("accept", "reject", "needs_human_review"))
        self.assertGreaterEqual(u_struct.board_confidence, 0.0)
        self.assertLessEqual(u_struct.board_confidence, 1.0)
        self.assertGreaterEqual(u_struct.outside_confidence, 0.5)

        note = generate_free_text_eco_note(
            test_s[0].eco, image_shape=test_s[0].rev_a_image.shape[:2], seed=123
        )
        u_nl = v3.predict_with_uncertainty(
            test_s[0].rev_a_image, test_s[0].rev_b_image, free_text_note=note
        )
        self.assertIn(u_nl.tri_verdict, ("accept", "reject", "needs_human_review"))
        self.assertTrue(len(u_nl.parse_confidences) >= 1)

        # Force abstention with high threshold
        v3.abstain_threshold = 0.999
        u_abs = v3.predict_with_uncertainty(
            test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict()
        )
        self.assertEqual(u_abs.tri_verdict, "needs_human_review")

        parser_stats = evaluate_nl_eco_parser(test_s)
        self.assertGreaterEqual(parser_stats["change_type_accuracy"], 0.8)

        ab_stats = evaluate_abstention_tradeoff(test_s, v3, n_bootstrap=15, seed=7)
        self.assertIn("cov_80", ab_stats["coverage_curve"])
        self.assertIn("cov_90", ab_stats["coverage_curve"])
        self.assertIn("aurc", ab_stats)

        with self.assertRaises(ValueError):
            benchmark_revision_phase_e(
                train_samples=train_s,
                validation_samples=val_s,
                test_samples=train_s[:2],
                n_bootstrap=10,
            )


if __name__ == "__main__":
    unittest.main()
