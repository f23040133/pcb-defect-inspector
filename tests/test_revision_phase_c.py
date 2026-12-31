"""Unit tests for Phase C registration and feature-space ECO-conditioned verifiers."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from pcb_defect_inspector.alignment import detect_corner_fiducials, register_to_reference
from pcb_defect_inspector.features import PatchFeatures
from pcb_defect_inspector.revision import generate_revision_sample, plan_revision_dataset_samples
from pcb_defect_inspector.revision_features import (
    PERTURBATION_LEVELS,
    DinoV2ECOVerifier,
    SiameseECOVerifier,
    benchmark_revision_phase_c,
    build_siamese_eco_net,
    perturb_and_register_samples,
    photometric_normalise,
    shift_tolerant_rgb_diff,
)
from pcb_defect_inspector.transforms import AugmentationConfig, augment_pair

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class _FakeTokenExtractor:
    """Fast deterministic 8x8x16 patch-token extractor for CI tests without ONNX weights."""

    def extract(self, image: np.ndarray) -> PatchFeatures:
        arr = np.asarray(image)[..., :3]
        resized = np.asarray(
            Image.fromarray(arr.astype(np.uint8)).resize((16, 16), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        # 8x8 grid of 2x2x3 = 12-D local RGB blocks + 4 gradient/summary dims -> 16-D tokens
        blocks = resized.reshape(8, 2, 8, 2, 3).transpose(0, 2, 1, 3, 4).reshape(8, 8, 12)
        mean_rgb = blocks.reshape(8, 8, 4, 3).mean(axis=2)
        std_lum = blocks.std(axis=2, keepdims=True)
        tokens = np.concatenate([blocks, mean_rgb, std_lum], axis=2).astype(np.float32)
        return PatchFeatures(values=tokens, patch_size=8, image_shape=arr.shape[:2])


class PhaseCRegistrationAndFeatureTests(unittest.TestCase):
    def test_fiducial_homography_recovers_rotation_shift_and_perspective(self) -> None:
        sample = generate_revision_sample(
            board_seed=710_001, sample_seed=1, hard_case="correct_change", width=480, height=360
        )
        ref_pts = detect_corner_fiducials(sample.rev_a_image)
        self.assertIsNotNone(ref_pts)
        assert ref_pts is not None
        self.assertEqual(len(ref_pts), 4)

        cfg = AugmentationConfig(
            brightness=1.08,
            contrast=0.92,
            noise_std=3.0,
            translate_x=3,
            translate_y=-2,
            rotation_degrees=1.1,
            perspective=0.015,
            seed=99,
        )
        warped, warped_mask = augment_pair(sample.rev_b_image, sample.authorised_mask, cfg)
        reg_img, reg_mask, info = register_to_reference(
            warped, sample.rev_a_image, mask=warped_mask, method="auto"
        )
        self.assertEqual(info["method"], "fiducial_homography")
        self.assertIsNotNone(reg_mask)
        self.assertEqual(reg_img.shape, sample.rev_a_image.shape)
        self.assertIsNotNone(info["fiducial_residual_px"])
        self.assertLess(float(info["fiducial_residual_px"]), 0.4)  # type: ignore[arg-type]

    def test_rotation_phase_fallback_recovers_known_rotation_and_shift(self) -> None:
        sample = generate_revision_sample(
            board_seed=710_002, sample_seed=2, hard_case="correct_change", width=400, height=300
        )
        cfg = AugmentationConfig(
            translate_x=2,
            translate_y=-2,
            rotation_degrees=0.8,
            seed=12,
        )
        warped, _ = augment_pair(sample.rev_b_image, sample.defect_mask, cfg)
        reg_img, _, info = register_to_reference(
            warped, sample.rev_a_image, method="rotation_phase"
        )
        self.assertEqual(info["method"], "rotation_phase_correlation")
        self.assertEqual(reg_img.shape, sample.rev_a_image.shape)
        self.assertAlmostEqual(float(info["angle_deg"]), -0.8, delta=0.15)  # type: ignore[arg-type]
        self.assertIsNotNone(info["fiducial_residual_px"])
        self.assertLess(float(info["fiducial_residual_px"]), 0.5)  # type: ignore[arg-type]

    def test_photometric_normalisation_and_shift_tolerant_diff(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.uniform(0.15, 0.85, size=(64, 64, 3)).astype(np.float32)
        b_lit = np.clip(a * 1.12 - 0.05, 0.0, 1.0).astype(np.float32)
        b_norm = photometric_normalise(b_lit, a)
        self.assertLess(float(np.abs(b_norm - a).mean()), 0.015)

        # 1-px shifted edge produces zero shift-tolerant diff in the interior
        edge = np.zeros((40, 40, 3), dtype=np.float32)
        edge[:, 20:] = 1.0
        shifted = np.roll(edge, 1, axis=1)
        st = shift_tolerant_rgb_diff(edge, shifted, radius=1)
        self.assertEqual(float(st[2:-2, 2:-2].max()), 0.0)

    def test_dinov2_eco_verifier_shapes_determinism_and_phase_c_protocol(self) -> None:
        splits = plan_revision_dataset_samples(
            split_counts={"train": 21, "validation": 7, "test": 7},
            boards_per_split={"train": 3, "validation": 2, "test": 2},
            width=320,
            height=240,
        )
        train_s = [s for s in splits if s.split == "train"]
        val_s = [s for s in splits if s.split == "validation"]
        test_s = [s for s in splits if s.split == "test"]

        ext = _FakeTokenExtractor()
        v1 = DinoV2ECOVerifier(extractor=ext, augment_copies=0, seed=5).fit(train_s)
        v2 = DinoV2ECOVerifier(extractor=ext, augment_copies=0, seed=5).fit(train_s)

        p1 = v1.predict(test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict())
        p2 = v2.predict(test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict())
        self.assertEqual(p1.verdict, p2.verdict)
        self.assertEqual(p1.score, p2.score)
        self.assertEqual(p1.anomaly_map.shape, test_s[0].rev_a_image.shape[:2])
        self.assertEqual(p1.predicted_defect_mask.shape, test_s[0].rev_a_image.shape[:2])

        # Verify board-leakage guard rejects overlapping boards
        with self.assertRaises(ValueError):
            benchmark_revision_phase_c(
                train_samples=train_s,
                validation_samples=val_s,
                test_samples=train_s[:2],
                dino_extractor=ext,
                include_siamese_cnn=False,
                n_bootstrap=10,
            )

        report = benchmark_revision_phase_c(
            train_samples=train_s,
            validation_samples=val_s,
            test_samples=test_s,
            dino_extractor=ext,
            include_siamese_cnn=False,
            n_bootstrap=15,
            seed=5,
        )
        self.assertTrue(report["protocol"]["board_disjoint_across_splits"])
        self.assertIn("dinov2_eco_v2", report["aligned_test_results"])
        for sev in ("mild", "medium", "hard"):
            self.assertIn(sev, report["perturbed_test_results"])
            self.assertIn("fiducial_homography", report["perturbed_test_results"][sev])
            self.assertIn("legacy_int_phase", report["perturbed_test_results"][sev])
            self.assertIsNotNone(
                report["perturbed_test_results"][sev]["fiducial_homography"]["registration_stats"][
                    "mean_fiducial_residual_px"
                ]
            )

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_siamese_eco_verifier_shapes_and_determinism(self) -> None:
        assert torch is not None
        net = build_siamese_eco_net()
        dummy_x = torch.zeros((2, 7, 48, 48), dtype=torch.float32)
        dummy_t = torch.tensor([0, 3], dtype=torch.long)
        out = net(dummy_x, dummy_t)
        self.assertEqual(tuple(out.shape), (2, 5))

        splits = plan_revision_dataset_samples(
            split_counts={"train": 14, "validation": 7, "test": 7},
            boards_per_split={"train": 2, "validation": 2, "test": 2},
            width=320,
            height=240,
        )
        train_s = [s for s in splits if s.split == "train"]
        test_s = [s for s in splits if s.split == "test"]
        m1 = SiameseECOVerifier(epochs=2, augment_copies=1, seed=13).fit(train_s)
        m2 = SiameseECOVerifier(epochs=2, augment_copies=1, seed=13).fit(train_s)
        p1 = m1.predict(test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict())
        p2 = m2.predict(test_s[0].rev_a_image, test_s[0].rev_b_image, test_s[0].eco.to_dict())
        self.assertEqual(p1.verdict, p2.verdict)
        self.assertEqual(p1.score, p2.score)
        self.assertEqual(p1.predicted_defect_mask.shape, test_s[0].rev_a_image.shape[:2])

        # Verify perturb_and_register_samples runs cleanly on medium severity
        reg_s, stats = perturb_and_register_samples(
            test_s[:2], PERTURBATION_LEVELS["medium"], registration="fiducial_homography"
        )
        self.assertEqual(len(reg_s), 2)
        self.assertLess(float(stats["mean_fiducial_residual_px"]), 0.5)


if __name__ == "__main__":
    unittest.main()
