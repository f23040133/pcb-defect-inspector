import unittest

import numpy as np

from pcb_defect_inspector.metrics import aupro, pro_curve


def _square_masks(count: int, size: int = 128) -> list[np.ndarray]:
    masks = []
    for index in range(count):
        mask = np.zeros((size, size), dtype=bool)
        top = 10 + (index * 7) % 80
        mask[top : top + 20, 30 : 30 + 25] = True
        masks.append(mask)
    return masks


class AuproTests(unittest.TestCase):
    def test_random_scores_give_about_max_fpr_over_two(self):
        rng = np.random.default_rng(0)
        masks = _square_masks(20)
        heatmaps = [rng.random(mask.shape) for mask in masks]
        self.assertAlmostEqual(aupro(heatmaps, masks), 0.15, delta=0.01)

    def test_random_scores_with_other_max_fpr(self):
        rng = np.random.default_rng(1)
        masks = _square_masks(10)
        heatmaps = [rng.random(mask.shape) for mask in masks]
        self.assertAlmostEqual(aupro(heatmaps, masks, max_fpr=0.1), 0.05, delta=0.01)

    def test_perfect_scores_give_one(self):
        masks = _square_masks(8)
        heatmaps = [mask.astype(np.float32) for mask in masks]
        self.assertAlmostEqual(aupro(heatmaps, masks), 1.0, places=6)

    def test_normal_images_with_false_positives_lower_aupro(self):
        masks = _square_masks(6)
        heatmaps = [mask.astype(np.float32) * 0.9 for mask in masks]
        clean = aupro(heatmaps, masks)
        normal_mask = np.zeros((128, 128), dtype=bool)
        noisy_normal = np.zeros((128, 128), dtype=np.float32)
        noisy_normal[:64, :] = 1.0  # strong false positives on a defect-free image
        with_normal = aupro(heatmaps + [noisy_normal], masks + [normal_mask])
        self.assertAlmostEqual(clean, 1.0, places=6)
        self.assertLess(with_normal, clean)

    def test_tail_does_not_jump_to_full_overlap(self):
        # Old implementation extended the last segment to PRO=1.0 at max_fpr.
        # A curve that never exceeds PRO 0.5 below max_fpr must stay <= 0.5.
        rng = np.random.default_rng(3)
        masks = _square_masks(10)
        heatmaps = []
        for mask in masks:
            heat = rng.random(mask.shape) * 0.5
            region = np.argwhere(mask)
            half = region[: len(region) // 2]
            heat[half[:, 0], half[:, 1]] = 1.0  # half of each region is perfectly detected
            heat[mask & (heat < 1.0)] = 0.0  # the other half scores below every normal pixel
            heatmaps.append(heat)
        self.assertLessEqual(aupro(heatmaps, masks), 0.5 + 1e-6)

    def test_curve_is_sorted_and_has_endpoints(self):
        rng = np.random.default_rng(2)
        masks = _square_masks(3)
        fpr, pro = pro_curve([rng.random(m.shape) for m in masks], masks)
        self.assertEqual((fpr[0], pro[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], pro[-1]), (1.0, 1.0))
        self.assertTrue(np.all(np.diff(fpr) >= 0))

    def test_rejects_too_few_thresholds_and_bad_inputs(self):
        masks = _square_masks(2)
        heatmaps = [m.astype(float) for m in masks]
        with self.assertRaises(ValueError):
            aupro(heatmaps, masks, threshold_count=64)
        with self.assertRaises(ValueError):
            aupro(heatmaps, masks[:1])
        with self.assertRaises(ValueError):
            aupro([np.zeros((4, 4))], [np.zeros((4, 4), dtype=bool)])


if __name__ == "__main__":
    unittest.main()
