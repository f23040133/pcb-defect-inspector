import unittest
from pathlib import Path

from pcb_defect_inspector.protocol import (
    bootstrap_box_metrics_ci,
    bootstrap_ci,
    box_iou,
    deeppcb_group_id,
    deeppcb_group_overlap,
    match_box_pairs,
    match_boxes,
    precision_recall_f1,
    split_by_group,
)


class ProtocolTests(unittest.TestCase):
    def test_box_iou_and_greedy_matching(self):
        a = {"x_min": 10, "y_min": 10, "x_max": 19, "y_max": 19}
        b = {"x_min": 10, "y_min": 10, "x_max": 19, "y_max": 19}
        c = {"x_min": 15, "y_min": 10, "x_max": 24, "y_max": 19}
        self.assertAlmostEqual(box_iou(a, b), 1.0)
        # 5x10 / (100 + 100 - 50) = 50 / 150 = 1/3
        self.assertAlmostEqual(box_iou(a, c), 1.0 / 3.0)

        # Two predictions competing for one ground-truth box: only best IoU matches.
        pairs = match_box_pairs([c, b], [a], iou_threshold=0.33)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][0], 1)
        self.assertEqual(pairs[0][1], 0)
        tp, matched = match_boxes([c, b], [a], iou_threshold=0.33)
        self.assertEqual(tp, 1)
        self.assertEqual(matched, {0})

    def test_precision_recall_f1(self):
        m = precision_recall_f1(8, 2, 2)
        self.assertEqual(m, {"precision": 0.8, "recall": 0.8, "f1": 0.8})
        self.assertEqual(precision_recall_f1(0, 0, 0)["f1"], 0.0)

    def test_split_by_group_keeps_groups_disjoint(self):
        items = [
            Path(f"PCBData/group{g:05d}/{g:05d}/{i}_test.jpg")
            for g in (1, 2, 3, 4, 5)
            for i in range(4)
        ]
        train, val = split_by_group(items, group_key=deeppcb_group_id, val_fraction=0.2)
        self.assertTrue(train and val)
        train_groups = {deeppcb_group_id(p) for p in train}
        val_groups = {deeppcb_group_id(p) for p in val}
        self.assertEqual(train_groups & val_groups, set())
        self.assertEqual(len(train) + len(val), len(items))

    def test_group_overlap_report(self):
        train_paths = [Path("PCBData/group00041/00041/a_test.jpg"), Path("PCBData/group12000/12000/b_test.jpg")]
        test_paths = [Path("PCBData/group00041/00041/c_test.jpg")]
        overlap = deeppcb_group_overlap(train_paths, test_paths)
        self.assertEqual(overlap["shared_groups"], ["group00041"])
        self.assertTrue(overlap["all_test_groups_seen_in_trainval"])

    def test_bootstrap_ci_and_box_metrics_ci(self):
        rows = [1.0, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.5, 0.5, 1.0]
        ci = bootstrap_ci(rows, lambda xs: sum(xs) / len(xs), n_resamples=200, seed=7)
        self.assertLessEqual(ci["ci_low"], ci["point"])
        self.assertLessEqual(ci["point"], ci["ci_high"])

        counts = [(4, 1, 1), (5, 0, 1), (3, 2, 0), (4, 1, 2), (5, 1, 0)]
        box_ci = bootstrap_box_metrics_ci(counts, n_resamples=200, seed=7)
        for metric in ("precision", "recall", "f1"):
            self.assertLessEqual(box_ci[metric]["ci_low"], box_ci[metric]["point"])
            self.assertLessEqual(box_ci[metric]["point"], box_ci[metric]["ci_high"])


if __name__ == "__main__":
    unittest.main()
