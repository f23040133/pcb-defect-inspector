import unittest

import numpy as np

from pcb_defect_inspector.synthetic import DEFECT_TYPES, generate_pcb


class SyntheticPCBTests(unittest.TestCase):
    def test_generation_is_deterministic(self) -> None:
        first = generate_pcb(seed=7, defect="scratch")
        second = generate_pcb(seed=7, defect="scratch")
        np.testing.assert_array_equal(first.image, second.image)
        np.testing.assert_array_equal(first.mask, second.mask)

    def test_normal_board_has_empty_mask(self) -> None:
        sample = generate_pcb(seed=11)
        self.assertEqual(sample.image.shape, (480, 640, 3))
        self.assertEqual(sample.mask.shape, (480, 640))
        self.assertEqual(int(np.count_nonzero(sample.mask)), 0)
        self.assertIsNone(sample.metadata["defect_bbox"])

    def test_each_defect_has_a_mask(self) -> None:
        for defect in DEFECT_TYPES:
            with self.subTest(defect=defect):
                sample = generate_pcb(seed=19, defect=defect)
                self.assertGreater(int(np.count_nonzero(sample.mask)), 100)
                self.assertIsNotNone(sample.metadata["defect_bbox"])

    def test_invalid_defect_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_pcb(defect="unknown")  # type: ignore[arg-type]

    def test_small_board_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_pcb(width=100, height=100)


if __name__ == "__main__":
    unittest.main()
