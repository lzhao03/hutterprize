import unittest

import numpy as np
import torch

from corpus import ByteSlice, slice_bounds


class TestSliceBounds(unittest.TestCase):
    def test_full_bounds(self):
        self.assertEqual(
            slice_bounds(1_000_000_000, 0, None, 64),
            (0, 990_000_000, 1_000_000_000),
        )

    def test_interior_bounds(self):
        self.assertEqual(
            slice_bounds(1_000_000_000, 200, 10, 64),
            (200_000_000, 209_900_000, 210_000_000),
        )

    def test_reject_invalid_bounds(self):
        cases = {
            "overshoot": (1_000_000_000, 999, 2, 64),
            "zero": (1_000_000_000, 200, 0, 64),
            "negative slice": (1_000_000_000, 200, -1, 64),
            "negative offset": (1_000_000_000, -1, 1, 64),
            "too short": (100, 0, None, 1),
        }
        for name, arguments in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                slice_bounds(*arguments)


class TestByteSliceBatch(unittest.TestCase):
    def test_single_possible_train_and_validation_windows(self):
        data = ByteSlice.__new__(ByteSlice)
        data.raw = np.arange(10, dtype=np.uint8)
        data.split = 5
        data.context = 4

        rng = np.random.default_rng(0)
        x, y = data.batch(
            validation=False, rng=rng, batch_size=1, device=torch.device("cpu")
        )
        self.assertEqual(x.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(y.tolist(), [[1, 2, 3, 4]])

        x, y = data.batch(
            validation=True, rng=rng, batch_size=1, device=torch.device("cpu")
        )
        self.assertEqual(x.tolist(), [[5, 6, 7, 8]])
        self.assertEqual(y.tolist(), [[6, 7, 8, 9]])


if __name__ == "__main__":
    unittest.main()
