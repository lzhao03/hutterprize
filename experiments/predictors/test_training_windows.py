import unittest

import numpy as np
import torch

from experiments.predictors.conditional_trial import conditional_loss
from experiments.predictors.training_windows import dense_window_batch


class TestDenseWindowBatch(unittest.TestCase):
    def packed(self):
        data = bytes([10, 11, 12, 13, 14, 15])
        tags = np.array([-1, 11, 0, -1, 0, -1], dtype=np.int64)
        return dense_window_batch(data, tags, [0, 2, 5], 4)

    def test_exact_inputs_targets_tags_and_chosen(self):
        x, y, tg, chosen = self.packed()
        np.testing.assert_array_equal(
            y,
            np.array(
                [
                    [10, -100, -100, -100],
                    [10, 11, 12, -100],
                    [12, 13, 14, 15],
                ]
            ),
        )
        np.testing.assert_array_equal(
            x,
            np.array(
                [
                    [0, 0, 0, 0],
                    [0, 10, 11, 0],
                    [11, 12, 13, 14],
                ],
                dtype=np.uint8,
            ),
        )
        np.testing.assert_array_equal(
            tg,
            np.array(
                [
                    [-1, -1, -1, -1],
                    [-1, 11, 0, -1],
                    [0, -1, 0, -1],
                ]
            ),
        )
        np.testing.assert_array_equal(chosen, np.array([0, 0, 1, 2, 2, 3, 4, 5]))

    def test_last_row_real_target_gradients_and_excluded_guess(self):
        _, y, tg, _ = self.packed()
        logits = torch.zeros((1, 4, 256), dtype=torch.float32, requires_grad=True)
        loss = conditional_loss(
            logits,
            torch.from_numpy(y[2:3]),
            torch.from_numpy(tg[2:3]),
        )
        loss.backward()
        grad = logits.grad[0]
        for position, target in enumerate((12, 13, 14, 15)):
            self.assertNotEqual(float(grad[position, target]), 0.0)
        self.assertEqual(float(grad[0, 0]), 0.0)
        self.assertEqual(float(grad[2, 0]), 0.0)

    def test_middle_row_hit_and_padding_have_zero_logit_gradients(self):
        _, y, tg, _ = self.packed()
        logits = torch.zeros((1, 4, 256), dtype=torch.float32, requires_grad=True)
        loss = conditional_loss(
            logits,
            torch.from_numpy(y[1:2]),
            torch.from_numpy(tg[1:2]),
        )
        loss.backward()
        grad = logits.grad[0]
        self.assertNotEqual(float(grad[0, 10]), 0.0)
        self.assertTrue(torch.all(grad[1] == 0))
        self.assertNotEqual(float(grad[2, 12]), 0.0)
        self.assertTrue(torch.all(grad[3] == 0))

    def test_out_of_bounds_and_repeated_anchors(self):
        data = bytes([10, 11, 12, 13, 14, 15])
        tags = np.array([-1, 11, 0, -1, 0, -1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "invalid training window"):
            dense_window_batch(data, tags, [0, 6], 4)
        with self.assertRaisesRegex(ValueError, "invalid training window"):
            dense_window_batch(data, tags, [-1, 2], 4)

        _, _, _, repeated = dense_window_batch(data, tags, [2, 2], 4)
        np.testing.assert_array_equal(repeated, np.array([0, 1, 2, 0, 1, 2]))


if __name__ == "__main__":
    unittest.main()
