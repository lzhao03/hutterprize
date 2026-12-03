import io
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from unittest.mock import patch

from experiments.byte_transformer.anvil2 import Anvil2
from experiments.byte_transformer.optimizers import make_optimizer

from .memorize import (
    build_xy,
    classification_sums,
    epoch_batches,
    objective_parts,
    parse_args,
)
from .model import HNet, smooth_scan


class TestEpochBatches(unittest.TestCase):
    def test_two_epochs_cover_indices_once_with_remainder(self):
        batches = list(epoch_batches(17, 2, 16, np.random.default_rng(42)))
        self.assertEqual(len(batches), 4)
        self.assertEqual(len(batches[0]), 16)
        self.assertEqual(len(batches[1]), 1)
        self.assertEqual(len(batches[2]), 16)
        self.assertEqual(len(batches[3]), 1)
        first_epoch = np.concatenate(batches[:2])
        second_epoch = np.concatenate(batches[2:])
        np.testing.assert_array_equal(np.sort(first_epoch), np.arange(17))
        np.testing.assert_array_equal(np.sort(second_epoch), np.arange(17))
        self.assertEqual(len(set(first_epoch)), 17)
        self.assertEqual(len(set(second_epoch)), 17)

    def test_same_seed_reproducible(self):
        first = list(epoch_batches(17, 2, 16, np.random.default_rng(7)))
        second = list(epoch_batches(17, 2, 16, np.random.default_rng(7)))
        self.assertEqual(len(first), len(second))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)


class TestPartialRows(unittest.TestCase):
    def test_build_xy_partial_row_padding_and_shift(self):
        x, y = build_xy(bytes(range(10)), 4, torch.device("cpu"))
        torch.testing.assert_close(
            y,
            torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, -100, -100]]),
        )
        torch.testing.assert_close(
            x,
            torch.tensor([[0, 0, 1, 2], [0, 4, 5, 6], [0, 8, 9, 0]]),
        )

    def test_batch_one_partial_epoch_steps(self):
        batches = list(epoch_batches(3, 1, 1, np.random.default_rng(42)))
        self.assertEqual(len(batches), 3)
        self.assertTrue(all(len(batch) == 1 for batch in batches))
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(3))

    def test_masked_minibatch_scoring_ignores_padded_logits(self):
        batch_y = torch.tensor([[5, 6, -100]])
        logits = torch.zeros(1, 3, 256)
        logits[0, 0, 5] = 3.0
        logits[0, 1, 6] = 2.0
        logits[0, 2, 7] = 1.0
        b = torch.tensor([[True, False, True]])
        base = classification_sums(logits, batch_y, b)
        changed_logits = logits.clone()
        changed_logits[0, 2] = torch.linspace(-100, 100, 256)
        changed = classification_sums(changed_logits, batch_y, b)
        for left, right in zip(base, changed):
            torch.testing.assert_close(left, right)
        ce, correct, boundary_count, valid_count = base
        self.assertEqual(int(valid_count), 2)
        self.assertEqual(int(correct), 2)
        self.assertEqual(int(boundary_count), 1)
        expected_ce = F.cross_entropy(logits[0, :2], batch_y[0, :2], reduction="sum")
        torch.testing.assert_close(ce, expected_ce)

    def test_masked_objective_ignores_padding_and_backward_batch_one(self):
        torch.manual_seed(0)
        model = HNet(context=4, width=16, heads=4, inner_layers=1)
        model.smooth = smooth_scan
        x, y = build_xy(bytes(range(10)), 4, torch.device("cpu"))
        batch_x = x[2:3]
        batch_y = y[2:3]
        logits, p, b = model(batch_x)
        ce, ratio = objective_parts(logits, p, b, batch_y, mask_padding=True)
        loss = ce + 0.03 * ratio
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.emb.weight.grad).all())

        valid = (batch_y != -100).float()
        expected_r = (b.float() * valid).sum() / valid.sum()
        expected_s = (p * valid).sum() / valid.sum()
        expected_ratio = 4 * expected_r * expected_s + 4 / 3 * (1 - expected_r) * (
            1 - expected_s
        )
        torch.testing.assert_close(ratio, expected_ratio)

        changed_p = p.clone()
        changed_b = b.clone()
        changed_p[0, 2:] = 1.0 - changed_p[0, 2:]
        changed_b[0, 2:] = ~changed_b[0, 2:]
        changed_ce, changed_ratio = objective_parts(
            logits, changed_p, changed_b, batch_y, mask_padding=True
        )
        torch.testing.assert_close(changed_ce, ce)
        torch.testing.assert_close(changed_ratio, ratio)


class TestTargetBytesObjective(unittest.TestCase):
    def controlled_inputs(self):
        logits = torch.zeros(1, 4, 256)
        batch_y = torch.tensor([[1, 2, 3, 4]])
        for index, target in enumerate(batch_y[0]):
            logits[0, index, target] = 3.0
        p = torch.tensor([[0.9, 0.1, 0.2, 0.2]])
        b = torch.tensor([[True, False, False, False]])
        return logits, p, b, batch_y

    def test_explicit_ratio_for_target_two_and_default_four(self):
        logits, p, b, batch_y = self.controlled_inputs()
        ce2, ratio2 = objective_parts(
            logits, p, b, batch_y, mask_padding=False, target_bytes=2
        )
        ce4, ratio4 = objective_parts(
            logits, p, b, batch_y, mask_padding=False, target_bytes=4
        )
        # r=1/4 and s=7/20.
        self.assertAlmostEqual(float(ratio2), 1.15)
        self.assertAlmostEqual(float(ratio4), 1.0)
        torch.testing.assert_close(ce2, ce4)

    def test_masked_target_ratio_ignores_padding(self):
        logits = torch.zeros(1, 4, 256)
        batch_y = torch.tensor([[1, 2, -100, -100]])
        logits[0, 0, 1] = 3.0
        logits[0, 1, 2] = 3.0
        p = torch.tensor([[0.9, 0.1, 0.8, 0.2]])
        b = torch.tensor([[True, False, True, False]])
        ce2, ratio2 = objective_parts(
            logits, p, b, batch_y, mask_padding=True, target_bytes=2
        )
        ce4, ratio4 = objective_parts(
            logits, p, b, batch_y, mask_padding=True, target_bytes=4
        )
        # Only the first two positions count, so r=1/2 and s=1/2.
        self.assertAlmostEqual(float(ratio2), 1.0)
        self.assertAlmostEqual(float(ratio4), 4.0 / 3.0)
        torch.testing.assert_close(ce2, ce4)

    def test_target_two_soft_router_gradient_direction_with_quarter_boundaries(self):
        logits, base_p, b, batch_y = self.controlled_inputs()
        p2 = base_p.clone().requires_grad_()
        _, ratio2 = objective_parts(
            logits, p2, b, batch_y, mask_padding=False, target_bytes=2
        )
        (0.03 * ratio2).backward()
        # For r=1/4, d ratio/d s = N*r - N/(N-1)*(1-r) is negative at N=2.
        self.assertTrue((p2.grad < 0).all())
        torch.testing.assert_close(p2.grad, torch.full_like(p2, -0.0075))

        p4 = base_p.clone().requires_grad_()
        _, ratio4 = objective_parts(
            logits, p4, b, batch_y, mask_padding=False, target_bytes=4
        )
        (0.03 * ratio4).backward()
        # The same one-in-four hard-boundary rate is neutral at the default N=4.
        torch.testing.assert_close(p4.grad, torch.zeros_like(p4))

    def test_rejects_target_one(self):
        with (
            patch.object(sys, "argv", ["memorize", "--target-bytes", "1"]),
            patch("sys.stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as raised:
                parse_args()
        self.assertEqual(raised.exception.code, 2)


class TestAnvilGrouping(unittest.TestCase):
    def test_hnet_anvil_enrolls_every_matrix_once_and_preserves_vectors(self):
        torch.manual_seed(23)
        model = HNet(context=8, width=16, heads=4, inner_layers=1)
        opt = make_optimizer(model, "anvil2-only", total_steps=8)
        self.assertIsInstance(opt, Anvil2)

        parameters = list(model.parameters())
        matrix_parameters = [parameter for parameter in parameters if parameter.ndim == 2]
        vector_parameters = [parameter for parameter in parameters if parameter.ndim != 2]
        matrix_ids = {id(parameter) for parameter in matrix_parameters}
        optimizer_ids = {
            id(parameter)
            for group in opt.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(len(matrix_parameters), 16)
        self.assertEqual(optimizer_ids, matrix_ids)
        self.assertEqual(len(optimizer_ids), len(matrix_ids))
        for parameter in (model.emb.weight, model.pos.weight, model.q.weight, model.k.weight):
            self.assertIn(id(parameter), optimizer_ids)
        self.assertTrue(all(parameter.requires_grad for parameter in matrix_parameters))
        self.assertTrue(all(not parameter.requires_grad for parameter in vector_parameters))

        frozen_before = [parameter.detach().clone() for parameter in vector_parameters]
        q_before = model.q.weight.detach().clone()
        k_before = model.k.weight.detach().clone()
        x = torch.tensor([[0, 7, 2, 9, 1, 250, 4, 3]])
        y = torch.tensor([[7, 2, 9, 1, 250, 4, 3, 11]])
        logits, p, b = model(x)
        ce, ratio = objective_parts(logits, p, b, y, mask_padding=False)
        loss = ce + 0.03 * ratio
        opt.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(model.q.weight.grad)
        self.assertIsNotNone(model.k.weight.grad)
        self.assertGreater(float(model.q.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.k.weight.grad.abs().sum()), 0.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()

        self.assertFalse(torch.equal(q_before, model.q.weight.detach()))
        self.assertFalse(torch.equal(k_before, model.k.weight.detach()))
        self.assertTrue(torch.isfinite(model.q.weight).all())
        self.assertTrue(torch.isfinite(model.k.weight).all())
        for before, parameter in zip(frozen_before, vector_parameters):
            self.assertTrue(torch.equal(before, parameter.detach()))


if __name__ == "__main__":
    unittest.main()
