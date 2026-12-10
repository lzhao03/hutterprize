import json
import math
import tempfile
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from .anvil2 import Anvil2
from .model import ByteTransformer
from .optimizers import make_optimizer
from .tensor_stats import TrainingTensorStats


class TestTrainingTensorStats(unittest.TestCase):
    def test_raw_gradients_and_applied_updates_survive_clipping(self) -> None:
        weight = nn.Parameter(torch.tensor([[0.0, 2.0], [-2.0, 4.0]]))
        no_grad = nn.Parameter(torch.zeros(2, 2))
        weight.grad = torch.tensor([[0.0, 3.0], [4.0, 0.0]])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tensor_stats.jsonl"
            stats = TrainingTensorStats(path, [("weight", weight), ("unused", no_grad)])
            snapshot = stats.capture()
            grad_norm = nn.utils.clip_grad_norm_([weight, no_grad], 1.0)
            with torch.no_grad():
                weight.add_(weight.grad, alpha=-0.5)
            stats.record(snapshot, step=24, epoch=2, batch_rows=6, lr=5e-4,
                         loss=torch.tensor(math.log(2)), grad_norm=grad_norm)

            weight.grad[0, 0] = float("nan")
            snapshot = stats.capture()
            stats.record(snapshot, step=25, epoch=3, batch_rows=16, lr=5e-4,
                         loss=torch.tensor(math.inf), grad_norm=torch.tensor(math.nan))
            stats.flush()
            stats.flush()
            first, second = map(json.loads, path.read_text().splitlines())

        self.assertEqual(stats.samples, 2)
        self.assertEqual((first["step"], first["batch_rows"]), (24, 6))
        self.assertAlmostEqual(first["batch_bpb"], 1.0)
        self.assertEqual(first["grad_norm_before_clip"], 5.0)
        self.assertAlmostEqual(first["clip_scale"], 0.2)
        actual = first["parameters"]["weight"]
        self.assertEqual(actual["weight_before"]["count"], 4)
        self.assertEqual(actual["weight_before"]["nonzero_count"], 3)
        self.assertEqual(actual["weight_before"]["positive_count"], 2)
        self.assertEqual(actual["weight_before"]["negative_count"], 1)
        self.assertEqual(actual["weight_before"]["zero_count"], 1)
        self.assertEqual(actual["weight_before"]["min"], -2)
        self.assertEqual(actual["weight_before"]["mean"], 1)
        self.assertAlmostEqual(actual["weight_before"]["std"], math.sqrt(5))
        self.assertAlmostEqual(actual["weight_before"]["rms"], math.sqrt(6), places=6)
        self.assertEqual(actual["weight_before"]["mean_abs"], 2)
        self.assertEqual(actual["weight_before"]["max_abs"], 4)
        self.assertEqual(actual["grad_before_clip"]["max_abs"], 4)
        self.assertAlmostEqual(actual["update"]["l2"], 0.5, places=6)
        self.assertAlmostEqual(actual["relative_update_l2"], 0.5 / math.sqrt(24))
        self.assertIsNone(first["parameters"]["unused"]["grad_before_clip"])
        self.assertIsNone(first["parameters"]["unused"]["relative_update_l2"])
        self.assertIsNone(second["batch_bpb"])
        self.assertIsNone(second["clip_scale"])
        nonfinite_grad = second["parameters"]["weight"]["grad_before_clip"]
        self.assertEqual(nonfinite_grad["finite_count"], 3)
        self.assertIsNone(nonfinite_grad["std"])

    def test_counts_optimizer_decay_mask_and_rewinds_to_saved_step(self) -> None:
        weight = nn.Parameter(torch.tensor([[2.0, -2.0], [0.0, 4.0]]))
        optimizer = Anvil2([weight], total_steps=2, lr=0.01, cautious_decay=True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tensor_stats.jsonl"
            stats = TrainingTensorStats(path, [("weight", weight)])
            for step in (1, 2):
                weight.grad = torch.ones_like(weight)
                snapshot = stats.capture()
                norm = nn.utils.clip_grad_norm_([weight], 1.0)
                direction = torch.tensor([[[1.0, 1.0], [0.0, -1.0]]])
                with patch("experiments.byte_transformer.anvil2.spectral_equalized_update",
                           return_value=direction), stats.observe_anvil(optimizer) as update:
                    optimizer.step()
                stats.record(snapshot, step=step, epoch=1, batch_rows=1, lr=0.01,
                             loss=torch.tensor(math.log(2)), grad_norm=norm, anvil_update=update,
                             overflow_retries=0, next_loss_scale=65536.0)
            stats.sync()
            resumed = TrainingTensorStats(path, [("weight", weight)], resume_step=1)
            self.assertEqual(resumed.samples, 1)
            first = json.loads(path.read_text())

        decay = first["parameters"]["weight"]["anvil_decay"]
        self.assertEqual(decay["gated_count"], 1)
        self.assertEqual(decay["changed_count"], 1)
        self.assertAlmostEqual(decay["l2"], 2.0 * first["decay_shrink"], places=6)
        self.assertEqual(first["next_loss_scale"], 65536.0)

    def test_loop_checkpoint_and_optimizer_state_match_without_stats(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            control = ByteTransformer(
                context=4, width=8, heads=2, layers=4, position_encoding="rope", loop_middle=True
            )
        observed = deepcopy(control)
        control_opt = make_optimizer(control, "anvil2-only", total_steps=3)
        observed_opt = make_optimizer(observed, "anvil2-only", total_steps=3)
        inputs = torch.tensor([[0, 1, 2, 3], [0, 4, 0, 3]])
        targets = torch.tensor([[1, 2, 3, 4], [4, 0, 3, 2]])
        with tempfile.TemporaryDirectory() as temporary:
            stats = TrainingTensorStats(Path(temporary) / "tensor_stats.jsonl", observed.named_parameters())
            for step in range(1, 4):
                for model, opt in ((control, control_opt), (observed, observed_opt)):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
                    loss.backward()
                    snapshot = stats.capture() if model is observed else None
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    with (stats.observe_anvil(opt) if snapshot is not None else nullcontext()) as update:
                        opt.step()
                    if snapshot is not None:
                        stats.record(snapshot, step=step, epoch=1, batch_rows=len(inputs), lr=3e-4,
                                     loss=loss, grad_norm=grad_norm, anvil_update=update)
            stats.flush()

        self.assertEqual(stats.samples, 3)
        torch.testing.assert_close(control.state_dict(), observed.state_dict(), rtol=0, atol=0)
        control_state, observed_state = control_opt.state_dict(), observed_opt.state_dict()
        self.assertEqual(control_state["param_groups"], observed_state["param_groups"])
        torch.testing.assert_close(control_state["state"], observed_state["state"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
