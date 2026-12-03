import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import experiments.hnet.memorize as memorize
from .model import HNet
from .router_decay import (
    apply_router_coefficients,
    make_router_adamw,
    router_coefficients,
)


class TestRouterDecay(unittest.TestCase):
    def test_grouping_ids_exactly_cover_parameters_once(self):
        model = HNet(context=8, width=16, heads=4, inner_layers=1)
        opt = make_router_adamw(model)
        all_ids = [id(parameter) for parameter in model.parameters()]
        grouped = [
            id(parameter)
            for group in opt.param_groups
            for parameter in group["params"]
        ]
        self.assertEqual(sorted(grouped), sorted(all_ids))
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(
            {id(parameter) for parameter in opt.param_groups[1]["params"]},
            {id(model.q.weight), id(model.k.weight)},
        )
        self.assertNotIn(id(model.q.weight), {id(p) for p in opt.param_groups[0]["params"]})
        self.assertNotIn(id(model.k.weight), {id(p) for p in opt.param_groups[0]["params"]})
        self.assertEqual(opt.param_groups[0]["name"], "nonrouter")
        self.assertEqual(opt.param_groups[1]["name"], "cosine_router")

    def test_schedule_endpoints_midpoint_and_nonrouter_unchanged(self):
        first = router_coefficients(1, 101, "eta2")
        middle_fixed = router_coefficients(51, 101, "fixed")
        middle_eta2 = router_coefficients(51, 101, "eta2")
        last = router_coefficients(101, 101, "eta2")
        self.assertAlmostEqual(first["factor"], 1.0)
        self.assertAlmostEqual(first["lr"], 3e-4)
        self.assertAlmostEqual(last["factor"], 0.1)
        self.assertAlmostEqual(last["lr"], 3e-5)
        self.assertAlmostEqual(middle_fixed["factor"], 0.55)
        self.assertAlmostEqual(middle_fixed["weight_decay"], 0.01)
        self.assertAlmostEqual(middle_fixed["shrink"], 1.65e-6)
        self.assertAlmostEqual(middle_eta2["weight_decay"], 0.0055)
        self.assertAlmostEqual(middle_eta2["shrink"], 9.075e-7)

        model = HNet(context=8, width=16, heads=4, inner_layers=1)
        opt = make_router_adamw(model)
        apply_router_coefficients(opt, 51, 101, "eta2")
        self.assertEqual(opt.param_groups[0]["lr"], 3e-4)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)

    def test_zero_grad_exact_decay_fixed_and_eta2_cpu_float64(self):
        for mode in ("fixed", "eta2"):
            torch.manual_seed(17)
            model = HNet(context=8, width=16, heads=4, inner_layers=1).double()
            opt = make_router_adamw(model)
            before = {
                id(parameter): parameter.detach().clone()
                for parameter in model.parameters()
            }
            for parameter in model.parameters():
                parameter.grad = torch.zeros_like(parameter)
            coefficients = apply_router_coefficients(opt, 51, 101, mode)
            opt.step()
            router_ids = {id(model.q.weight), id(model.k.weight)}
            for parameter in model.parameters():
                if id(parameter) in router_ids:
                    expected = before[id(parameter)] * (1 - coefficients["shrink"])
                else:
                    expected = before[id(parameter)] * (1 - 3e-4 * 0.01)
                torch.testing.assert_close(
                    parameter.detach(), expected, rtol=1e-13, atol=1e-15
                )

    def test_nonlegacy_requires_adamw(self):
        argv = [
            "memorize",
            "--optimizer",
            "anvil2-only",
            "--router-decay",
            "fixed",
        ]
        with patch.object(sys, "argv", argv), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                memorize.parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_tiny_nonlegacy_run_writes_router_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output_dir=Path(directory) / "run",
                offset=990_000_000,
                nbytes=67,
                context=32,
                batch_size=1,
                smoothing="loop",
                optimizer="adamw",
                router_decay="eta2",
                target_bytes=2,
                epochs=1,
                steps=None,
                eval_every=200,
                probe_blocks=1,
                train_log_every=0,
                trackio=False,
                save_probs=False,
                precision="fp32",
            )
            args.output_dir.mkdir()
            logs = []
            with patch.object(memorize, "resolve_device", return_value=torch.device("cpu")):
                memorize.run(args, lambda metrics, step: logs.append((step, metrics)))
            header = (args.output_dir / "diagnostics.csv").read_text().splitlines()[0]
            for column in ("router_q_norm", "router_k_norm", "router_lr", "router_wd", "router_shrink"):
                self.assertIn(column, header)
            self.assertIn("router_q_norm", logs[0][1])
            self.assertIn("router_shrink", logs[-1][1])


if __name__ == "__main__":
    unittest.main()
