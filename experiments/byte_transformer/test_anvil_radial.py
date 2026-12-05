import math
import unittest

import torch

from .anvil2 import Anvil2
from .anvil_radial import AnvilRadialSample


class TestAnvilRadial(unittest.TestCase):
    @torch.no_grad()
    def check_directions(
        self, device: str, shapes: list[tuple[int, int]], cautious: bool,
        adapter_mode: str | None = None,
    ) -> None:
        torch.manual_seed(31)
        weights = [torch.nn.Parameter(torch.randn(shape, device=device)) for shape in shapes]
        control = [torch.nn.Parameter(p.clone()) for p in weights]
        # Independent ground truth: with zero initial weights, a real step writes
        # -eta*U directly, so no weight-decay correction or subtraction is needed.
        zero_start = [torch.nn.Parameter(torch.zeros_like(p)) for p in weights]
        groups = (weights, control, zero_start)
        eta = 2**-8
        opts = [Anvil2(ps, total_steps=1024, lr=eta, weight_decay=0.1, cautious_decay=cautious)
                for ps in groups]
        for opt in opts:
            opt.param_groups[0]["step"] = 513
            if adapter_mode:
                from .fused_adapter_anvil import enable_fused_adapter_anvil
                enable_fused_adapter_anvil(opt, group_adapters=adapter_mode == "grouped",
                                           fuse_gate=adapter_mode == "fused_gate")
        for _ in range(2):
            before = [p.clone().double() for p in weights]
            for p in zero_start:
                p.zero_()
            raw = [torch.randn_like(p) for p in weights]
            for ps in groups:
                for p, g in zip(ps, raw):
                    p.grad = g.clone()
            sample = AnvilRadialSample((str(i), p) for i, p in enumerate(weights))
            for ps in groups:
                torch.nn.utils.clip_grad_norm_(ps, 0.5)
            with sample.observe(opts[0]):
                opts[0].step()
            opts[1].step()
            opts[2].step()
            records = sample.finish()
            self.assertEqual(len(records), len(weights))
            for i, (w, g, p, twin, z) in enumerate(zip(before, raw, weights, control, zero_start)):
                self.assertTrue(torch.equal(p, twin))
                for key, buf in opts[0].state[p].items():
                    self.assertTrue(torch.equal(buf, opts[1].state[twin][key]))
                row = records[str(i)]
                u = -z.double() / eta
                g = g.double()
                wg, wu = (w * g).sum().item(), (w * u).sum().item()
                w_norm, g_norm, u_norm = (a.norm().item() for a in (w, g, u))
                mask = w * u > 0 if cautious else w * opts[0].state[p]["slow"].double() >= 0
                s = row["shrink"]
                x, e = 2 * eta * wu, eta**2 * u_norm**2
                expected = {
                    "w_norm": w_norm, "grad_norm": g_norm, "w_dot_grad": wg, "u_norm": u_norm,
                    "w_dot_u": wu, "grad_cosine": wg / (w_norm * g_norm),
                    "u_cosine": wu / (w_norm * u_norm), "x": x, "abs_x": abs(x), "e": e,
                    "r": abs(x) / e, "decay_cross": 2 * eta * s * (w * u * mask).sum().item(),
                    "decay_norm_change": (-2 * s + s**2) * (w.square() * mask).sum().item(),
                }
                for key, value in expected.items():
                    self.assertTrue(math.isclose(row[key], value, rel_tol=2e-5, abs_tol=1e-9),
                                    f"{key}: {row[key]} != {value}")
                actual = (p.double().square() - w.square()).sum().item()
                predicted = row["e"] - row["x"] + row["decay_cross"] + row["decay_norm_change"]
                self.assertAlmostEqual(actual, predicted, delta=2e-7 * w_norm**2)

    def test_real_clipped_step_preserves_trajectory_and_norm_decomposition(self) -> None:
        for cautious in (True, False):
            with self.subTest(cautious=cautious):
                self.check_directions("cpu", [(5, 25), (5, 25), (1, 16), (3, 1)], cautious)

    def test_inactive_and_zero_initialized_matrices(self) -> None:
        active, idle, frozen = (torch.nn.Parameter(torch.zeros(1, 8)) for _ in range(3))
        active.grad, idle.grad = torch.ones_like(active), torch.zeros_like(idle)
        opt = Anvil2([active, idle, frozen], total_steps=2)
        sample = AnvilRadialSample((("active", active), ("idle", idle), ("frozen", frozen)))
        with sample.observe(opt):
            opt.step()
        rows = sample.finish()
        self.assertEqual(set(rows), {"active", "idle"})
        self.assertIsNone(rows["active"]["grad_cosine"])
        self.assertIsNone(rows["active"]["u_cosine"])
        self.assertEqual(rows["active"]["r"], 0.0)
        self.assertGreater(rows["active"]["e"], 0.0)
        self.assertIsNone(rows["idle"]["r"])
        self.assertEqual(rows["idle"]["e"], 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA adapter kernels required")
    def test_real_fused_adapter_directions(self) -> None:
        for mode in ("grouped", "singleton", "fused_gate"):
            with self.subTest(mode=mode):
                self.check_directions("cuda", [(1, 256), (16, 256), (257, 256)], True, mode)
