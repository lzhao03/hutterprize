import io
import math
import unittest
from unittest.mock import patch

import torch

from .anvil2 import DECAY_REFERENCE_LR, MAPS, Anvil2, schedule, spectral_equalized_update
from .model import ByteTransformer
from .train import make_optimizer


def reference_spectral_update(g, lane, dtype=torch.bfloat16):
    rows, cols = g.shape
    transposed = rows > cols
    x = (g.mT if transposed else g).to(dtype).contiguous()
    A = x @ x.mT
    d = (
        A.diagonal(dim1=-2, dim2=-1)
        .float()
        .sum(-1, keepdim=True)
        .unsqueeze(-1)
        .sqrt()
        * 1.05
        + 1e-6
    )
    x = (x.float() / d).to(dtype)
    A = (A.float() / d.square()).to(dtype)
    for k, (a, b, c) in enumerate(MAPS):
        if k:
            A = x @ x.mT
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        x = torch.addmm(x, B, x, beta=a)
    if transposed:
        x = x.mT
    red = -1 if rows >= cols else -2
    lp = x.float().square().mean(dim=red, keepdim=True)
    lane.lerp_(lp, 0.1)
    gain = lane.clamp_min(1e-10).rsqrt()
    lane_length = (rows, cols)[red]
    pre = (lp.sum((-2, -1), keepdim=True) * lane_length).sqrt()
    post = (
        (lp * lane_length * gain.square())
        .sum((-2, -1), keepdim=True)
        .sqrt()
        .clamp_min(1e-10)
    )
    return (x * (gain * pre / post).to(dtype)).float()


def initialize_reference_state(parameter):
    rows, cols = parameter.shape
    return {
        "fast": torch.zeros_like(parameter),
        "slow": torch.zeros_like(parameter),
        "lane": torch.zeros(
            (rows, 1) if rows >= cols else (1, cols), dtype=torch.float32
        ),
    }


@torch.no_grad()
def reference_step(parameters, states, t, total_steps, lr=3e-4, weight_decay=0.01):
    momentum, fast_beta, blend_weight = schedule(t, total_steps)
    for parameter in parameters:
        state = states[parameter]
        grad = parameter.grad.detach().float()
        fast = state["fast"]
        slow = state["slow"]
        fast.lerp_(grad, 1.0 - fast_beta)
        slow.lerp_(grad, 0.02)
        g = torch.lerp(
            grad,
            blend_weight * fast + (1.0 - blend_weight) * slow,
            momentum,
        )
        update = reference_spectral_update(g, state["lane"])
        aligned = (slow * parameter) >= 0
        shrink = lr * weight_decay * (lr / DECAY_REFERENCE_LR)
        parameter.addcmul_(
            parameter,
            aligned.to(parameter.dtype),
            value=-shrink,
        )
        parameter.add_(
            update,
            alpha=-lr * 0.2 * math.sqrt(max(parameter.shape)),
        )


class TestAnvil2(unittest.TestCase):
    def test_vector_update_matches_fp64_polynomial_in_both_orientations(self) -> None:
        # Equal component magnitudes make rail equalization the identity.
        signs = torch.tensor([1.0, -1.0] * 8)
        rows = torch.stack((torch.zeros_like(signs), 1e-8 * signs, signs)).unsqueeze(1)
        x = rows.bfloat16().double()
        x = x / (1.05 * torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + 1e-6)
        for a, b, c in MAPS:
            gram = x @ x.mT
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        expected = x.bfloat16().float()
        for g, ref in ((rows, expected), (rows.mT, expected.mT)):
            lane = torch.zeros_like(g)
            actual = spectral_equalized_update(g, lane)
            torch.testing.assert_close(actual, ref, rtol=0.01, atol=0)
            torch.testing.assert_close(lane, 0.1 * ref.square(), rtol=0.02, atol=0)

    def test_cautious_decay_uses_final_update_not_slow_gradient(self):
        # All slow gradients point positive. The prescribed post-spectral
        # update disagrees on two weights and is zero on a nonzero weight.
        w = torch.tensor([[2., -3., 4., -5., 6.]])
        direction = torch.tensor([[-1., -1., 1., 1., 0.]])
        lr, wd = 1e-3, 0.5
        with patch("experiments.byte_transformer.anvil2.spectral_equalized_update",
                   return_value=direction.unsqueeze(0)):
            for cautious, mask in ((True, [0, 1, 1, 0, 0]), (False, [1, 0, 1, 0, 1])):
                with self.subTest(cautious=cautious):
                    p = torch.nn.Parameter(w.clone())
                    opt = Anvil2([p], total_steps=2, lr=lr, weight_decay=wd, cautious_decay=cautious)
                    p.grad = torch.ones_like(w)
                    opt.step()
                    expected = (w - lr**2 / DECAY_REFERENCE_LR * wd * w * torch.tensor(mask)
                                - lr * 0.2 * math.sqrt(w.shape[1]) * direction)
                    torch.testing.assert_close(p, expected, atol=1e-6, rtol=0)

    def test_fp16_map_normalizes_small_gradients_before_gram(self):
        grad = torch.zeros(2, 8, 4)
        grad[1] = torch.arange(32).reshape(8, 4) * 1e-7
        lane = torch.zeros(2, 8, 1)
        update = spectral_equalized_update(grad, lane, spectral_precision="fp16")
        reference = reference_spectral_update(
            grad[1], torch.zeros_like(lane[1]), dtype=torch.float32
        )

        self.assertEqual(update.dtype, torch.float32)
        self.assertTrue(torch.isfinite(update).all())
        self.assertTrue(torch.equal(update[0], torch.zeros_like(update[0])))
        self.assertTrue(torch.equal(lane[0], torch.zeros_like(lane[0])))
        self.assertGreater(update[1].norm().item(), 0.1)
        cosine = torch.nn.functional.cosine_similarity(
            update[1].flatten(), reference.flatten(), dim=0
        )
        self.assertGreater(cosine.item(), 0.99)

    def test_batched_optimizer_matches_textbook_reference_tall_wide_square(self):
        torch.manual_seed(123)
        shapes = [(8, 4), (8, 4), (4, 8), (4, 8), (4, 4), (4, 4), (5, 5)]
        initial = [torch.randn(shape) * 0.1 for shape in shapes]
        actual = [torch.nn.Parameter(value.clone()) for value in initial]
        expected = [torch.nn.Parameter(value.clone()) for value in initial]
        states = {parameter: initialize_reference_state(parameter) for parameter in expected}
        opt = Anvil2(actual, total_steps=20, lr=3e-4, weight_decay=0.01)

        for step in range(5):
            for index, (actual_p, expected_p) in enumerate(zip(actual, expected)):
                generator = torch.Generator().manual_seed(1000 + 37 * step + index)
                grad = torch.randn(actual_p.shape, generator=generator) * (
                    0.01 + 0.002 * index
                )
                actual_p.grad = grad.clone()
                expected_p.grad = grad.clone()
            opt.step()
            reference_step(expected, states, step, 20)

        self.assertEqual(opt.param_groups[0]["step"], 5)
        buffer = io.BytesIO()
        torch.save(opt.state_dict(), buffer)
        self.assertGreater(len(buffer.getvalue()), 0)
        self.assertEqual(opt.state_dict()["param_groups"][0]["step"], 5)

        for index, (actual_p, expected_p) in enumerate(zip(actual, expected)):
            difference = (actual_p.detach() - expected_p.detach()).abs()
            scale = expected_p.detach().abs().clamp_min(1e-4)
            self.assertTrue(
                torch.all(difference <= 2e-3 + 2e-2 * scale),
                f"parameter {index} max diff {difference.max()}",
            )
            cosine = torch.nn.functional.cosine_similarity(
                actual_p.detach().flatten(), expected_p.detach().flatten(), dim=0
            )
            self.assertGreater(float(cosine), 0.999)

    def test_schedule_engagement_and_cooldown(self):
        mom513, fast513, blend513 = schedule(513, 1000)
        mom514, fast514, blend514 = schedule(514, 1000)
        self.assertAlmostEqual(mom513, 0.93)
        self.assertAlmostEqual(fast513, 0.93)
        self.assertEqual(blend513, 1.0)
        self.assertAlmostEqual(mom514, 0.93)
        self.assertEqual(fast514, 0.85)
        self.assertEqual(blend514, 0.4385)
        self.assertAlmostEqual(schedule(950, 1000)[0], 0.93)
        self.assertAlmostEqual(schedule(975, 1000)[0], 0.89)
        self.assertAlmostEqual(schedule(0, 1000)[0], 0.85)

    def test_sign_gated_decay_only_where_slow_and_parameter_align(self):
        torch.manual_seed(5)
        initial = torch.tensor(
            [[1.0, -1.0, 0.5, -0.5], [2.0, -2.0, 1.5, -1.5]]
        )
        decayed = torch.nn.Parameter(initial.clone())
        undecayed = torch.nn.Parameter(initial.clone())
        opt_decayed = Anvil2([decayed], total_steps=10, lr=3e-4, weight_decay=0.01)
        opt_undecayed = Anvil2([undecayed], total_steps=10, lr=3e-4, weight_decay=0.0)
        grad = torch.tensor(
            [[0.11, 0.23, 0.37, 0.13], [0.29, 0.17, 0.41, 0.19]]
        )
        decayed.grad = grad.clone()
        undecayed.grad = grad.clone()
        opt_decayed.step()
        opt_undecayed.step()
        difference = decayed.detach() - undecayed.detach()
        aligned = initial >= 0
        expected = torch.where(
            aligned, -3e-4 * 0.01 * initial, torch.zeros_like(initial)
        )
        torch.testing.assert_close(difference, expected, rtol=1e-4, atol=1e-7)
        self.assertTrue(torch.any(difference != 0))
        self.assertTrue(torch.all(difference[~aligned] == 0))

    def test_eta_squared_decay_scales_with_mutated_lr_and_sign_gate(self):
        reference_lr = DECAY_REFERENCE_LR
        # The large coefficient keeps the isolated shrink measurable above FP32 rounding.
        weight_decay = 100.0
        initial = torch.tensor([[10.0, -10.0, 20.0, -20.0]])
        grad = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
        decayed = torch.nn.Parameter(initial.clone())
        undecayed = torch.nn.Parameter(initial.clone())
        opt_decayed = Anvil2(
            [decayed], total_steps=10, lr=reference_lr, weight_decay=weight_decay
        )
        opt_undecayed = Anvil2(
            [undecayed], total_steps=10, lr=reference_lr, weight_decay=0.0
        )
        decayed.grad = grad.clone()
        undecayed.grad = grad.clone()
        opt_decayed.step()
        opt_undecayed.step()

        aligned = (grad * initial) > 0
        self.assertEqual(aligned.tolist(), [[True, False, False, True]])
        self.assertTrue(torch.any(aligned & (initial > 0)))
        self.assertTrue(torch.any(aligned & (initial < 0)))
        self.assertTrue(torch.any(~aligned & (initial > 0)))
        self.assertTrue(torch.any(~aligned & (initial < 0)))

        first_difference = decayed.detach() - undecayed.detach()
        first_fraction = -first_difference[aligned] / initial[aligned]
        first_expected = reference_lr**2 * (weight_decay / DECAY_REFERENCE_LR)
        torch.testing.assert_close(
            first_fraction,
            torch.full_like(first_fraction, first_expected),
            rtol=1e-5,
            atol=1e-9,
        )
        self.assertTrue(torch.all(first_difference[~aligned] == 0))

        half_lr = reference_lr / 2
        opt_decayed.param_groups[0]["lr"] = half_lr
        opt_undecayed.param_groups[0]["lr"] = half_lr
        before_difference = first_difference.clone()
        before_decayed = decayed.detach().clone()
        decayed.grad = grad.clone()
        undecayed.grad = grad.clone()
        opt_decayed.step()
        opt_undecayed.step()

        increment = (decayed.detach() - undecayed.detach()) - before_difference
        half_fraction = -increment[aligned] / before_decayed[aligned]
        half_expected = half_lr**2 * (weight_decay / DECAY_REFERENCE_LR)
        torch.testing.assert_close(
            half_fraction,
            torch.full_like(half_fraction, half_expected),
            rtol=1e-5,
            atol=1e-9,
        )
        self.assertTrue(torch.all(increment[~aligned] == 0))
        self.assertAlmostEqual(
            float((first_fraction.mean() / half_fraction.mean()).item()), 4.0, places=3
        )

    def test_full_model_group_count_zero_grad_finite_and_frozen_vectors(self):
        model = ByteTransformer()
        opt = make_optimizer(model, "anvil2-only", total_steps=10)
        self.assertIsInstance(opt, Anvil2)
        self.assertNotIsInstance(opt, torch.optim.AdamW)
        self.assertNotIsInstance(opt, torch.optim.Muon)
        matrices = [parameter for parameter in model.parameters() if parameter.ndim == 2]
        frozen = [parameter for parameter in model.parameters() if parameter.ndim != 2]
        self.assertEqual(len(matrices), 26)
        self.assertEqual(len(opt.param_groups[0]["params"]), 26)
        frozen_before = [parameter.detach().clone() for parameter in frozen]
        for parameter in matrices:
            parameter.grad = torch.zeros_like(parameter)
        opt.step()
        self.assertTrue(
            all(torch.isfinite(parameter).all() for parameter in matrices)
        )
        for before, parameter in zip(frozen_before, frozen):
            self.assertTrue(torch.equal(before, parameter.detach()))
        self.assertEqual(opt.param_groups[0]["step"], 1)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_one_mps_step_is_finite(self):
        torch.manual_seed(19)
        device = torch.device("mps")
        model = ByteTransformer(context=8, width=16, heads=4, layers=1).to(device)
        opt = make_optimizer(model, "anvil2-only", total_steps=4)
        x = torch.randint(0, 256, (1, 8), device=device)
        loss = model(x).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.mps.synchronize()
        self.assertTrue(
            all(
                torch.isfinite(parameter).all().item()
                for parameter in model.parameters()
                if parameter.ndim == 2
            )
        )


if __name__ == "__main__":
    unittest.main()
