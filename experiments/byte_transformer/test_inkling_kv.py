import math
import unittest

import torch

from experiments.byte_transformer.optimizers import optimizer_group_counts

from .model import ByteTransformer, DynamicKVTaps


class TestDynamicKVTaps(unittest.TestCase):
    def reference(self, mixer, h, z):
        batch, time, heads, depth = z.shape
        w = mixer.gate(h).reshape(batch, time, heads, mixer.taps)
        static = mixer.static.reshape(mixer.taps, heads, depth)
        out = torch.empty_like(z)
        for t in range(time):
            total = z[:, t].clone()
            for lag in range(mixer.taps):
                if t - lag < 0:
                    continue
                total = total + z[:, t - lag] * (
                    static[lag].view(1, heads, depth) + w[:, t, :, lag, None]
                )
            out[:, t] = total / math.sqrt(2 * mixer.taps + 1)
        return out

    def make_mixer(self, taps=4):
        mixer = DynamicKVTaps(width=8, heads=2, taps=taps)
        with torch.no_grad():
            mixer.static.copy_(
                torch.arange(taps * 8, dtype=torch.float32).reshape(taps, 8) * 0.01
                - 0.03
            )
            mixer.gate.weight.copy_(
                torch.arange(mixer.gate.weight.numel(), dtype=torch.float32).reshape(
                    mixer.gate.weight.shape
                )
                * 0.001
                - 0.02
            )
        return mixer

    def test_matches_explicit_causal_reference_varied_rows(self):
        torch.manual_seed(5)
        mixer = self.make_mixer()
        h = torch.randn(2, 5, 8)
        z = torch.randn(2, 5, 2, 4)
        torch.testing.assert_close(mixer(h, z), self.reference(mixer, h, z))

    def test_short_sequence_and_single_token(self):
        torch.manual_seed(6)
        mixer = self.make_mixer()
        for time in (1, 2, 3):
            h = torch.randn(1, time, 8)
            z = torch.randn(1, time, 2, 4)
            torch.testing.assert_close(mixer(h, z), self.reference(mixer, h, z))

    def test_gradients_reach_static_gate_input_and_kv(self):
        torch.manual_seed(7)
        mixer = self.make_mixer()
        h = torch.randn(2, 4, 8, requires_grad=True)
        z = torch.randn(2, 4, 2, 4, requires_grad=True)
        mixer(h, z).square().mean().backward()
        for gradient in (
            mixer.static.grad,
            mixer.gate.weight.grad,
            h.grad,
            z.grad,
        ):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_model_prefix_invariance_and_no_batch_bleed(self):
        torch.manual_seed(8)
        model = ByteTransformer(context=8, width=16, heads=4, layers=2, kv_taps=4)
        model.eval()
        x1 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [9, 8, 7, 6, 5, 4, 3, 2]])
        x2 = x1.clone()
        x2[:, 5:] = torch.tensor([[250, 251, 252], [253, 254, 255]])
        x3 = x1.clone()
        x3[1] = torch.tensor([200, 201, 202, 203, 204, 205, 206, 207])
        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)
            out3 = model(x3)
        torch.testing.assert_close(out1[:, :5], out2[:, :5], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out1[0], out3[0], rtol=1e-5, atol=1e-5)

    def test_shared_initialization_matches_plain_and_counts(self):
        torch.manual_seed(42)
        plain = ByteTransformer(context=16, width=16, heads=4, layers=2)
        torch.manual_seed(42)
        inkling = ByteTransformer(context=16, width=16, heads=4, layers=2, kv_taps=4)
        inkling_state = inkling.state_dict()
        for key, value in plain.state_dict().items():
            self.assertIn(key, inkling_state)
            self.assertTrue(torch.equal(value, inkling_state[key]), key)

        torch.manual_seed(42)
        full = ByteTransformer(context=1024, width=256, heads=4, layers=6, kv_taps=4)
        self.assertEqual(sum(p.numel() for p in full.parameters()), 5_128_192)
        counts = optimizer_group_counts(full, "anvil2-only")
        self.assertEqual(counts["trainable_parameter_tensors"], 50)
        self.assertEqual(counts["frozen_parameter_tensors"], 50)
        self.assertEqual(counts["trainable_parameters"], 5_107_712)
        self.assertEqual(counts["frozen_parameters"], 20_480)

    def test_single_token_model_forward_finite(self):
        torch.manual_seed(9)
        model = ByteTransformer(context=1, width=16, heads=4, layers=1, kv_taps=4)
        output = model(torch.zeros(1, 1, dtype=torch.long))
        self.assertEqual(output.shape, (1, 1, 256))
        self.assertTrue(torch.isfinite(output).all())

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_one_mps_forward_backward_finite(self):
        torch.manual_seed(10)
        device = torch.device("mps")
        model = ByteTransformer(context=8, width=16, heads=4, layers=1, kv_taps=4).to(device)
        x = torch.randint(0, 256, (1, 8), device=device)
        loss = model(x).square().mean()
        loss.backward()
        torch.mps.synchronize()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(torch.isfinite(model.blocks[0].k_mix.gate.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
