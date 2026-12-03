import unittest

import torch
import torch.nn.functional as F

from .inspect_chunks import chunk_bytes
from .model import HNet


class TestHNet(unittest.TestCase):
    def test_causal_prefix_equivalence(self):
        torch.manual_seed(7)
        model = HNet(context=16, width=16, heads=2).eval()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            full_logits, full_p, full_b = model(x)
            short_logits, short_p, short_b = model(x[:, :7])

        torch.testing.assert_close(
            full_logits[:, :7], short_logits, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(full_p[:, :7], short_p, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            full_b[:, :7].float(), short_b.float(), atol=1e-5, rtol=1e-5
        )
        self.assertTrue(bool(full_b[:, 0].all()))
        self.assertTrue(bool(short_b[:, 0].all()))

    def test_single_byte_forward_finite(self):
        torch.manual_seed(7)
        model = HNet(context=16, width=16, heads=2).eval()
        x = torch.zeros(1, 1, dtype=torch.long)
        with torch.no_grad():
            logits, p, b = model(x)
        self.assertEqual(logits.shape, (1, 1, 256))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        self.assertTrue(bool(torch.isfinite(p).all()))
        self.assertTrue(bool(b[:, 0].all()))

    def test_router_ce_only_grad_finite_nonzero(self):
        torch.manual_seed(7)
        model = HNet(context=16, width=16, heads=2)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        logits, _, _ = model(x)
        ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        ce.backward()
        for parameter in (model.q.weight, model.k.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_inspector_chunks_concatenate_input(self):
        torch.manual_seed(7)
        model = HNet(context=16, width=16, heads=2).eval()
        data = b"hello world"
        self.assertEqual(b"".join(chunk_bytes(model, data)), data)


if __name__ == "__main__":
    unittest.main()
