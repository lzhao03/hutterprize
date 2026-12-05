import unittest

import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.predictors.capacity_heads import (
    ResidualHead,
    SpecialistHead,
    context_routes,
    normalized_hidden,
)


class TestResidualHead(unittest.TestCase):
    def test_zero_start_preserves_classical_probs_and_gradient_flows(self):
        torch.manual_seed(1)
        width = 5
        hidden = torch.randn(2, 3, width)
        priors = torch.rand(2, 3, 256)
        priors = priors / priors.sum(-1, keepdim=True)
        head = ResidualHead(width)

        logits = head(hidden, priors)
        torch.testing.assert_close(logits.softmax(-1), priors, rtol=1e-6, atol=1e-7)

        target = torch.randint(0, 256, (2, 3))
        loss = F.cross_entropy(logits.reshape(-1, 256), target.reshape(-1))
        loss.backward()
        self.assertIsNotNone(head.delta.weight.grad)
        self.assertTrue(torch.isfinite(head.delta.weight.grad).all())
        self.assertTrue(torch.any(head.delta.weight.grad != 0))

    def test_known_nonzero_delta_tilts_odds(self):
        width = 4
        head = ResidualHead(width)
        with torch.no_grad():
            head.delta.weight[0, 0] = 0.5
        hidden = torch.zeros(1, 1, width)
        hidden[0, 0, 0] = 1.0
        priors = torch.full((1, 1, 256), 1.0 / 256.0)
        priors[..., 0] = 0.25
        priors[..., 1] = 0.5
        priors[..., 2:] = 0.25 / 254.0

        posterior = head(hidden, priors).softmax(-1)
        old_odds = priors[..., 0] / priors[..., 1]
        new_odds = posterior[..., 0] / posterior[..., 1]
        torch.testing.assert_close(
            new_odds, old_odds * torch.exp(torch.tensor(0.5)), rtol=1e-6, atol=1e-7
        )
        self.assertGreater(float(posterior[..., 0].detach()), float(priors[..., 0]))


class TestSpecialistHead(unittest.TestCase):
    def test_context_routes_text_markup_number_and_bos(self):
        previous = torch.tensor([[0, 65, 60, 93, 1, 9, 48, 57]])
        routes = context_routes(previous)
        self.assertEqual(routes.dtype, torch.long)
        self.assertEqual(routes.tolist(), [[0, 0, 1, 1, 1, 0, 2, 2]])

    def test_future_suffix_does_not_affect_earlier_routing(self):
        previous = torch.tensor([[0, 60, 65, 49, 93, 57, 123, 10]])
        changed = previous.clone()
        changed[0, 4:] = torch.tensor([65, 65, 65, 65])
        before = context_routes(previous)
        after = context_routes(changed)
        self.assertEqual(after[0, :4].tolist(), before[0, :4].tolist())
        self.assertNotEqual(after[0, 4:].tolist(), before[0, 4:].tolist())

    def test_specialist_init_equals_base(self):
        torch.manual_seed(2)
        width = 6
        hidden = torch.randn(2, 4, width)
        previous = torch.randint(0, 256, (2, 4))
        base = torch.randn(2, 4, 256)
        head = SpecialistHead(width)
        output = head(hidden, previous, base)
        self.assertTrue(torch.equal(output, base))

    def test_gradient_only_to_selected_up_projection(self):
        torch.manual_seed(3)
        width = 5
        hidden = torch.randn(1, 3, width)
        previous = torch.tensor([[48, 49, 50]])
        base = torch.zeros(1, 3, 256)
        head = SpecialistHead(width)
        output = head(hidden, previous, base)
        output.sum().backward()

        self.assertIsNone(head.up[0].weight.grad)
        self.assertIsNone(head.up[1].weight.grad)
        self.assertIsNotNone(head.up[2].weight.grad)
        self.assertTrue(torch.any(head.up[2].weight.grad != 0))

    def test_shape_assertions(self):
        head = SpecialistHead(4)
        with self.assertRaises(AssertionError):
            head(torch.randn(1, 2, 4), torch.zeros(1, 3, dtype=torch.long), torch.randn(1, 2, 256))
        residual = ResidualHead(4)
        with self.assertRaises(AssertionError):
            residual(torch.randn(1, 2, 4), torch.rand(1, 2, 255))


class TestNormalizedHidden(unittest.TestCase):
    def test_tied_embedding_matches_tiny_plain_rope_forward(self):
        torch.manual_seed(4)
        model = ByteTransformer(
            context=16,
            width=16,
            heads=4,
            layers=2,
            ppm_input=False,
            kv_taps=0,
            position_encoding="rope",
            mixer="attention",
        ).eval()
        x = torch.randint(0, 256, (2, 7))
        with torch.inference_mode():
            manual = F.linear(normalized_hidden(model, x), model.emb.weight)
            expected = model(x)
        torch.testing.assert_close(manual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
