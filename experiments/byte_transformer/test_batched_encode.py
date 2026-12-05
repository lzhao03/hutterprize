import unittest

import torch
from torch import nn

from .arithmetic_codec import GROUP_ROWS, ArithmeticEncoder, BitWriter, fixed_cdf
from .batched_encode import encode_known_bytes, target_bounds


class PreviousByteModel(nn.Module):
    context = 8

    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(12)
        weights = torch.randn(256, 256, generator=generator)
        self.table = nn.Embedding.from_pretrained(weights)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.table(inputs)


class TestBatchedEncode(unittest.TestCase):
    def test_target_bounds_match_full_cdf_for_every_byte(self) -> None:
        # The tiny perturbation moves cumulative probabilities just below quantization boundaries.
        distributions = torch.zeros(3, 256, dtype=torch.float64)
        distributions[1, 0] = -1e-8
        distributions[2, 17] = 37.0
        targets = torch.arange(256).expand(3, -1)
        logits = distributions[:, None, :].expand(-1, 256, -1)
        bounds = target_bounds(logits, targets)
        full = torch.from_numpy(fixed_cdf(distributions))
        expected = torch.stack((full[:, :-1], full[:, 1:]), dim=-1)
        self.assertFalse(bounds.is_floating_point())
        torch.testing.assert_close(bounds.long(), expected)

    def test_body_matches_reference_across_groups_and_partial_row(self) -> None:
        model = PreviousByteModel().eval()
        data = bytes((37 * i + 11) % 256 for i in range(2 * GROUP_ROWS * model.context + 11))
        cdfs = fixed_cdf(model(torch.arange(256)))
        writer = BitWriter()
        encoder = ArithmeticEncoder(writer)
        for start in range(0, len(data), GROUP_ROWS * model.context):
            end = min(start + GROUP_ROWS * model.context, len(data))
            for column in range(model.context):
                for position in range(start + column, end, model.context):
                    previous = data[position - 1] if column else 0
                    encoder.encode(cdfs[previous], data[position])
        encoder.finish()

        for batch_rows in (7, GROUP_ROWS, 45):
            with self.subTest(batch_rows=batch_rows):
                body, _ = encode_known_bytes(model, data, batch_rows=batch_rows)
                self.assertEqual(body, bytes(writer.data))
