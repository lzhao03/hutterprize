import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .gdn2 import gdn2_chunkwise
from .model import ByteTransformer


class TestAttentionPair(unittest.TestCase):
    def test_loop_has_four_weight_sets_and_accumulates_both_uses(self) -> None:
        self.check_loop(4, (0, 1, 2, 1, 2, 3))

    def test_six_layers_repeat_the_middle_four(self) -> None:
        self.check_loop(6, (0, 1, 2, 3, 4, 1, 2, 3, 4, 5))

    def test_six_layers_repeat_each_middle_pair(self) -> None:
        self.check_loop(6, (0, 1, 2, 1, 2, 3, 4, 3, 4, 5), loop_middle_pairs=True)

    def check_loop(self, layers: int, order: tuple[int, ...], loop_middle_pairs: bool = False) -> None:
        cfg = dict(context=35, width=16, heads=4, layers=layers, position_encoding="rope")
        torch.manual_seed(42)
        original = ByteTransformer(**cfg)
        torch.manual_seed(42)
        tied = ByteTransformer(**cfg, loop_middle=True, loop_middle_pairs=loop_middle_pairs)
        self.assertEqual(original.state_dict().keys(), tied.state_dict().keys())
        for a, b in zip(original.parameters(), tied.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(len(tied.blocks), layers)
        x = torch.randint(256, (2, 35))
        target = torch.randint(256, x.shape)
        separate = [copy.deepcopy(original.blocks[i]) for i in order]
        h = original.emb(x)
        for block in separate:
            h = block(h, original.rope_cos, original.rope_sin)
        reference = F.linear(original.norm(h), original.emb.weight)
        result = tied(x)
        torch.testing.assert_close(result, reference)
        for logits in (reference, result):
            F.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
        for i in range(layers):
            expected = sum(block.qkv.weight.grad for j, block in zip(order, separate) if j == i)
            torch.testing.assert_close(tied.blocks[i].qkv.weight.grad, expected)

    def test_fla_routing_preserves_one_beta_per_head_and_reference_eval(self):
        cfg = dict(context=35, width=16, heads=4, layers=4, position_encoding="rope",
                   mixer="qkda", kda_bf16=True)
        torch.manual_seed(42)
        ref = ByteTransformer(**cfg)
        torch.manual_seed(42)
        actual = ByteTransformer(**cfg, kda_kernel="fla")
        x = torch.randint(256, (2, 35))

        def fake(q, k, v, g, beta):
            self.assertEqual(beta.shape, (2, 4, 35, 1))
            self.assertEqual(g.shape, q.shape)
            self.assertEqual(q.dtype, torch.bfloat16)
            b = beta.expand_as(k)
            return gdn2_chunkwise(q, k, v, b, b, g)

        with patch("experiments.byte_transformer.model.fla_kda", side_effect=fake) as kernel:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                torch.testing.assert_close(actual(x), ref(x))
            actual.eval()
            ref.eval()
            torch.testing.assert_close(actual(x), ref(x))
            self.assertEqual(kernel.call_count, 2)


if __name__ == "__main__":
    unittest.main()
