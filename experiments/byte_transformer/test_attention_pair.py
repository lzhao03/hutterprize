import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .gdn2 import gdn2_chunkwise
from .model import ByteTransformer, apply_rope
from .turing_weight_grad import enable_turing_split_weight_grad


class TestAttentionPair(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_fused_qk_clip_and_rope_matches_reference_gradients(self) -> None:
        from .turing_qk_rope import clip_and_rotate

        generator = torch.Generator(device="cuda").manual_seed(37)
        shape = (2, 1024, 4, 64)
        scales = torch.tensor((0.5, 3.0), device="cuda", dtype=torch.float16).view(2, 1, 1, 1)
        q, k = [
            (torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) * scales)
            .transpose(1, 2).requires_grad_()
            for _ in range(2)
        ]
        gain = (torch.rand((4, 64), device="cuda", generator=generator) + 0.5).requires_grad_()
        phase = torch.randn((1024, 32), device="cuda", generator=generator)
        cos, sin = phase.cos(), phase.sin()

        def reference(x):
            factor = (16.0 / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
            return apply_rope((x * factor).half(), cos, sin)

        actual = clip_and_rotate(q, k, gain, cos, sin)
        expected = (reference(q.float() * gain[:, None, :]), reference(k.float()))
        gradients = tuple(
            torch.randn((2, 4, 1024, 128), device="cuda", dtype=torch.float16, generator=generator)[..., ::2]
            for _ in range(2)
        )
        for got, want in zip(
            (*actual, *torch.autograd.grad(actual, (q, k, gain), gradients)),
            (*expected, *torch.autograd.grad(expected, (q, k, gain), gradients)),
            strict=True,
        ):
            error = (got.float() - want.float()).norm() / want.float().norm()
            self.assertLess(error.item(), 0.001)

    def test_loop_has_four_weight_sets_and_accumulates_both_uses(self) -> None:
        self.check_loop(4, (0, 1, 2, 1, 2, 3))

    def test_six_layers_repeat_the_middle_four(self) -> None:
        self.check_loop(6, (0, 1, 2, 3, 4, 1, 2, 3, 4, 5))

    def test_six_layers_repeat_each_middle_pair(self) -> None:
        self.check_loop(6, (0, 1, 2, 1, 2, 3, 4, 3, 4, 5), loop_middle_pairs=True)

    def test_bookend_loop_reuses_the_first_block_at_the_end(self) -> None:
        self.check_loop(4, (0, 3, 1, 2, 1, 2, 0), bookend_loop=True)

    def test_bookend_local_attention_uses_only_current_and_previous_window(self) -> None:
        model = ByteTransformer(width=16, heads=2, layers=4, context=12, position_encoding="rope",
                                loop_middle=True, bookend_loop=True, bookend_window=4)
        self.assertEqual([block.attention_window for block in model.blocks], [0, 0, 0, 4])
        query, key, value = [torch.randn(2, 2, 12, 8, requires_grad=True) for _ in range(3)]
        scores = query @ key.transpose(-1, -2) / (query.size(-1) ** 0.5)
        reference = []
        for token in range(query.size(-2)):
            start = max(0, token - 3)
            weights = scores[..., token:token+1, start:token+1].softmax(-1)
            reference.append(weights @ value[..., start:token+1, :])
        expected = torch.cat(reference, dim=-2)
        result = model.blocks[3]._causal_attention(query, key, value, None)
        torch.testing.assert_close(result, expected)
        for actual, target in zip(torch.autograd.grad(result.square().sum(), (query, key, value)),
                                  torch.autograd.grad(expected.square().sum(), (query, key, value)), strict=True):
            torch.testing.assert_close(actual, target)

    def test_fp16_residual_preserves_fp32_evaluation(self) -> None:
        cfg = dict(context=16, width=64, heads=4, layers=4, position_encoding="rope", loop_middle=True)
        stock = ByteTransformer(**cfg).eval()
        optimized = ByteTransformer(**cfg, fp16_residual=True).eval()
        optimized.load_state_dict(stock.state_dict(), strict=True)
        inputs = torch.randint(256, (2, 16))
        with torch.inference_mode():
            torch.testing.assert_close(optimized(inputs), stock(inputs), rtol=0, atol=0)

    def test_split_weight_grad_keeps_parameters_and_fp32_scores(self) -> None:
        model = ByteTransformer(
            context=16, width=256, heads=4, layers=4, position_encoding="rope",
            loop_middle=True, fp16_residual=True,
        ).eval()
        parameters = dict(model.named_parameters())
        inputs = torch.randint(256, (2, 16))
        with torch.inference_mode():
            reference = model(inputs)
            enable_turing_split_weight_grad(model)
            torch.testing.assert_close(model(inputs), reference, rtol=0, atol=0)
        self.assertEqual(parameters.keys(), dict(model.named_parameters()).keys())
        for name, parameter in model.named_parameters():
            self.assertIs(parameter, parameters[name])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_split_weight_grad_matches_fp16_linear(self) -> None:
        model = ByteTransformer(
            context=16, width=256, heads=4, layers=4, position_encoding="rope",
            loop_middle=True, fp16_residual=True,
        ).cuda()
        original = model.blocks[0].ff[0]
        enable_turing_split_weight_grad(model)
        split = model.blocks[0].ff[0]
        for rows in (31, 32):
            x = torch.randn(rows, 256, device="cuda", dtype=torch.float16, requires_grad=True)
            upstream = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
            with torch.autocast("cuda", dtype=torch.float16):
                expected = original(x)
                actual = split(x)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            gradients = x, original.weight, original.bias
            reference_grads = torch.autograd.grad(expected, gradients, upstream)
            split_grads = torch.autograd.grad(actual, gradients, upstream)
            for candidate, reference in zip(split_grads, reference_grads, strict=True):
                torch.testing.assert_close(candidate, reference, rtol=0.002, atol=0.002)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_fp16_residual_uses_half_activations_and_fp32_parameter_gradients(self) -> None:
        model = ByteTransformer(
            context=16, width=256, heads=4, layers=4, position_encoding="rope",
            loop_middle=True, fp16_residual=True,
        ).cuda()
        inputs = torch.randint(256, (2, 16), device="cuda")
        observed = []
        handle = model.blocks[0].n1.register_forward_hook(
            lambda _module, args, output: observed.append((args[0].dtype, output.dtype))
        )
        with handle, torch.autocast("cuda", dtype=torch.float16):
            logits = model(inputs)
        logits.float().square().mean().backward()
        self.assertEqual(observed, [(torch.float16, torch.float16)])
        for parameter in model.parameters():
            self.assertEqual(parameter.dtype, torch.float32)
            self.assertEqual(parameter.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def check_loop(self, layers: int, order: tuple[int, ...], **loop_config) -> None:
        cfg = dict(context=35, width=16, heads=4, layers=layers, position_encoding="rope")
        torch.manual_seed(42)
        original = ByteTransformer(**cfg)
        torch.manual_seed(42)
        tied = ByteTransformer(**cfg, loop_middle=True, **loop_config)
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
