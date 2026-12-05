import math
import unittest

import torch

from .model import ByteTransformer


def reference_attention(model: ByteTransformer, x: torch.Tensor, mode: str) -> torch.Tensor:
    block = model.blocks[0]
    b, t, width = x.shape
    heads, dim = block.heads, width // block.heads
    q, k, v = block.qkv(block.n1(x)).reshape(b, t, 3, heads, dim).unbind(2)
    if mode == "inkling_clip":
        q = q * block.qk_query_scale
        limit = 2 * math.sqrt(dim)
        q, k = [head / ((head.square().sum(-1, keepdim=True).sqrt() + 1e-6) / limit).clamp_min(1)
                for head in (q, k)]
    elif mode == "unit":
        q, k = [head / head.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6) for head in (q, k)]
    rotations = torch.complex(model.rope_cos[:t], model.rope_sin[:t])[:, None, :]
    q, k = [torch.view_as_real(torch.view_as_complex(head.reshape(b, t, heads, -1, 2).contiguous()) * rotations)
            .flatten(-2) for head in (q, k)]
    scores = torch.einsum("bthd,bshd->bhts", q, k) * (dim ** (0.5 if mode == "unit" else -0.5))
    future = torch.ones(t, t, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(-1)
    return block.out(torch.einsum("bhts,bshd->bthd", weights, v).reshape_as(x))


class TestQKL2(unittest.TestCase):
    config = dict(context=8, width=16, heads=2, layers=4, position_encoding="rope", loop_middle=True, ppmd_match=True)

    def test_attention_outputs_and_gradients_against_reference(self) -> None:
        for mode in ("none", "inkling_clip", "unit"):
            with self.subTest(mode=mode):
                torch.manual_seed(17)
                model = ByteTransformer(**self.config, qk_l2_mode=mode)
                block = model.blocks[0]
                with torch.no_grad():
                    # Exercise clipped and untouched heads at once.
                    projections = block.qkv.weight.view(3, 2, 8, 16)
                    projections[:2, 0].mul_(.1)
                    projections[:2, 1].mul_(12)
                    if mode == "inkling_clip":
                        block.qk_query_scale.copy_(torch.linspace(.25, 1.75, 16).view(2, 8))
                x = torch.randn(2, 7, 16, requires_grad=True)
                actual = block.attention(x, model.rope_cos, model.rope_sin)
                ref = reference_attention(model, x, mode)
                torch.testing.assert_close(actual, ref, atol=4e-6, rtol=3e-5)
                cotangent = torch.randn_like(actual)
                leaves = [x, block.qkv.weight]
                if mode == "inkling_clip":
                    leaves.append(block.qk_query_scale)
                ga = torch.autograd.grad(actual, leaves, cotangent)
                gr = torch.autograd.grad(ref, leaves, cotangent)
                for a, r in zip(ga, gr, strict=True):
                    torch.testing.assert_close(a, r, atol=2e-5, rtol=1e-4)

    def test_shared_initialization_and_loop_causality(self) -> None:
        torch.manual_seed(5)
        control = ByteTransformer(**self.config)
        ids = torch.randint(256, (1, 8))
        kwargs = dict(ppmd_log_probs=torch.randn(1, 8, 256), match_byte=ids, match_length=ids % 16)
        for mode in ("none", "inkling_clip", "unit"):
            with self.subTest(mode=mode):
                torch.manual_seed(5)
                model = ByteTransformer(**self.config, qk_l2_mode=mode)
                weights = dict(model.named_parameters())
                for name, old in control.named_parameters():
                    self.assertTrue(torch.equal(weights.pop(name), old), name)
                self.assertEqual(set(weights), {f"blocks.{i}.qk_query_scale" for i in range(4)}
                                 if mode == "inkling_clip" else set())
                for gain in weights.values():
                    self.assertEqual(gain.shape, (2, 8))
                    self.assertTrue(torch.all(gain == 1))
                logits = model(ids, **kwargs)
                prefix = model(ids[:, :4], **{k: v[:, :4] for k, v in kwargs.items()})
                torch.testing.assert_close(logits[:, :4], prefix)
                if mode == "none":
                    self.assertTrue(torch.equal(logits, control(ids, **kwargs)))
