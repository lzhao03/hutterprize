import math
import unittest

import torch
import torch.nn.functional as F

from .model import ByteTransformer, apply_rope
from .optimizers import make_optimizer


def reference_mix(states: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    # Explicit sum over sources for one query, before any token attention.
    normalized = [s / (s.square().mean(-1, keepdim=True) + 1e-6).sqrt() for s in states]
    logits = torch.stack([(s * query).sum(-1) / math.sqrt(query.numel()) for s in normalized], dim=-1)
    probs = logits.softmax(-1)
    return sum(s * probs[..., i, None] for i, s in enumerate(normalized))


class TestBlockAttentionResiduals(unittest.TestCase):
    def setUp(self) -> None:
        self.config = dict(width=16, context=8, layers=4, heads=2, position_encoding="rope",
                           loop_middle=True, ppmd_match=True)
        torch.manual_seed(3)
        self.ids = torch.randint(256, (2, 8))
        self.features = dict(ppmd_log_probs=torch.randn(2, 8, 256),
                             match_byte=torch.randint(257, (2, 8)), match_length=torch.randint(16, (2, 8)))

    def test_learned_reads_match_explicit_sublayer_and_boundary_reference(self) -> None:
        model = ByteTransformer(**self.config, block_attention_residuals=True)
        for key, parameter in model.named_parameters():
            if "attn_res" in key or any(x in key for x in ("ppmd_", "match_")):
                with torch.no_grad():
                    parameter.normal_(std=0.1)
        prior = self.features["ppmd_log_probs"]
        prior = prior - prior.mean(-1, keepdim=True)
        h = model.emb(self.ids) + model.ppmd_proj(prior)
        h = h + model.match_byte_emb(self.features["match_byte"]) + model.match_length_emb(self.features["match_length"])
        sources: list[torch.Tensor] = []
        for i, block_no in enumerate((0, 1, 2, 1, 2, 3)):
            block = model.blocks[block_no]
            inputs = ([reference_mix(sources + [h], q) for q in block.attn_res_qkv.query.T]
                      if i else [h, h, h])
            q, k, v = [F.linear(block.n1(s), w, b).reshape(2, 8, 2, 8).transpose(1, 2)
                       for s, w, b in zip(inputs, block.qkv.weight.chunk(3), block.qkv.bias.chunk(3), strict=True)]
            attn = F.scaled_dot_product_attention(apply_rope(q, model.rope_cos, model.rope_sin),
                                                  apply_rope(k, model.rope_cos, model.rope_sin), v, is_causal=True)
            branch = block.out(attn.transpose(1, 2).reshape_as(h))
            if i in (0, 2, 4):
                sources.append(h)
                partial = branch
            else:
                partial = h + branch
            mlp_input = reference_mix(sources + [partial], block.attn_res_mlp.query[:, 0])
            h = partial + block.ff(block.n2(mlp_input))
        h = model.norm(reference_mix(sources + [h], model.final_attn_res.query[:, 0]))
        expected = F.linear(h, model.emb.weight) + model.ppmd_gate(h) * prior
        torch.testing.assert_close(model(self.ids, **self.features), expected, rtol=1e-5, atol=2e-6)

    def test_zero_queries_shared_init_causality_and_optimizer_updates(self) -> None:
        torch.manual_seed(42)
        baseline = ByteTransformer(**self.config)
        torch.manual_seed(42)
        model = ByteTransformer(**self.config, block_attention_residuals=True)
        for name, weight in baseline.state_dict().items():
            self.assertTrue(torch.equal(model.state_dict()[name], weight))
        opt = make_optimizer(model, "anvil2-only", total_steps=1000, cautious_decay=True)
        queries = [p for k, p in model.named_parameters() if "attn_res" in k]
        self.assertEqual(sum(p.numel() for p in queries), 14 * self.config["width"])
        self.assertTrue(all(p.requires_grad and p.count_nonzero().item() == 0 for p in queries))
        logits = model(self.ids, **self.features)
        short = model(self.ids[:, :4], **{k: v[:, :4] for k, v in self.features.items()})
        torch.testing.assert_close(logits[:, :4], short)
        F.cross_entropy(logits.flatten(0, 1), self.ids.flatten()).backward()
        opt.step()
        self.assertTrue(all(p.isfinite().all().item() and p.count_nonzero().item() > 0 for p in queries))
