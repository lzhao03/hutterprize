import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .model import ByteTransformer, InklingLoopMessageGate, InklingRelativePositionBias, apply_rope
from .optimizers import make_optimizer


def reference_mix(states: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
    # Explicit sum over sources for one query, before any token attention.
    normalized = [s / (s.square().mean(-1, keepdim=True) + 1e-6).sqrt() for s in states]
    logits = torch.stack([(s * query).sum(-1) / math.sqrt(query.numel()) for s in normalized], dim=-1)
    probs = logits.softmax(-1)
    return sum(s * probs[..., i, None] for i, s in enumerate(normalized))


class TestInklingRelativePositionBias(unittest.TestCase):
    def test_matches_direct_distance_scores_and_gradients(self) -> None:
        torch.manual_seed(19)
        for window in (0, 4):
            with self.subTest(window=window):
                layer = InklingRelativePositionBias(32, 4, window)
                with torch.no_grad():
                    layer.project.weight.mul_(25)
                    layer.gain.normal_(mean=1, std=0.2)
                x = torch.randn(2, 9, 32, requires_grad=True)
                actual = layer(x)
                coeff = layer.project(x).unflatten(-1, (4, 16)) * layer.gain
                coeff = coeff * (8 / (coeff.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
                rows = []
                for query in range(x.size(1)):
                    row = []
                    for key in range(x.size(1)):
                        distance = query - key
                        if 0 <= distance < layer.extent:
                            row.append(coeff[:, query] @ layer.basis[:, distance])
                        else:
                            row.append(torch.zeros_like(coeff[:, query, :, 0]))
                    rows.append(torch.stack(row, dim=-1))
                reference = torch.stack(rows, dim=-2)
                torch.testing.assert_close(actual, reference)
                grad = torch.randn_like(actual)
                parameters = (x, *layer.parameters())
                actual_grads = torch.autograd.grad(actual, parameters, grad)
                reference_grads = torch.autograd.grad(reference, parameters, grad)
                torch.testing.assert_close(actual_grads, reference_grads, rtol=1e-5, atol=3e-6)


class TestInklingLoopMessageGate(unittest.TestCase):
    def test_matches_separate_forget_and_receive_projections(self) -> None:
        gate = InklingLoopMessageGate(width=8, rank=4)
        current, message = [torch.randn(2, 5, 8, requires_grad=True) for _ in range(2)]
        actual = gate(current, message)
        normalized = [state / (state.square().mean(-1, keepdim=True) + 1e-6).sqrt()
                      for state in (current, message)]
        z = normalized[0] @ gate.down.weight[:, :8].T + normalized[1] @ gate.down.weight[:, 8:].T
        forget = (z @ gate.out.weight[:8].T).tanh()
        receive = (z @ gate.out.weight[8:].T).tanh()
        expected = (1 - forget) * current + receive * message
        torch.testing.assert_close(actual, expected)
        inputs = (current, message, *gate.parameters())
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, inputs, upstream)
        expected_grads = torch.autograd.grad(expected, inputs, upstream)
        torch.testing.assert_close(actual_grads, expected_grads, atol=1e-7, rtol=1e-5)

    def test_bookend_repeated_passes_restart_and_read_the_preceding_pass(self) -> None:
        for passes in (2, 3):
            with self.subTest(passes=passes):
                self._check_bookend_message_passes(passes)

    def test_independent_final_block_starts_with_tied_model_outputs(self) -> None:
        config = dict(context=8, width=32, position_encoding="rope", loop_middle=True,
                      bookend_loop=True, bookend_window=4, block_attention_residuals=True,
                      attn_res_window_query=True, inkling_loop_message_gates=True,
                      inkling_attention_sink=True)
        torch.manual_seed(42)
        tied = ByteTransformer(**config, layers=4)
        torch.manual_seed(42)
        untied = ByteTransformer(**config, layers=5)
        self.assertEqual(untied.loop_order, (0, 3, 1, 2, 1, 2, 4))
        self.assertEqual([block.attention_window for block in untied.blocks], [0, 0, 0, 4, 0])
        self.assertIsNot(untied.blocks[0].qkv.weight, untied.blocks[4].qkv.weight)
        ids = torch.randint(0, 256, (2, 8))
        actual = untied(ids)
        torch.testing.assert_close(actual, tied(ids))
        update, = torch.autograd.grad(actual.square().mean(), (untied.blocks[4].ff[0].weight,))
        self.assertTrue(update.isfinite().all() and update.norm() > 0)

    def _check_bookend_message_passes(self, passes: int) -> None:
        config = dict(context=8, width=32, layers=4, position_encoding="rope", loop_middle=True,
                      bookend_loop=True, bookend_window=4, block_attention_residuals=True,
                      attn_res_window_query=True, bookend_passes=passes)
        torch.manual_seed(42)
        control = ByteTransformer(**config)
        next_random = torch.rand(2)
        torch.manual_seed(42)
        model = ByteTransformer(**config, inkling_loop_message_gates=True)
        self.assertEqual(control.loop_order, (0, 3) + (1, 2) * passes + (0,))
        self.assertEqual(model.loop_order, control.loop_order)
        torch.testing.assert_close(torch.rand(2), next_random)
        for name, value in control.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name])

        first, last = model.blocks[1:3]
        first_inputs, partials, updates, messages = [], [], [], []
        first.attn_res_qkv.register_forward_pre_hook(lambda _, args: first_inputs.append(args))
        last.attn_res_mlp.register_forward_pre_hook(lambda _, args: partials.append(args[1]))
        last.ff.register_forward_hook(lambda _, args, result: updates.append(result))
        for block in (first, last):
            for gate in block.loop_message_gates:
                gate.register_forward_pre_hook(lambda _, args: messages.append(args[1]))
        logits = model(torch.randint(0, 256, (2, 8)))
        self.assertEqual(len(first_inputs), passes)
        self.assertEqual(len(messages), 8 * (passes - 1))
        for repeat in range(1, passes):
            self.assertIs(first_inputs[0][0], first_inputs[repeat][0])
            self.assertIs(first_inputs[0][1], first_inputs[repeat][1])
            expected = F.rms_norm(partials[repeat - 1] + updates[repeat - 1], (32,), eps=1e-6)
            torch.testing.assert_close(tuple(messages[8 * (repeat - 1):8 * repeat]), (expected,) * 8)
        grads = torch.autograd.grad(logits.square().mean(),
                                    (*first.loop_message_gates.parameters(), *last.loop_message_gates.parameters()))
        self.assertTrue(all(g.isfinite().all() and g.norm() > 0 for g in grads))


class TestInklingAttentionOutputGate(unittest.TestCase):
    def test_output_gate_uses_query_input_and_precedes_output_projection(self) -> None:
        config = dict(width=32, context=8, heads=4, layers=1, position_encoding="rope")
        torch.manual_seed(42)
        baseline = ByteTransformer(**config)
        next_random = torch.rand(3)
        torch.manual_seed(42)
        model = ByteTransformer(**config, inkling_attention_output_gate=True)
        torch.testing.assert_close(torch.rand(3), next_random)
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name])

        block = model.blocks[0]
        x = torch.randn(2, 8, 32)
        mix = torch.randn(2, 4, 8, 8)
        inputs = (x, torch.randn_like(x), torch.randn_like(x))
        reshaped = mix.transpose(1, 2).reshape_as(x)
        with patch.object(block, "_causal_attention", return_value=mix):
            initial = block.attention(x, model.rope_cos, model.rope_sin, inputs)
            torch.testing.assert_close(initial, block.out(0.5 * reshaped))
            with torch.no_grad():
                block.attention_output_gate.weight.normal_(std=0.2)
            actual = block.attention(x, model.rope_cos, model.rope_sin, inputs)
        gates = (block.n1(x) @ block.attention_output_gate.weight.T).sigmoid()
        torch.testing.assert_close(actual, block.out(reshaped * gates))
        grad, = torch.autograd.grad(actual.square().mean(), block.attention_output_gate.parameters())
        self.assertTrue(grad.isfinite().all() and grad.norm() > 0)


class TestInklingAttentionSink(unittest.TestCase):
    def test_attention_matches_a_zero_value_sink(self) -> None:
        for position_encoding, window in (("rope", 0), ("inkling_relative", 3)):
            with self.subTest(position_encoding=position_encoding, window=window):
                config = dict(width=32, context=8, heads=4, layers=1, position_encoding=position_encoding)
                torch.manual_seed(42)
                baseline = ByteTransformer(**config)
                next_random = torch.rand(3)
                torch.manual_seed(42)
                model = ByteTransformer(**config, inkling_attention_sink=True)
                torch.testing.assert_close(torch.rand(3), next_random)
                for name, expected in baseline.state_dict().items():
                    torch.testing.assert_close(model.state_dict()[name], expected)

                block = model.blocks[0]
                block.attention_window = window
                with torch.no_grad():
                    block.attention_sink.weight.normal_(std=0.2)
                x = torch.randn(2, 8, 32, requires_grad=True)
                inputs = (x, torch.randn_like(x), torch.randn_like(x))
                with patch.object(block, "_attention_with_sink", wraps=block._attention_with_sink) as captured:
                    actual = block.attention(x, model.rope_cos, model.rope_sin, inputs)
                q, k, v, sink, scale, bias = captured.call_args.args
                torch.testing.assert_close(sink, block.attention_sink(block.n1(x)).transpose(1, 2))
                distance = torch.arange(8)[:, None] - torch.arange(8)[None, :]
                allowed = distance >= 0
                if window:
                    allowed = allowed & (distance < window)
                if bias is None:
                    bias = torch.zeros_like(distance, dtype=x.dtype).expand(*sink.shape, -1)
                mask = torch.cat((bias.masked_fill(~allowed, -torch.inf), sink[..., None]), dim=-1)
                k = torch.cat((k, torch.zeros_like(k[..., :1, :])), dim=-2)
                v = torch.cat((v, torch.zeros_like(v[..., :1, :])), dim=-2)
                reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
                reference = block.out(reference.transpose(1, 2).reshape_as(x))
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-7)
                params = (x, block.attention_sink.weight)
                upstream = torch.randn_like(actual)
                actual_grads = torch.autograd.grad(actual, params, upstream, retain_graph=True)
                expected_grads = torch.autograd.grad(reference, params, upstream)
                torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-5, atol=2e-7)


class TestInklingAttentionNormalization(unittest.TestCase):
    def test_norm_flags_change_only_the_selected_attention_inputs(self) -> None:
        config = dict(width=32, context=8, layers=4, heads=4, position_encoding="rope", loop_middle=True)
        torch.manual_seed(42)
        baseline = ByteTransformer(**config)
        x = torch.randn(2, 8, 32)
        with torch.no_grad():
            baseline.blocks[0].qkv.weight.mul_(20)

        def attention_inputs(model):
            block = model.blocks[0]
            with patch.object(block, "_causal_attention", side_effect=lambda q, k, v, scale: v) as captured:
                block.attention(x, model.rope_cos, model.rope_sin)
            return captured.call_args.args[:3]

        q, k, v = attention_inputs(baseline)
        for options in (dict(qk_l2_mode="inkling_clip"), dict(value_rms_norm=True)):
            with self.subTest(options=options):
                model = ByteTransformer(**config, **options)
                model.load_state_dict(baseline.state_dict(), strict="value_rms_norm" in options)
                actual_q, actual_k, actual_v = attention_inputs(model)
                if "qk_l2_mode" in options:
                    limit = 2 * math.sqrt(q.size(-1))
                    self.assertGreater(q.norm(dim=-1).max().item(), limit)
                    for actual, previous in ((actual_q, q), (actual_k, k)):
                        scale = (limit / (previous.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
                        torch.testing.assert_close(actual, previous * scale)
                    torch.testing.assert_close(actual_v, v)
                else:
                    torch.testing.assert_close(actual_q, q)
                    torch.testing.assert_close(actual_k, k)
                    torch.testing.assert_close(actual_v, v * (v.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt())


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

    def test_six_block_boundary_reads_match_reference_and_share_queries(self) -> None:
        config = dict(self.config, layers=6, ppmd_match=False, loop_middle_pairs=True,
                      block_attention_residuals=True, attn_res_boundary_only=True)
        model = ByteTransformer(**config, fp16_residual=True)
        depth_queries = {name for name, _ in model.named_parameters() if "attn_res" in name}
        self.assertEqual(depth_queries, {
            "blocks.2.attn_res_boundary.query",
            "blocks.4.attn_res_boundary.query",
            "final_attn_res.query",
        })
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in depth_queries:
                    parameter.normal_(std=0.1)

        completed = []
        h = model.emb(self.ids)
        for visit, index in enumerate((0, 1, 2, 1, 2, 3, 4, 3, 4, 5)):
            block = model.blocks[index]
            if visit % 2 == 0:
                incoming = h
                if visit:
                    h = reference_mix(completed + [incoming], block.attn_res_boundary.query[:, 0])
                completed.append(incoming)
                h = block.attention(h, model.rope_cos, model.rope_sin)
                h = h + block.ff(block.n2(h))
            else:
                h = block(h, model.rope_cos, model.rope_sin)
        h = reference_mix(completed + [h], model.final_attn_res.query[:, 0])
        expected = F.linear(model.norm(h), model.emb.weight)
        result = model(self.ids)
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(result[:, :4], model(self.ids[:, :4]), rtol=1e-5, atol=2e-6)
        F.cross_entropy(result.flatten(0, 1), self.ids.flatten()).backward()
        for name, parameter in model.named_parameters():
            if name in depth_queries:
                self.assertTrue(parameter.grad.isfinite().all().item())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_turing_depth_read_matches_fp16_forward_and_backward(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
            self.skipTest("SM75 GPU required")
        from .model import BlockAttentionResidual
        from .turing_depth_read import _TuringDepthRead

        torch.manual_seed(19)
        for queries, sources in ((1, 1), (1, 4), (1, 5), (3, 2), (3, 4), (3, 5)):
            with self.subTest(queries=queries, sources=sources):
                ref = BlockAttentionResidual(256, queries).cuda()
                fused = _TuringDepthRead(256, queries).cuda()
                with torch.no_grad():
                    ref.query.normal_(std=0.1)
                    fused.load_state_dict(ref.state_dict())
                *completed, partial = (
                    torch.randn(2, 64, 256, device="cuda", dtype=torch.float16, requires_grad=True)
                    for _ in range(sources + 1)
                )
                expected = torch.stack(ref(tuple(completed), partial))
                actual = torch.stack(fused(tuple(completed), partial))
                grad = torch.randn_like(expected)
                ref_grads = torch.autograd.grad(expected, (*completed, partial, ref.query), grad)
                fused_grads = torch.autograd.grad(actual, (*completed, partial, fused.query), grad)
                for got, want in zip((actual, *fused_grads), (expected, *ref_grads), strict=True):
                    error = (got.float() - want.float()).norm() / want.float().norm()
                    self.assertLess(error.item(), 0.001)
