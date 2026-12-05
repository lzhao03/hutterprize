import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .gdn2 import gdn2_chunkwise
from .model import ByteTransformer, KDABlock, RotaryBlock


def tiny_qkda(seed=42, *, kda_bf16=False):
    torch.manual_seed(seed)
    return ByteTransformer(
        context=40,
        width=16,
        heads=4,
        layers=4,
        position_encoding="rope",
        mixer="qkda",
        kda_bf16=kda_bf16,
    )


def sequential_kda_block(block, x):
    b, t, _ = x.shape
    h = block.n1(x)
    q, k, v = (
        block.qkv(h)
        .reshape(b, t, 3, block.heads, -1)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    logits = block.kda_gates(h)
    forget, strength, output = logits.split(
        [block.width, block.heads, block.width], dim=-1
    )
    log_decay = -0.5 * (
        forget.float().reshape(b, t, block.heads, -1).transpose(1, 2) - 2
    ).sigmoid()
    beta = strength.float().transpose(1, 2).sigmoid()
    q = F.normalize(F.silu(q.float()), dim=-1)
    k = F.normalize(F.silu(k.float()), dim=-1)
    v = v.float()

    head_dim = q.size(-1)
    state = torch.zeros(b, block.heads, head_dim, head_dim, dtype=q.dtype)
    outputs = []
    for index in range(t):
        decayed = log_decay[:, :, index].exp().unsqueeze(-1) * state
        key = k[:, :, index]
        correction = v[:, :, index] - (key.unsqueeze(-1) * decayed).sum(-2)
        state = decayed + beta[:, :, index].unsqueeze(-1).unsqueeze(-1) * (
            key.unsqueeze(-1) * correction.unsqueeze(-2)
        )
        outputs.append(
            (q[:, :, index].unsqueeze(-2) @ state).squeeze(-2) / (head_dim**0.5)
        )
    mixed = torch.stack(outputs, dim=2)
    mixed = F.rms_norm(mixed, (mixed.size(-1),), eps=1e-5)
    mixed = mixed.transpose(1, 2).reshape(b, t, block.width).to(h.dtype)
    mixed = mixed * output.sigmoid()
    x = x + block.out(mixed)
    return x + block.ff(block.n2(x))


class TestQKDAModel(unittest.TestCase):
    def test_alternating_layers_independent_weights_and_shared_initialization(self):
        model = tiny_qkda()
        self.assertEqual(
            tuple(type(block) for block in model.blocks),
            (RotaryBlock, KDABlock, RotaryBlock, KDABlock),
        )
        self.assertIsNot(model.blocks[1], model.blocks[3])
        self.assertNotEqual(
            model.blocks[1].kda_gates.weight.data_ptr(),
            model.blocks[3].kda_gates.weight.data_ptr(),
        )
        self.assertNotEqual(
            model.blocks[0].qkv.weight.data_ptr(),
            model.blocks[2].qkv.weight.data_ptr(),
        )

        torch.manual_seed(42)
        plain = ByteTransformer(
            context=40, width=16, heads=4, layers=4, position_encoding="rope"
        )
        qkda_state = model.state_dict()
        for name, value in plain.state_dict().items():
            self.assertIn(name, qkda_state)
            self.assertTrue(torch.equal(value, qkda_state[name]), name)

    def test_prefix_row_independence_and_gate_gradients(self):
        model = tiny_qkda().eval()
        torch.manual_seed(7)
        x1 = torch.randint(0, 256, (2, 35))
        x2 = x1.clone()
        x2[:, 34:] = torch.randint(0, 256, (2, 1))
        x3 = x1.clone()
        x3[1] = torch.randint(0, 256, (35,))
        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)
            out3 = model(x3)
        torch.testing.assert_close(out1[0, :34], out2[0, :34], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(out1[0], out3[0], rtol=2e-5, atol=2e-5)

        model.zero_grad(set_to_none=True)
        targets = torch.randint(0, 256, (2, 35))
        loss = F.cross_entropy(model(x1).reshape(-1, 256), targets.reshape(-1))
        loss.backward()
        for block in model.blocks:
            if isinstance(block, KDABlock):
                gradient = block.kda_gates.weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_kda_block_matches_independent_sequential_recurrence(self):
        torch.manual_seed(19)
        block = tiny_qkda(seed=19).blocks[1].eval()
        x = torch.randn(2, 35, 16)
        cos = torch.zeros(40, 2)
        sin = torch.zeros(40, 2)
        with torch.no_grad():
            actual = block(x, cos, sin)
            expected = sequential_kda_block(block, x)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_bf16_core_entry_exit_dtypes_and_eager_fp32_fallback(self):
        m = tiny_qkda(kda_bf16=True)
        x = torch.randint(0, 256, (2, 35))
        observed = []

        def traced(q, k, v, beta, write, g):
            out = gdn2_chunkwise(q, k, v, beta, write, g)
            observed.append((q.dtype, k.dtype, v.dtype, beta.dtype, write.dtype, g.dtype, out.dtype))
            return out

        with patch('experiments.byte_transformer.model.gdn2_chunkwise', side_effect=traced):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                m(x)
            m.eval()(x)
        bf, fp = torch.bfloat16, torch.float32
        self.assertEqual(observed, [(bf, bf, bf, bf, bf, fp, bf)] * 2 + [(fp,) * 7] * 2)

    def test_aot_eager_bf16_core_logits_and_gate_gradients_match_fp32(self):
        new = torch.compile(
            tiny_qkda(kda_bf16=True), backend='aot_eager', fullgraph=True, dynamic=False
        )
        ref = tiny_qkda()
        x = torch.randint(0, 256, (2, 35))
        y = torch.randint(0, 256, (2, 35))

        with torch.autocast('cpu', dtype=torch.bfloat16):
            new_logits = new(x)
        new_loss = F.cross_entropy(new_logits.float().reshape(-1, 256), y.reshape(-1))
        new_loss.backward()

        with torch.autocast('cpu', dtype=torch.bfloat16):
            ref_logits = ref(x)
        ref_loss = F.cross_entropy(ref_logits.float().reshape(-1, 256), y.reshape(-1))
        ref_loss.backward()

        torch.testing.assert_close(new_logits.float(), ref_logits.float(), atol=.02, rtol=.08)
        for index in (1, 3):
            new_gradient = new.blocks[index].kda_gates.weight.grad
            ref_gradient = ref.blocks[index].kda_gates.weight.grad
            for gradient in (new_gradient, ref_gradient):
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 0.0)
            cosine = F.cosine_similarity(
                new_gradient.float().flatten(), ref_gradient.float().flatten(), dim=0
            )
            self.assertGreater(float(cosine), 0.98)



class TestKDABF16ChunkStability(unittest.TestCase):
    def test_long_chunk_block_substitution_avoids_cancellation(self):
        torch.manual_seed(8)
        q = F.normalize(torch.randn(1, 1, 1024, 64), dim=-1).bfloat16()
        k = F.normalize(torch.ones_like(q).float(), dim=-1).bfloat16()
        v = torch.randn_like(q)
        beta = torch.full_like(q, .875)
        g = torch.full_like(q, -.04, dtype=torch.float32)
        got = gdn2_chunkwise(q, k, v, beta, beta, g)
        want = gdn2_chunkwise(
            q.float(), k.float(), v.float(), beta.float(), beta.float(), g, chunk_size=4
        )
        self.assertTrue(torch.isfinite(got).all())
        self.assertLess(float((got.float() - want).norm() / want.norm()), .05)


if __name__ == "__main__":
    unittest.main()
