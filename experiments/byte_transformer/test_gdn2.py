import unittest

import torch
import torch.nn.functional as F

from .gdn2 import gdn2_chunkwise
from .model import ByteTransformer


def sequential_reference(q, k, v, erase, write, log_decay):
    batch, heads, time, channels = q.shape
    state = torch.zeros(batch, heads, channels, channels, dtype=q.dtype)
    outputs = []
    for index in range(time):
        decayed = log_decay[:, :, index].exp().unsqueeze(-1) * state
        correction = write[:, :, index] * v[:, :, index] - (
            (erase[:, :, index] * k[:, :, index]).unsqueeze(-2) @ decayed
        ).squeeze(-2)
        state = decayed + k[:, :, index].unsqueeze(-1) * correction.unsqueeze(-2)
        outputs.append(
            (q[:, :, index].unsqueeze(-2) @ state).squeeze(-2) / (channels**0.5)
        )
    return torch.stack(outputs, dim=2)


def random_inputs(time=13, dtype=torch.float64):
    torch.manual_seed(13)
    q = torch.randn(2, 2, time, 4, dtype=dtype)
    k = F.normalize(torch.randn(2, 2, time, 4, dtype=dtype), dim=-1)
    v = torch.randn(2, 2, time, 4, dtype=dtype)
    erase = torch.rand(2, 2, time, 4, dtype=dtype)
    write = torch.rand(2, 2, time, 4, dtype=dtype)
    log_decay = -0.5 * torch.rand(2, 2, time, 4, dtype=dtype)
    return q, k, v, erase, write, log_decay


class TestGDN2Chunkwise(unittest.TestCase):
    def test_multichunk_outputs_and_input_gradients_match_sequential(self):
        base = random_inputs()
        inputs = tuple(x.detach().requires_grad_() for x in base)
        reference_inputs = tuple(x.detach().requires_grad_() for x in base)
        torch.manual_seed(91)
        probe = torch.randn(2, 2, 13, 4, dtype=torch.float64)

        actual = gdn2_chunkwise(*inputs, chunk_size=4)
        expected = sequential_reference(*reference_inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

        actual_gradients = torch.autograd.grad((actual * probe).sum(), inputs)
        expected_gradients = torch.autograd.grad((expected * probe).sum(), reference_inputs)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(
                actual_gradient, expected_gradient, rtol=1e-8, atol=1e-9
            )

    def test_single_chunk_matches_sequential(self):
        inputs = tuple(x[:, :, :1].contiguous() for x in random_inputs())
        torch.testing.assert_close(
            gdn2_chunkwise(*inputs, chunk_size=4),
            sequential_reference(*inputs),
            rtol=1e-9,
            atol=1e-10,
        )

    def test_suffix_and_other_batch_row_do_not_change_first_row_prefix(self):
        inputs = random_inputs()
        baseline = gdn2_chunkwise(*inputs, chunk_size=4)
        changed = [x.clone() for x in inputs]
        for tensor in changed:
            tensor[0, :, 8:] = torch.randn_like(tensor[0, :, 8:])
            tensor[1] = torch.randn_like(tensor[1])
        altered = gdn2_chunkwise(*changed, chunk_size=4)
        torch.testing.assert_close(
            baseline[0, :, :8], altered[0, :, :8], rtol=1e-10, atol=1e-11
        )

    def test_tied_scalar_gates_match_direct_kda_recurrence(self):
        q, k, v, _, _, log_decay = random_inputs()
        beta_value = 0.37
        beta = torch.full_like(q, beta_value)
        batch, heads, time, channels = q.shape
        state = torch.zeros(batch, heads, channels, channels, dtype=q.dtype)
        outputs = []
        for index in range(time):
            decayed = log_decay[:, :, index].exp().unsqueeze(-1) * state
            correction = v[:, :, index] - (
                k[:, :, index].unsqueeze(-2) @ decayed
            ).squeeze(-2)
            state = decayed + beta_value * (
                k[:, :, index].unsqueeze(-1) * correction.unsqueeze(-2)
            )
            outputs.append(
                (q[:, :, index].unsqueeze(-2) @ state).squeeze(-2) / (channels**0.5)
            )
        direct = torch.stack(outputs, dim=2)
        torch.testing.assert_close(
            gdn2_chunkwise(q, k, v, beta, beta, log_decay, chunk_size=4),
            direct,
            rtol=1e-9,
            atol=1e-10,
        )


class TestGDN2Model(unittest.TestCase):
    def test_shared_initialization_count_and_finite_gradient(self):
        torch.manual_seed(42)
        rope = ByteTransformer(
            context=16, width=16, heads=4, layers=2, position_encoding="rope"
        )
        torch.manual_seed(42)
        gdn = ByteTransformer(
            context=16,
            width=16,
            heads=4,
            layers=2,
            position_encoding="rope",
            mixer="gdn2",
        )
        gdn_state = gdn.state_dict()
        for name, value in rope.state_dict().items():
            if not name.startswith("pos."):
                self.assertTrue(torch.equal(value, gdn_state[name]), name)

        full = ByteTransformer(
            context=1024,
            width=256,
            heads=4,
            layers=6,
            position_encoding="rope",
            mixer="gdn2",
        )
        self.assertEqual(sum(p.numel() for p in full.parameters()), 6_377_472)

        x = torch.randint(0, 256, (1, 8))
        loss = gdn(x).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(gdn.blocks[0].gdn_gates.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
