import copy
import unittest

import numpy as np
import torch

from .block_shampoo import BlockShampoo


def inverse_fourth_root(gram: np.ndarray, epsilon: float, root_epsilon: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(gram)
    ridge = max(epsilon**2, root_epsilon * max(0.0, values[-1]))
    return vectors @ np.diag((values.clip(min=0) + ridge) ** -0.25) @ vectors.T


class TestBlockShampoo(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and str(torch.version.cuda).startswith("12.8"),
                         "requires the CUDA 12.8 cuSOLVER backend")
    def test_batched_gpu_roots_and_update_match_fp64_oracle(self) -> None:
        from .shampoo_batched_eigh import batched_fp64_inverse_fourth_root
        from .shampoo_root_accuracy import reference_roots, root_accuracy

        gen = torch.Generator().manual_seed(718)
        u = torch.randn(128, generator=gen)
        thin = torch.randn(128, 16, generator=gen)
        left = torch.stack((u.outer(u), thin @ thin.T, torch.zeros(128, 128)))
        factors = torch.cat((left, left.flip(0))).cuda()
        moment = torch.randn((3, 128, 128), generator=gen).cuda()
        moment[2].zero_()
        cached = batched_fp64_inverse_fourth_root(factors, 1e-8, 1e-6)
        errors = root_accuracy(cached, reference_roots(factors), moment)
        self.assertEqual(cached.dtype, torch.float32)
        self.assertLess(errors["root_rel_max"], 1e-4)
        self.assertLess(errors["grafted_update_rel_max"], 1e-4)
        self.assertEqual(errors["zero_reference_nonzero_candidate_tiles"], 0)

    def test_tiled_steps_match_dense_history_with_stale_roots_and_cautious_decay(self) -> None:
        rng = np.random.default_rng(281)
        initial = rng.normal(size=(4, 6)).astype(np.float32)
        expected = initial.astype(np.float64)
        actual = torch.nn.Parameter(torch.from_numpy(initial.copy()))
        block_size, frequency = 2, 3
        beta1, beta2, epsilon, root_epsilon = 0.7, 0.8, 1e-5, 0.002
        lr, decay = 0.002, 0.3
        optimizer = BlockShampoo(
            [actual], lr=lr, block_size=block_size, precondition_frequency=frequency,
            betas=(beta1, beta2), epsilon=epsilon, root_epsilon=root_epsilon,
            weight_decay=decay, cautious_decay=True,
        )
        history = rng.normal(size=(7, *initial.shape)).astype(np.float32)
        history[:, :2, :2] = 0
        history[0, 2:4, 2:4] = [[1, 2], [2, 4]]
        for step, gradient in enumerate(history, 1):
            actual.grad = torch.from_numpy(gradient.copy())
            optimizer.step()
            refresh = 1 + frequency * ((step - 1) // frequency)
            ages = np.arange(step - 1, -1, -1)
            root_weights = beta2 ** np.arange(refresh - 1, -1, -1)
            for row in range(0, expected.shape[0], block_size):
                for column in range(0, expected.shape[1], block_size):
                    tile = np.s_[row:row + block_size, column:column + block_size]
                    grads = history[(slice(0, step), *tile)].astype(np.float64)
                    m = np.average(grads, axis=0, weights=beta1**ages)
                    v = np.average(grads**2, axis=0, weights=beta2**ages)
                    past = grads[:refresh]
                    transposed = past.swapaxes(1, 2)
                    left = np.average(past @ transposed, axis=0, weights=root_weights)
                    right = np.average(transposed @ past, axis=0, weights=root_weights)
                    direction = inverse_fourth_root(left, epsilon, root_epsilon) @ m
                    direction = direction @ inverse_fourth_root(right, epsilon, root_epsilon)
                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        direction *= np.linalg.norm(m / (np.sqrt(v) + epsilon)) / norm
                    before = expected[tile]
                    aligned = before * direction > 0
                    expected[tile] = before - (decay * lr**2 / 3e-4) * before * aligned - lr * direction
            torch.testing.assert_close(actual.double(), torch.from_numpy(expected), rtol=1e-6, atol=3e-7)

    def test_checkpoint_preserves_cached_roots_at_refresh_boundary(self) -> None:
        generator = torch.Generator().manual_seed(9187)
        shapes = [(4, 2), (2, 4)]
        params = [torch.nn.Parameter(torch.randn(shape, generator=generator)) for shape in shapes]

        def make_optimizer(params: list[torch.nn.Parameter]) -> BlockShampoo:
            return BlockShampoo(params, lr=0.001, block_size=2, precondition_frequency=3)

        optimizer = make_optimizer(params)
        for _ in range(2):
            for param in params:
                param.grad = torch.randn(param.shape, generator=generator)
            optimizer.step()

        restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        restored = make_optimizer(restored_params)
        restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for _ in range(5):
            for param, restored_param in zip(params, restored_params, strict=True):
                gradient = torch.randn(param.shape, generator=generator)
                param.grad = gradient.clone()
                restored_param.grad = gradient
            optimizer.step()
            restored.step()
            for param, restored_param in zip(params, restored_params, strict=True):
                torch.testing.assert_close(param, restored_param, rtol=0, atol=0)
