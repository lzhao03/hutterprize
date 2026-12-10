import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.predictors.compare import PPMPredictor

from .model import ByteTransformer
from .ppm_features import (
    ensure_cpp_generator,
    full_distribution,
    generate_python,
    validate_cpp_generator,
)
import experiments.byte_transformer.train as train_module
from .train import PPMFeatureProvider, byte_classification_sums, make_optimizer


class TestByteTransformerModel(unittest.TestCase):
    def test_causal_prefix_invariance_plain_and_ppm(self):
        for ppm_input in (False, True):
            torch.manual_seed(7)
            model = ByteTransformer(
                context=8, width=16, heads=4, layers=2, ppm_input=ppm_input
            )
            model.eval()
            x1 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
            x2 = x1.clone()
            x2[:, 5:] = torch.tensor([[250, 251, 252]])
            q1 = torch.randint(0, 256, (1, 8, 256), dtype=torch.uint8)
            q2 = q1.clone()
            q2[:, 5:] = torch.randint(0, 256, (1, 3, 256), dtype=torch.uint8)
            with torch.no_grad():
                out1 = model(x1, q1 if ppm_input else None)
                out2 = model(x2, q2 if ppm_input else None)
            torch.testing.assert_close(out1[:, :5], out2[:, :5], rtol=1e-5, atol=1e-5)

    def test_plain_model_has_no_ppm_projection_or_input_requirement(self):
        model = ByteTransformer(context=4, width=16, heads=4, layers=1, ppm_input=False)
        self.assertIsNone(model.ppm_proj)
        with torch.no_grad():
            output = model(torch.zeros(1, 4, dtype=torch.long))
        self.assertEqual(output.shape, (1, 4, 256))


class TestOptimizers(unittest.TestCase):
    def test_cosine_lr_uses_the_full_schedule_horizon(self) -> None:
        horizon = 30_520
        rates = [train_module.update_lr("cosine", step, horizon) for step in (1, 6_104, horizon)]
        self.assertEqual((rates[0], rates[-1]), (1e-3, 5e-5))
        self.assertAlmostEqual(rates[1], 0.0009093060632952705, places=15)
        self.assertEqual(train_module.update_lr("cosine", 1, 1), 1e-3)

    def test_exponential_lr_uses_first_and_last_optimizer_updates(self):
        rates = [train_module.update_lr("exp", step, 5) for step in range(1, 6)]
        self.assertEqual((rates[0], rates[-1]), (1e-3, 5e-5))
        np.testing.assert_allclose(rates, np.geomspace(1e-3, 5e-5, 5))
        self.assertEqual(train_module.update_lr("exp", 1, 1), 1e-3)
        self.assertEqual(train_module.update_lr("flat", 24440, 24440), 3e-4)
        with self.assertRaises(ValueError):
            train_module.update_lr("exp", 0, 5)

    def test_muon_only_groups_matrices_and_freezes_nonmatrices(self):
        torch.manual_seed(11)
        model = ByteTransformer(context=8, width=16, heads=4, layers=2)
        opt = make_optimizer(model, "muon-only")
        self.assertIsInstance(opt, torch.optim.Muon)

        parameters = list(model.parameters())
        matrix_ids = {id(parameter) for parameter in parameters if parameter.ndim == 2}
        nonmatrix_ids = {id(parameter) for parameter in parameters if parameter.ndim != 2}
        optimizer_ids = {
            id(parameter)
            for group in opt.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(optimizer_ids, matrix_ids)
        self.assertTrue(matrix_ids)
        self.assertTrue(nonmatrix_ids)
        self.assertTrue(matrix_ids.isdisjoint(nonmatrix_ids))
        for parameter in parameters:
            self.assertEqual(parameter.requires_grad, parameter.ndim == 2)

        frozen_before = {
            id(parameter): parameter.detach().clone()
            for parameter in parameters
            if parameter.ndim != 2
        }
        matrix_before = {
            id(parameter): parameter.detach().clone()
            for parameter in parameters
            if parameter.ndim == 2
        }
        x = torch.randint(0, 256, (1, 8))
        loss = model(x).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()

        self.assertTrue(
            any(
                not torch.equal(matrix_before[id(parameter)], parameter.detach())
                for parameter in parameters
                if parameter.ndim == 2
            )
        )
        for parameter in parameters:
            if parameter.ndim != 2:
                self.assertTrue(
                    torch.equal(frozen_before[id(parameter)], parameter.detach())
                )

    def test_batch_metrics_logged_once_and_merged_with_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "run"
            output_dir.mkdir()
            args = SimpleNamespace(
                variant="plain",
                output_dir=output_dir,
                offset=0,
                nbytes=67,
                context=32,
                layers=1,
                compile_model=False,
                defer_mixer=False,
                batch_size=1,
                optimizer="adamw",
                epochs=1,
                eval_every=200,
                probe_blocks=1,
                train_log_every=1,
                trackio=True,
                precision="fp32",
            )
            logs = []

            def log(metrics, step):
                logs.append((step, dict(metrics)))

            with (
                patch.object(train_module, "resolve_device", return_value=torch.device("cpu")),
                patch.object(
                    train_module, "open",
                    return_value=io.BytesIO(bytes(range(67))), create=True,
                ),
            ):
                train_module.run(args, log)

            by_step = {step: metrics for step, metrics in logs}
            self.assertEqual(sorted(by_step), [0, 1, 2, 3])
            self.assertNotIn("train/batch_bits_per_byte", by_step[0])
            self.assertIn("train/batch_bits_per_byte", by_step[1])
            self.assertIn("probe/bits_per_byte", by_step[1])
            self.assertIn("train/batch_bits_per_byte", by_step[2])
            self.assertNotIn("evaluated_bytes", by_step[2])
            self.assertIn("train/batch_bits_per_byte", by_step[3])
            self.assertIn("full/bits_per_byte", by_step[3])
            self.assertEqual(len(logs), len(by_step))

    def test_adamw_optimizer_remains_available(self):
        model = ByteTransformer(context=4, width=16, heads=4, layers=1)
        opt = make_optimizer(model, "adamw")
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_fp16_training_skips_overflow_and_resumes(self):
        updates = []
        gradient_calls = 0

        def overflow_first_gradient(grad):
            nonlocal gradient_calls
            gradient_calls += 1
            if gradient_calls == 1:
                return torch.full_like(grad, torch.inf)
            return grad

        def make_optimizer_with_overflow(model, name, **kwargs):
            opt = make_optimizer(model, name, **kwargs)
            model.emb.weight.register_hook(overflow_first_gradient)
            opt.register_step_post_hook(
                lambda opt, args, kwargs: updates.append(gradient_calls)
            )
            return opt

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            args = SimpleNamespace(
                variant="rope",
                output_dir=output_dir,
                offset=0,
                nbytes=67,
                context=32,
                batch_size=1,
                layers=1,
                compile_model=False,
                defer_mixer=False,
                optimizer="anvil2-only",
                anvil_spectral_precision="fp16",
                cautious_decay=True,
                lr_schedule="cosine",
                epochs=1,
                eval_every=200,
                probe_blocks=1,
                train_log_every=0,
                trackio=False,
                precision="fp16",
            )
            with (
                patch.object(
                    train_module, "make_optimizer",
                    side_effect=make_optimizer_with_overflow,
                ),
                patch.object(
                    train_module, "open",
                    return_value=io.BytesIO(bytes(range(67))), create=True,
                ),
            ):
                train_module.run(args, lambda *args, **kwargs: None)
            checkpoint = torch.load(
                output_dir / "trained.pt", map_location="cpu", weights_only=True
            )

        self.assertEqual(gradient_calls, 3)
        self.assertEqual(updates, [2, 3])
        for tensor in checkpoint["model"].values():
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tensor).all())


class TestPPMFeatures(unittest.TestCase):
    def test_features_are_independent_of_current_and_future_bytes(self):
        prefix = bytes(range(23))
        first = prefix + b"AAAAAAAAAAAA"
        second = prefix + b"ZZZZZZZZZZZZ"
        first_features = generate_python(first)
        second_features = generate_python(second)
        divergence = len(prefix)
        np.testing.assert_array_equal(
            first_features[: divergence + 1], second_features[: divergence + 1]
        )
        self.assertTrue(
            np.any(first_features[divergence + 1] != second_features[divergence + 1])
        )

    def test_full_distribution_matches_scalar_ppm_all_symbols(self):
        ppm = PPMPredictor()
        ppm.tables[0][b""] = [7, Counter({65: 4, 66: 2, 67: 1})]
        ppm.tables[1][b"b"] = [4, Counter({65: 2, 99: 2})]
        ppm.tables[2][b"ab"] = [3, Counter({99: 2, 100: 1})]
        history = b"ab"
        actual = full_distribution(ppm, history)
        for symbol in range(256):
            probability = ppm.probability(history, symbol)
            expected = np.clip(np.rint(-8 * np.log2(probability)), 0, 255).astype(
                np.uint8
            )
            self.assertLessEqual(abs(int(actual[symbol]) - int(expected)), 1)

    def test_cpp_matches_python_random_and_repetitive(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = ensure_cpp_generator(Path(directory))
            self.assertEqual(validate_cpp_generator(binary), 0)

    def test_feature_provider_padding_is_uniform_and_aligned(self):
        data = bytes(range(10))
        features = np.arange(10 * 256, dtype=np.uint32).reshape(10, 256)
        features = (features % 256).astype(np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.u8"
            path.write_bytes(features.tobytes())
            provider = PPMFeatureProvider(path, len(data), 4, torch.device("cpu"))
            row = provider.rows([2])[0].numpy()
        np.testing.assert_array_equal(row[:2], features[8:10])
        self.assertTrue(np.all(row[2:] == 64))


class TestMaskedScoring(unittest.TestCase):
    def test_odd_length_mask_and_probability_length(self):
        batch_y = torch.tensor([[8, 9, -100, -100]])
        logits = torch.zeros(1, 4, 256)
        logits[0, 0, 8] = 4.0
        logits[0, 1, 9] = 3.0
        logits[0, 2, 1] = 100.0
        logits[0, 3, 2] = 100.0
        ce, correct, valid = byte_classification_sums(logits, batch_y)
        self.assertEqual(int(valid), 2)
        self.assertEqual(int(correct), 2)
        changed = logits.clone()
        changed[0, 2:] = torch.linspace(-1000, 1000, 256)
        changed_ce, changed_correct, changed_valid = byte_classification_sums(
            changed, batch_y
        )
        torch.testing.assert_close(changed_ce, ce)
        torch.testing.assert_close(changed_correct, correct)
        torch.testing.assert_close(changed_valid, valid)

        chosen = (
            torch.log_softmax(logits, dim=-1)
            .gather(-1, batch_y.clamp_min(0).unsqueeze(-1))
            .squeeze(-1)
        )
        probabilities = chosen[batch_y != -100].detach().cpu().double().exp().numpy()
        self.assertEqual(probabilities.shape, (2,))
        self.assertTrue(np.all((probabilities > 0) & (probabilities <= 1)))


if __name__ == "__main__":
    unittest.main()
