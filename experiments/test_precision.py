import unittest
from unittest.mock import patch

import torch

from experiments.byte_transformer.model import ByteTransformer
import experiments.byte_transformer.model as byte_model
from experiments.hnet.model import HNet
from experiments.hnet.tracking import tracking_config_from_summary
from experiments.precision import train_autocast


class TestTrainAutocast(unittest.TestCase):
    def test_fp32_cpu_is_inert_and_does_not_probe_cuda(self):
        with patch.object(
            torch.cuda,
            "is_bf16_supported",
            side_effect=AssertionError("fp32 must not probe CUDA"),
        ):
            context = train_autocast(torch.device("cpu"), "fp32")
            with context:
                self.assertFalse(torch.is_autocast_enabled("cpu"))

    def test_invalid_precision_and_noncuda_mixed_precision_are_rejected(self):
        with self.assertRaises(ValueError):
            train_autocast(torch.device("cpu"), "fp8")
        with self.assertRaisesRegex(RuntimeError, "fp16 training requires a CUDA GPU"):
            train_autocast(torch.device("cpu"), "fp16")
        with self.assertRaisesRegex(RuntimeError, "native BF16"):
            train_autocast(torch.device("cpu"), "bf16")

    def test_cuda_fp16_autocast_does_not_require_bf16(self):
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False) as supported:
            with patch.object(torch, "autocast") as autocast:
                context = train_autocast(torch.device("cuda"), "fp16")
        supported.assert_not_called()
        autocast.assert_called_once_with(device_type="cuda", dtype=torch.float16)
        self.assertIs(context, autocast.return_value)

    def test_cuda_bf16_requires_native_support(self):
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False) as supported:
            with self.assertRaisesRegex(RuntimeError, "native BF16"):
                train_autocast(torch.device("cuda"), "bf16")
        supported.assert_called_once_with(including_emulation=False)

    def test_hnet_replay_defaults_historical_runs_to_fp32(self):
        config = tracking_config_from_summary({"slice": [0, 1], "bytes": 1})
        self.assertEqual(config["train_precision"], "fp32")
        self.assertEqual(config["eval_precision"], "fp32")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_native_cuda_bf16_linear_step_keeps_fp32_parameters_and_gradients(self):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA device lacks native BF16 support")
        torch.manual_seed(3)
        model = torch.nn.Linear(4, 4).cuda()
        x = torch.randn(2, 4, device="cuda")
        context = train_autocast(torch.device("cuda"), "bf16")
        with context:
            output = model(x)
            loss = output.float().square().mean()
        self.assertEqual(output.dtype, torch.bfloat16)
        loss.backward()
        self.assertEqual(model.weight.dtype, torch.float32)
        self.assertEqual(model.weight.grad.dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_hnet_boundary_probability_remains_fp32_under_cuda_autocast(self):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            self.skipTest("CUDA device lacks native BF16 support")
        model = HNet(context=8, width=16, heads=4, inner_layers=1).cuda()
        x = torch.randint(0, 256, (2, 8), device="cuda")
        context = train_autocast(torch.device("cuda"), "bf16")
        with context:
            _, probability, _ = model(x)
        self.assertEqual(probability.dtype, torch.float32)

    def test_cpu_autocast_gdn2_recurrence_is_nested_fp32(self):
        original = byte_model.gdn2_chunkwise
        observations = []

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            observations.append(
                (
                    torch.is_autocast_enabled("cpu"),
                    [tensor.dtype for tensor in args[:6]],
                    result.dtype,
                )
            )
            return result

        torch.manual_seed(5)
        model = ByteTransformer(
            context=8,
            width=16,
            heads=4,
            layers=1,
            position_encoding="rope",
            mixer="gdn2",
        )
        x = torch.randint(0, 256, (1, 8))
        with patch.object(byte_model, "gdn2_chunkwise", wrapped):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                model(x)
        self.assertTrue(observations)
        for enabled, input_dtypes, output_dtype in observations:
            self.assertFalse(enabled)
            self.assertEqual(input_dtypes, [torch.float32] * 6)
            self.assertEqual(output_dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
