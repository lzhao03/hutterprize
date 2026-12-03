import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from experiments.byte_transformer.arithmetic_codec import load_rope_checkpoint
from experiments.byte_transformer.int4 import FORMAT, save_packed, unpack_state
from experiments.byte_transformer.model import ByteTransformer


def save_and_load(path, config, model, scales):
    save_packed(path, config, model, scales)
    with path.open("rb") as packed_file:
        return torch.load(packed_file, map_location="cpu", weights_only=True)


class Int4PackingTest(unittest.TestCase):
    def test_scale_round_clamp_nibbles_odd_and_strict_state(self):
        model = nn.Linear(3, 3, bias=True)
        weight = torch.tensor(
            [
                [0.0, 0.5, 0.76],
                [-1.0, 10.0, 0.74],
                [-20.0, 0.0, 1.1],
            ],
            dtype=torch.float32,
        )
        bias = torch.tensor([0.25, -0.5, 1.25], dtype=torch.float32)
        with torch.no_grad():
            model.weight.copy_(weight)
            model.bias.copy_(bias)
        scales = {
            "weight": torch.tensor([[0.5], [1.0], [2.0]], dtype=torch.float32)
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.pt"
            checkpoint = save_and_load(path, {"fixture": True}, model, scales)

        self.assertEqual(checkpoint["format"], FORMAT)
        entry = checkpoint["matrices"]["weight"]
        self.assertEqual(entry["shape"], [3, 3])
        self.assertEqual(entry["scale"].dtype, torch.float32)
        self.assertEqual(tuple(entry["scale"].shape), (3, 1))
        self.assertEqual(
            entry["packed"].tolist(),
            [0x87, 0x69, 0x8E, 0x70, 0x08],
        )
        self.assertNotIn("model", checkpoint)

        state = unpack_state(checkpoint)
        expected_q = torch.tensor(
            [
                [0.0, 1.0, 2.0],
                [-1.0, 7.0, 1.0],
                [-7.0, 0.0, 1.0],
            ]
        )
        expected_weight = expected_q * scales["weight"]
        torch.testing.assert_close(state["weight"], expected_weight)
        torch.testing.assert_close(state["bias"], bias)
        strict_model = nn.Linear(3, 3, bias=True)
        strict_model.load_state_dict(state, strict=True)
        torch.testing.assert_close(strict_model.weight, expected_weight)
        torch.testing.assert_close(strict_model.bias, bias)

    def test_rope_checkpoint_strict_loads_and_codec_accepts_packed_file(self):
        torch.manual_seed(23)
        config = {
            "width": 16,
            "heads": 2,
            "layers": 1,
            "context": 8,
            "position_encoding": "rope",
        }
        model = ByteTransformer(**config).eval()
        state = model.state_dict()
        scales = {}
        for name, tensor in state.items():
            if tensor.ndim == 2:
                scale = tensor.detach().abs().amax(dim=1, keepdim=True) / 7.0
                scales[name] = torch.where(scale == 0, torch.ones_like(scale), scale)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.pt"
            checkpoint = save_and_load(path, config, model, scales)
            unpacked = unpack_state(checkpoint)
            strict_model = ByteTransformer(**config)
            strict_model.load_state_dict(unpacked, strict=True)

            for name, tensor in state.items():
                if tensor.ndim == 2:
                    q = (tensor.detach() / scales[name]).round().clamp(-7, 7)
                    expected = q * scales[name]
                    torch.testing.assert_close(unpacked[name], expected)
                else:
                    torch.testing.assert_close(unpacked[name], tensor.detach())

            loaded, digest = load_rope_checkpoint(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).digest())
            for name, tensor in unpacked.items():
                torch.testing.assert_close(loaded.state_dict()[name], tensor)

    def test_rejects_corrupted_packed_data(self):
        model = nn.Linear(2, 2, bias=True)
        scales = {"weight": torch.ones(2, 1)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.pt"
            checkpoint = save_and_load(path, {}, model, scales)

        cases = []

        unsupported = copy.deepcopy(checkpoint)
        unsupported["matrices"]["weight"]["packed"][0] = (
            unsupported["matrices"]["weight"]["packed"][0] & 0xF0
        ) | 0x0F
        cases.append(unsupported)

        bad_count = copy.deepcopy(checkpoint)
        bad_count["matrices"]["weight"]["packed"] = bad_count["matrices"]["weight"][
            "packed"
        ][:-1]
        cases.append(bad_count)

        bad_shape = copy.deepcopy(checkpoint)
        bad_shape["matrices"]["weight"]["shape"] = [2, 3]
        cases.append(bad_shape)

        negative_scale = copy.deepcopy(checkpoint)
        negative_scale["matrices"]["weight"]["scale"][0, 0] = -1.0
        cases.append(negative_scale)

        nonfinite_scale = copy.deepcopy(checkpoint)
        nonfinite_scale["matrices"]["weight"]["scale"][1, 0] = torch.inf
        cases.append(nonfinite_scale)

        bad_vector = copy.deepcopy(checkpoint)
        bad_vector["vectors"]["bias"] = bad_vector["vectors"]["bias"].double()
        cases.append(bad_vector)

        overlapping_names = copy.deepcopy(checkpoint)
        overlapping_names["vectors"]["weight"] = torch.ones(3)
        cases.append(overlapping_names)

        bad_format = copy.deepcopy(checkpoint)
        bad_format["format"] = "other"
        cases.append(bad_format)

        for corrupted in cases:
            with self.subTest(case=corrupted.get("format")):
                with self.assertRaises(ValueError):
                    unpack_state(corrupted)

    def test_realistic_matrix_is_packed_and_smaller_than_fp32(self):
        torch.manual_seed(7)
        model = nn.Linear(1024, 1024, bias=False)
        weight = model.weight.detach()
        scale = weight.abs().amax(dim=1, keepdim=True) / 7.0
        scales = {"weight": torch.where(scale == 0, torch.ones_like(scale), scale)}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.pt"
            checkpoint = save_and_load(path, {}, model, scales)
            packed = checkpoint["matrices"]["weight"]["packed"]
            self.assertEqual(packed.numel(), weight.numel() // 2)
            fp32_bytes = weight.numel() * 4
            self.assertLess(path.stat().st_size, fp32_bytes)

    def test_save_refuses_existing_file(self):
        model = nn.Linear(2, 2, bias=False)
        scales = {"weight": torch.ones(2, 1)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.pt"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                save_packed(path, {}, model, scales)
            self.assertEqual(path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
