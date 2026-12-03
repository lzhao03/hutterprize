import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import (
    HEADER,
    ArithmeticEncoder,
    BitWriter,
)
from experiments.byte_transformer.conditional_codec import (
    STAT_KEYS,
    EventCoder,
    conditional_symbol,
    initial_stats,
)
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.rolling_codec import (
    MAGIC,
    WINDOW,
    decode_file,
    encode_file,
    endpoint_logits,
    rolling_inputs,
)


def peaked_distribution(guess, p):
    dist = np.full(256, (1.0 - p) / 255.0, dtype=np.float64)
    dist[guess] = p
    return dist


def tiny_model(context=WINDOW, seed=7, position_encoding="rope"):
    torch.manual_seed(seed)
    config = {
        "context": context,
        "width": 16,
        "heads": 4,
        "layers": 1,
        "ppm_input": False,
        "kv_taps": 0,
        "position_encoding": position_encoding,
        "mixer": "attention",
    }
    return config, ByteTransformer(**config).eval()


def write_checkpoint(path, context=WINDOW, seed=7, position_encoding="rope"):
    config, model = tiny_model(context, seed, position_encoding)
    torch.save({"config": config, "model": model.state_dict()}, path)


class TestRollingInputsAndEndpoints(unittest.TestCase):
    def test_rolling_inputs_boundary_lengths(self):
        self.assertEqual(rolling_inputs(bytearray()), b"\0")
        self.assertEqual(rolling_inputs(bytearray(b"a")), b"\0a")

        short = bytearray((index % 256 for index in range(1023)))
        short_window = rolling_inputs(short)
        self.assertEqual(len(short_window), WINDOW)
        self.assertEqual(short_window[0], 0)
        self.assertEqual(short_window[1:], bytes(short))

        full = bytearray((index % 256 for index in range(WINDOW)))
        full_window = rolling_inputs(full)
        self.assertEqual(len(full_window), WINDOW)
        self.assertEqual(full_window, bytes(full))
        self.assertEqual(full_window[0], 0)
        self.assertEqual(full_window[1], 1)

        extended = bytearray((index % 256 for index in range(WINDOW + 1)))
        extended_window = rolling_inputs(extended)
        self.assertEqual(len(extended_window), WINDOW)
        self.assertEqual(extended_window, bytes(extended[-WINDOW:]))
        self.assertEqual(extended_window[0], 1)
        self.assertNotEqual(extended_window[0], 0)
        self.assertNotEqual(extended_window, b"\0" + bytes(extended[-WINDOW + 1 :]))

    def test_endpoint_logits_match_full_selected_positions_and_gradients(self):
        _, model = tiny_model()
        generator = torch.Generator().manual_seed(11)
        x = torch.randint(0, 256, (2, WINDOW), generator=generator)
        x[0, 20:] = 0
        positions = torch.tensor([19, WINDOW - 1])
        with torch.inference_mode():
            full = model(x)
            endpoints = endpoint_logits(model, x, positions)
            torch.testing.assert_close(endpoints[0], full[0, 19], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                endpoints[1], full[1, WINDOW - 1], rtol=1e-5, atol=1e-6
            )
            defaults = endpoint_logits(model, x)
            torch.testing.assert_close(defaults, full[:, -1], rtol=1e-5, atol=1e-6)

        model.zero_grad(set_to_none=True)
        logits = endpoint_logits(model, x[:1, :8], torch.tensor([7]))
        logits.sum().backward()
        self.assertIsNotNone(model.emb.weight.grad)
        self.assertTrue(torch.isfinite(model.emb.weight.grad).all())
        self.assertTrue(torch.any(model.emb.weight.grad != 0))

    def test_lazy_logits_not_evaluated_for_high_hit(self):
        dist = peaked_distribution(100, 0.9)
        writer = BitWriter()
        encoder = ArithmeticEncoder(writer)
        stats = initial_stats()

        def forbidden_logits():
            raise AssertionError("high hit evaluated neural logits")

        symbol = conditional_symbol(
            EventCoder(stats, encoder=encoder), dist, forbidden_logits, 100
        )
        self.assertEqual(symbol, 100)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["miss_bits"], 0.0)
        self.assertEqual(stats["low_bits"], 0.0)


class TestRollingCodecFiles(unittest.TestCase):
    def test_cross_window_roundtrip_branches_digests_and_rejections(self):
        data = (b"abcd" * 200 + b"wxyz" + b"abcd" * 60)[:1025]
        self.assertEqual(len(data), WINDOW + 1)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "rope.pt"
            wrong_checkpoint = directory / "wrong.pt"
            short_checkpoint = directory / "short-context.pt"
            learned_checkpoint = directory / "learned.pt"
            source = directory / "source.bin"
            payload = directory / "payload.brg"
            decoded = directory / "decoded.bin"
            write_checkpoint(checkpoint, seed=7)
            write_checkpoint(wrong_checkpoint, seed=8)
            write_checkpoint(short_checkpoint, context=512)
            write_checkpoint(learned_checkpoint, position_encoding="learned")
            source.write_bytes(data)

            encode_stats = encode_file(checkpoint, source, payload)
            self.assertEqual(list(encode_stats), list(STAT_KEYS))
            self.assertEqual(encode_stats["symbols"], len(data))
            self.assertGreater(encode_stats["hits"], 0)
            self.assertGreater(encode_stats["misses"], 0)
            self.assertGreater(encode_stats["low"], 0)
            self.assertEqual(
                encode_stats["hits"] + encode_stats["misses"] + encode_stats["low"],
                len(data),
            )

            blob = payload.read_bytes()
            self.assertEqual(encode_stats["file_bytes"], len(blob))
            self.assertEqual(encode_stats["body_bytes"], len(blob) - HEADER.size)
            magic, encoded_length, checkpoint_digest, body_digest = HEADER.unpack(
                blob[: HEADER.size]
            )
            self.assertEqual(magic, MAGIC)
            self.assertEqual(encoded_length, len(data))
            self.assertEqual(
                checkpoint_digest, hashlib.sha256(checkpoint.read_bytes()).digest()
            )
            self.assertEqual(body_digest, hashlib.sha256(blob[HEADER.size:]).digest())

            source.unlink()
            decode_stats = decode_file(checkpoint, payload, decoded)
            self.assertEqual(decoded.read_bytes(), data)
            self.assertEqual(decode_stats, encode_stats)

            before = payload.read_bytes()
            with self.assertRaises(FileExistsError):
                encode_file(checkpoint, decoded, payload)
            self.assertEqual(payload.read_bytes(), before)

            wrong_output = directory / "wrong.bin"
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                decode_file(wrong_checkpoint, payload, wrong_output)
            self.assertFalse(wrong_output.exists())

            wrong_magic = directory / "wrong-magic.brg"
            wrong_magic.write_bytes(b"X" + blob[1:])
            wrong_magic_output = directory / "wrong-magic.bin"
            with self.assertRaisesRegex(ValueError, "magic/version"):
                decode_file(checkpoint, wrong_magic, wrong_magic_output)
            self.assertFalse(wrong_magic_output.exists())

            corrupted = directory / "corrupted.brg"
            corrupted_blob = bytearray(blob)
            corrupted_blob[-1] ^= 1
            corrupted.write_bytes(corrupted_blob)
            corrupt_output = directory / "corrupt.bin"
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                decode_file(checkpoint, corrupted, corrupt_output)
            self.assertFalse(corrupt_output.exists())

            with self.assertRaisesRegex(ValueError, "context 1024"):
                encode_file(short_checkpoint, decoded, directory / "short.brg")
            with self.assertRaisesRegex(ValueError, "only RoPE"):
                encode_file(learned_checkpoint, decoded, directory / "learned.brg")


if __name__ == "__main__":
    unittest.main()
