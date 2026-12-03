import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .arithmetic_codec import (
    HEADER,
    MAGIC,
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    BitWriter,
    allocate_caches,
    fixed_cdf,
    incremental_logits,
    load_rope_checkpoint,
)
from .model import ByteTransformer

ROOT = Path(__file__).resolve().parents[2]


def tiny_model(seed=7):
    torch.manual_seed(seed)
    config = {
        "context": 8,
        "width": 16,
        "heads": 4,
        "layers": 2,
        "ppm_input": False,
        "kv_taps": 0,
        "position_encoding": "rope",
        "mixer": "attention",
    }
    return config, ByteTransformer(**config).eval()


def write_checkpoint(path, seed=7):
    config, model = tiny_model(seed)
    torch.save({"config": config, "model": model.state_dict()}, path)


def run_cli(*args, expect=0):
    result = subprocess.run(
        [sys.executable, "-m", "experiments.byte_transformer.arithmetic_codec", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != expect:
        raise AssertionError(
            f"expected exit {expect}, got {result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
        )
    return result


class TestArithmeticCoder(unittest.TestCase):
    def test_fixed_cdf_rare_symbols_and_roundtrip(self):
        torch.manual_seed(19)
        logits = torch.randn(5, 256, dtype=torch.float64) * 8
        peaked = torch.zeros(1, 256, dtype=torch.float64)
        peaked[0, 0] = 30.0
        logits = torch.cat((logits, peaked), dim=0)
        cdfs = fixed_cdf(logits)
        self.assertTrue(np.all(cdfs[:, 0] == 0))
        self.assertTrue(np.all(cdfs[:, 256] == 65536))
        widths = np.diff(cdfs, axis=1)
        self.assertTrue(np.all(widths > 0))
        self.assertEqual(widths.min(), 1)

        sequence = []
        rows = []
        for index in range(400):
            rows.append(index % 6)
            if index % 17 == 0:
                symbol = 0
            elif index % 31 == 0:
                symbol = 255
            else:
                symbol = (index * 37) % 256
            sequence.append(symbol)
        self.assertEqual(int(cdfs[5, 255] - cdfs[5, 254]), 1)
        rows.extend((5, 5))
        sequence.extend((254, 1))
        writer = BitWriter()
        encoder = ArithmeticEncoder(writer)
        for row, symbol in zip(rows, sequence):
            encoder.encode(cdfs[row], symbol)
            self.assertLessEqual(encoder.low, encoder.high)
        encoder.finish()
        payload = bytes(writer.data)

        decoder = ArithmeticDecoder(BitReader(payload))
        decoded = [decoder.decode(cdfs[row]) for row in rows]
        self.assertEqual(decoded, sequence)

        uniform = fixed_cdf(torch.zeros(1, 256))[0]
        for symbol in (0, 1, 128, 255):
            short_writer = BitWriter()
            short_encoder = ArithmeticEncoder(short_writer)
            short_encoder.encode(uniform, symbol)
            short_encoder.finish()
            short_payload = bytes(short_writer.data)
            self.assertLess(len(short_payload), 4)
            short_decoder = ArithmeticDecoder(BitReader(short_payload))
            self.assertEqual(short_decoder.decode(uniform), symbol)

    def test_incremental_kv_logits_match_full_causal_logits(self):
        _, model = tiny_model()
        targets = torch.randint(0, 256, (3, 8), generator=torch.Generator().manual_seed(3))
        inputs = torch.zeros_like(targets)
        inputs[:, 1:] = targets[:, :-1]
        with torch.inference_mode():
            full = model(inputs)
            caches = allocate_caches(model, 3)
            for t in range(8):
                incremental = incremental_logits(model, caches, inputs[:, t], t)
                torch.testing.assert_close(
                    incremental,
                    full[:, t],
                    rtol=1e-4,
                    atol=2e-5,
                )

    def test_checkpoint_scope_validation_and_missing_mixer_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config, model = tiny_model()
            state = model.state_dict()

            legacy = dict(config)
            legacy.pop("mixer")
            legacy_path = directory / "legacy.pt"
            torch.save({"config": legacy, "model": state}, legacy_path)
            loaded, _ = load_rope_checkpoint(legacy_path)
            self.assertEqual(loaded.mixer, "attention")

            for index, (key, value) in enumerate(
                (
                    ("mixer", "gdn2"),
                    ("position_encoding", "learned"),
                    ("ppm_input", True),
                    ("kv_taps", 4),
                )
            ):
                invalid = dict(config)
                invalid[key] = value
                path = directory / f"invalid-{index}.pt"
                torch.save({"config": invalid, "model": state}, path)
                with self.assertRaises(ValueError):
                    load_rope_checkpoint(path)


class TestArithmeticCodecCLI(unittest.TestCase):
    def test_roundtrip_crossing_group_boundary_partial_row_and_errors(self):
        data = bytes(range(256)) + bytes((index * 37 + 11) % 256 for index in range(44))
        self.assertEqual(len(data), 300)
        self.assertEqual(set(data), set(range(256)))
        self.assertEqual((len(data) + 7) // 8, 38)
        self.assertEqual(len(data) % 8, 4)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "rope.pt"
            wrong_checkpoint = directory / "wrong.pt"
            source = directory / "source.bin"
            payload = directory / "payload.bin"
            decoded = directory / "decoded.bin"
            write_checkpoint(checkpoint, seed=7)
            write_checkpoint(wrong_checkpoint, seed=8)
            source.write_bytes(data)

            run_cli(
                "encode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(source),
                "--output",
                str(payload),
                "--offset",
                "0",
                "--length",
                str(len(data)),
            )
            blob = payload.read_bytes()
            magic, encoded_length, checkpoint_digest, body_digest = HEADER.unpack(
                blob[: HEADER.size]
            )
            self.assertEqual(magic, MAGIC)
            self.assertEqual(encoded_length, len(data))
            self.assertEqual(
                checkpoint_digest, hashlib.sha256(checkpoint.read_bytes()).digest()
            )
            self.assertEqual(body_digest, hashlib.sha256(blob[HEADER.size :]).digest())
            self.assertGreater(len(blob), HEADER.size)
            source.unlink()

            run_cli(
                "decode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(payload),
                "--output",
                str(decoded),
            )
            self.assertEqual(decoded.read_bytes(), data)

            existing = run_cli(
                "decode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(payload),
                "--output",
                str(decoded),
                expect=1,
            )
            self.assertIn("output already exists", existing.stderr)

            wrong_decoded = directory / "wrong-decoded.bin"
            wrong = run_cli(
                "decode",
                "--checkpoint",
                str(wrong_checkpoint),
                "--input",
                str(payload),
                "--output",
                str(wrong_decoded),
                expect=1,
            )
            self.assertIn("checkpoint does not match", wrong.stderr)
            self.assertFalse(wrong_decoded.exists())

            corrupted = directory / "corrupted.bin"
            corrupted_blob = bytearray(blob)
            corrupted_blob[-1] ^= 1
            corrupted.write_bytes(corrupted_blob)
            corrupt_decoded = directory / "corrupt-decoded.bin"
            corrupt = run_cli(
                "decode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(corrupted),
                "--output",
                str(corrupt_decoded),
                expect=1,
            )
            self.assertIn("SHA256 mismatch", corrupt.stderr)
            self.assertFalse(corrupt_decoded.exists())

            source.write_bytes(data)
            truncated_output = directory / "truncated.bin"
            truncated = run_cli(
                "encode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(source),
                "--output",
                str(truncated_output),
                "--offset",
                "0",
                "--length",
                str(len(data) + 1),
                expect=1,
            )
            self.assertIn("truncated input", truncated.stderr)
            self.assertFalse(truncated_output.exists())


if __name__ == "__main__":
    unittest.main()
