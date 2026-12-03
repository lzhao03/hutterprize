import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import experiments.byte_transformer.arithmetic_codec as base_codec
from experiments.byte_transformer.arithmetic_codec import HEADER, TOTAL, fixed_cdf
from experiments.byte_transformer.copy_codec import MAGIC, copy_mix_cdf
from experiments.byte_transformer.model import ByteTransformer

ROOT = Path(__file__).resolve().parents[2]


def tiny_copy_model(seed=7):
    torch.manual_seed(seed)
    config = {
        "context": 12,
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
    config, model = tiny_copy_model(seed)
    torch.save({"config": config, "model": model.state_dict()}, path)


def run_cli(*args, expect=0):
    result = subprocess.run(
        [sys.executable, "-m", "experiments.byte_transformer.copy_codec", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != expect:
        raise AssertionError(
            f"expected exit {expect}, got {result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
        )
    return result


class TestCopyMixture(unittest.TestCase):
    def test_exact_integer_mixture_boundaries_and_positive_widths(self):
        neural = (np.arange(257, dtype=np.int64) * 256).copy()
        mixed = copy_mix_cdf(neural, 128)
        self.assertEqual(mixed[0], 0)
        self.assertEqual(mixed[256], TOTAL)
        self.assertEqual(mixed[1], 128)
        self.assertEqual(mixed[128], 16448)
        self.assertEqual(mixed[129], 49216)
        self.assertEqual(mixed[255], 65407)
        self.assertEqual(mixed[129] - mixed[128], 32768)
        self.assertTrue(all(mixed[i] > mixed[i - 1] for i in range(1, 257)))

        copied = copy_mix_cdf(neural, 0)
        self.assertEqual(copied[1], 32768)
        terminal = copy_mix_cdf(neural, 255)
        self.assertEqual(terminal[255], 32767)
        self.assertEqual(terminal[256] - terminal[255], 32769)
        self.assertIs(copy_mix_cdf(neural, None), neural)

    def test_mixed_roundtrip_with_fixed_neural_cdf(self):
        neural = fixed_cdf(torch.zeros(1, 256))[0]
        from experiments.byte_transformer.arithmetic_codec import (
            ArithmeticDecoder,
            ArithmeticEncoder,
            BitReader,
            BitWriter,
        )

        for candidate in (0, 128, 255):
            cdf = copy_mix_cdf(neural, candidate)
            writer = BitWriter()
            encoder = ArithmeticEncoder(writer)
            symbols = [0, 1, candidate, 255, 17]
            for symbol in symbols:
                encoder.encode(cdf, symbol)
            encoder.finish()
            decoder = ArithmeticDecoder(BitReader(bytes(writer.data)))
            self.assertEqual([decoder.decode(cdf) for _ in symbols], symbols)


class TestCopyCodecCLI(unittest.TestCase):
    def test_repeated_rows_crossing_group_partial_tail_and_storage(self):
        data = (b"abcd" * 99)[:393]
        self.assertEqual(len(data), 393)
        self.assertEqual((len(data) + 11) // 12, 33)
        self.assertEqual(len(data) % 12, 9)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "rope.pt"
            wrong_checkpoint = directory / "wrong.pt"
            source = directory / "source.bin"
            payload = directory / "payload.bcp"
            decoded = directory / "decoded.bin"
            write_checkpoint(checkpoint, seed=7)
            write_checkpoint(wrong_checkpoint, seed=8)
            source.write_bytes(data)

            encoded = run_cli(
                "encode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(source),
                "--output",
                str(payload),
            )
            stats = json.loads(encoded.stdout)
            self.assertEqual(
                list(stats),
                [
                    "neural_body_bytes",
                    "mixed_body_bytes",
                    "candidates",
                    "copy_hits",
                    "symbols",
                    "file_bytes",
                ],
            )
            self.assertTrue(all(isinstance(value, int) for value in stats.values()))
            self.assertEqual(stats["symbols"], len(data))
            self.assertEqual(stats["candidates"], 125)
            self.assertEqual(stats["copy_hits"], 125)
            self.assertLess(stats["mixed_body_bytes"], stats["neural_body_bytes"])

            blob = payload.read_bytes()
            self.assertEqual(stats["file_bytes"], len(blob))
            self.assertEqual(stats["mixed_body_bytes"], len(blob) - HEADER.size)
            magic, encoded_length, checkpoint_digest, body_digest = HEADER.unpack(
                blob[: HEADER.size]
            )
            self.assertEqual(magic, MAGIC)
            self.assertEqual(base_codec.MAGIC, b"BRA1")
            self.assertNotEqual(MAGIC, base_codec.MAGIC)
            self.assertEqual(encoded_length, len(data))
            self.assertEqual(
                checkpoint_digest, hashlib.sha256(checkpoint.read_bytes()).digest()
            )
            self.assertEqual(body_digest, hashlib.sha256(blob[HEADER.size :]).digest())

            source.unlink()
            decoded_result = run_cli(
                "decode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(payload),
                "--output",
                str(decoded),
            )
            self.assertEqual(json.loads(decoded_result.stdout)["decoded_bytes"], len(data))
            self.assertEqual(decoded.read_bytes(), data)

            existing = directory / "existing.bcp"
            existing.write_bytes(b"keep")
            refused = run_cli(
                "encode",
                "--checkpoint",
                str(checkpoint),
                "--input",
                str(decoded),
                "--output",
                str(existing),
                expect=1,
            )
            self.assertIn("output already exists", refused.stderr)
            self.assertEqual(existing.read_bytes(), b"keep")

            wrong_output = directory / "wrong.bin"
            wrong = run_cli(
                "decode",
                "--checkpoint",
                str(wrong_checkpoint),
                "--input",
                str(payload),
                "--output",
                str(wrong_output),
                expect=1,
            )
            self.assertIn("checkpoint does not match", wrong.stderr)
            self.assertFalse(wrong_output.exists())


if __name__ == "__main__":
    unittest.main()
