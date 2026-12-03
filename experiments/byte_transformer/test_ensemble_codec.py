import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import HEADER, TOTAL
from experiments.byte_transformer.ensemble_codec import (
    CLASSIC_MAGIC,
    MIXED_MAGIC,
    ZERO_CHECKPOINT_DIGEST,
    encode_file,
    main,
    probability_cdf,
)
from experiments.byte_transformer.model import ByteTransformer

ROOT = Path(__file__).resolve().parents[2]


def tiny_model(context=256, seed=7):
    torch.manual_seed(seed)
    config = {
        "context": context,
        "width": 16,
        "heads": 4,
        "layers": 1,
        "ppm_input": False,
        "kv_taps": 0,
        "position_encoding": "rope",
        "mixer": "attention",
    }
    return config, ByteTransformer(**config).eval()


def write_checkpoint(path, context=256, seed=7):
    config, model = tiny_model(context=context, seed=seed)
    torch.save({"config": config, "model": model.state_dict()}, path)


def run_main(*args):
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        main([str(argument) for argument in args])
    return json.loads(stdout.getvalue())


class TestEnsembleCodec(unittest.TestCase):
    def test_probability_cdf_and_validation(self):
        uniform = np.full(256, 1 / 256, dtype=np.float64)
        cdf = probability_cdf(uniform)
        self.assertEqual(cdf.dtype, np.int64)
        self.assertEqual(cdf[0], 0)
        self.assertEqual(cdf[1], 256)
        self.assertEqual(cdf[256], TOTAL)
        self.assertTrue(np.all(cdf[1:] > cdf[:-1]))
        for bad in (
            np.full(256, np.nan, dtype=np.float64),
            np.full(256, 1 / 128, dtype=np.float64),
            np.full(255, 1 / 255, dtype=np.float64),
        ):
            with self.assertRaises(ValueError):
                probability_cdf(bad)

    def test_classical_file_roundtrip_header_and_json(self):
        data = (b"abcd" * 75)[:300]
        self.assertEqual(len(data), 300)
        self.assertEqual(len(data) % 256, 44)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.bin"
            payload = directory / "payload.bec"
            decoded = directory / "decoded.bin"
            source.write_bytes(data)

            stats = run_main(
                "encode", "--input", source, "--output", payload
            )
            blob = payload.read_bytes()
            self.assertEqual(stats["symbols"], len(data))
            self.assertEqual(stats["body_bytes"], len(blob) - HEADER.size)
            self.assertEqual(stats["file_bytes"], len(blob))
            magic, encoded_length, checkpoint_digest, body_digest = HEADER.unpack(
                blob[: HEADER.size]
            )
            self.assertEqual(magic, CLASSIC_MAGIC)
            self.assertEqual(encoded_length, len(data))
            self.assertEqual(checkpoint_digest, ZERO_CHECKPOINT_DIGEST)
            self.assertEqual(body_digest, hashlib.sha256(blob[HEADER.size:]).digest())

            source.unlink()
            result = run_main(
                "decode", "--input", payload, "--output", decoded
            )
            self.assertEqual(result["decoded_bytes"], len(data))
            self.assertEqual(decoded.read_bytes(), data)

    def test_mixed_file_roundtrip_context_rejection_header_and_json(self):
        data = (b"01234567" * 38)[:300]
        self.assertEqual(len(data), 300)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "rope.pt"
            wrong_context_checkpoint = directory / "wrong-context.pt"
            source = directory / "source.bin"
            payload = directory / "payload.bem"
            decoded = directory / "decoded.bin"
            write_checkpoint(checkpoint, context=256)
            write_checkpoint(wrong_context_checkpoint, context=512)
            source.write_bytes(data)

            stats = run_main(
                "encode",
                "--checkpoint",
                checkpoint,
                "--input",
                source,
                "--output",
                payload,
            )
            blob = payload.read_bytes()
            self.assertEqual(stats["symbols"], len(data))
            self.assertEqual(stats["body_bytes"], len(blob) - HEADER.size)
            self.assertEqual(stats["file_bytes"], len(blob))
            magic, encoded_length, checkpoint_digest, body_digest = HEADER.unpack(
                blob[: HEADER.size]
            )
            self.assertEqual(magic, MIXED_MAGIC)
            self.assertEqual(encoded_length, len(data))
            self.assertEqual(
                checkpoint_digest, hashlib.sha256(checkpoint.read_bytes()).digest()
            )
            self.assertNotEqual(checkpoint_digest, ZERO_CHECKPOINT_DIGEST)
            self.assertEqual(body_digest, hashlib.sha256(blob[HEADER.size:]).digest())

            source.unlink()
            result = run_main(
                "decode",
                "--checkpoint",
                checkpoint,
                "--input",
                payload,
                "--output",
                decoded,
            )
            self.assertEqual(result["decoded_bytes"], len(data))
            self.assertEqual(decoded.read_bytes(), data)

            rejected_output = directory / "rejected.bem"
            with self.assertRaisesRegex(ValueError, "context 256"):
                encode_file(
                    wrong_context_checkpoint,
                    decoded,
                    rejected_output,
                )
            self.assertFalse(rejected_output.exists())


if __name__ == "__main__":
    unittest.main()
