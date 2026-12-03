import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import (
    HEADER,
    TOTAL,
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    BitWriter,
)
from experiments.byte_transformer.conditional_codec import (
    MAGIC,
    STAT_KEYS,
    THRESHOLD,
    EventCoder,
    binary_gate_cdf,
    classical_gate,
    compact_miss_cdf,
    conditional_symbol,
    decode_file,
    encode_file,
    initial_stats,
)
from experiments.byte_transformer.model import ByteTransformer


def peaked_distribution(guess, p):
    dist = np.full(256, (1.0 - p) / 255.0, dtype=np.float64)
    dist[guess] = p
    return dist


def encode_symbols(events):
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)
    stats = initial_stats()
    for dist, logits, symbol in events:
        coded = conditional_symbol(
            EventCoder(stats, encoder=encoder), dist, logits, symbol
        )
        assert coded == symbol
    encoder.finish()
    return bytes(writer.data), stats


def decode_symbols(payload, events):
    decoder = ArithmeticDecoder(BitReader(payload))
    stats = initial_stats()
    output = []
    for dist, logits, _ in events:
        output.append(
            conditional_symbol(
                EventCoder(stats, decoder=decoder), dist, logits, None
            )
        )
    return output, stats


def tiny_model(seed=7):
    torch.manual_seed(seed)
    config = {
        "context": 256,
        "width": 16,
        "heads": 4,
        "layers": 1,
        "ppm_input": False,
        "kv_taps": 0,
        "position_encoding": "rope",
        "mixer": "attention",
    }
    return config, ByteTransformer(**config).eval()


def write_checkpoint(path, seed=7):
    config, model = tiny_model(seed)
    torch.save({"config": config, "model": model.state_dict()}, path)


class TestConditionalGate(unittest.TestCase):
    def test_threshold_boundary_below_and_argmax_tie(self):
        exact = np.zeros(256, dtype=np.float64)
        exact[5] = THRESHOLD
        exact[9] = 1.0 - THRESHOLD
        self.assertEqual(classical_gate(exact), (5, THRESHOLD, True))

        below = np.zeros(256, dtype=np.float64)
        below[5] = 0.75
        below[9] = 0.25
        self.assertEqual(classical_gate(below), (5, 0.75, False))

        tied = np.zeros(256, dtype=np.float64)
        tied[7] = 0.5
        tied[2] = 0.5
        self.assertEqual(classical_gate(tied), (2, 0.5, False))

    def test_binary_gate_exact_boundary_and_bits(self):
        cdf = binary_gate_cdf(THRESHOLD)
        self.assertEqual(cdf, [0, 52429, TOTAL])
        writer = BitWriter()
        encoder = ArithmeticEncoder(writer)
        stats = initial_stats()
        EventCoder(stats, encoder=encoder).event(cdf, 0, "gate")
        self.assertAlmostEqual(
            stats["gate_bits"], math.log2(TOTAL / 52429), places=12
        )

        miss_stats = initial_stats()
        EventCoder(miss_stats, encoder=ArithmeticEncoder(BitWriter())).event(
            cdf, 1, "gate"
        )
        self.assertAlmostEqual(
            miss_stats["gate_bits"],
            math.log2(TOTAL / (TOTAL - 52429)),
            places=12,
        )

    def test_compact_miss_excludes_boundary_guesses_and_huge_logits(self):
        logits = np.zeros(256, dtype=np.float64)
        logits[0] = 1e300
        logits[1] = 20.0
        cdf_zero = compact_miss_cdf(logits, 0)
        self.assertEqual(cdf_zero.shape, (256,))
        self.assertTrue(np.all(cdf_zero[1:] > cdf_zero[:-1]))
        self.assertGreater(cdf_zero[1] - cdf_zero[0], cdf_zero[2] - cdf_zero[1])

        logits255 = np.linspace(-3.0, 3.0, 256, dtype=np.float64)
        logits255[255] = 1e300
        cdf_255 = compact_miss_cdf(logits255, 255)
        self.assertTrue(np.all(np.isfinite(cdf_255)))
        self.assertTrue(np.all(cdf_255[1:] > cdf_255[:-1]))

    def test_all_branch_roundtrip_and_rank_inverse(self):
        base = np.linspace(-2.0, 2.0, 256, dtype=np.float64)
        hit_logits_encode = base.copy()
        hit_logits_encode[7] = 1e250
        hit_logits_decode = base.copy()
        hit_logits_decode[200] = 1e250
        events = [
            (peaked_distribution(100, 0.9), hit_logits_encode, 100),
            (peaked_distribution(0, 0.9), base.copy(), 1),
            (peaked_distribution(255, 0.9), base.copy(), 254),
            (peaked_distribution(128, 0.9), base.copy(), 129),
            (peaked_distribution(50, 0.75), base.copy(), 200),
        ]
        payload, encode_stats = encode_symbols(events)

        decode_events = list(events)
        decode_events[0] = (events[0][0], hit_logits_decode, events[0][2])
        decoded, decode_stats = decode_symbols(payload, decode_events)
        self.assertEqual(decoded, [100, 1, 254, 129, 200])
        self.assertEqual(encode_stats["hits"], 1)
        self.assertEqual(encode_stats["misses"], 3)
        self.assertEqual(encode_stats["low"], 1)
        self.assertEqual(encode_stats["symbols"], 5)
        for key in ("gate_bits", "miss_bits", "low_bits"):
            self.assertGreater(encode_stats[key], 0.0)
            self.assertEqual(encode_stats[key], decode_stats[key])
        for key in ("hits", "misses", "low", "symbols"):
            self.assertEqual(encode_stats[key], decode_stats[key])


class TestConditionalCodecFiles(unittest.TestCase):
    def test_tiny_model_roundtrip_branches_tail_stats_and_header_safety(self):
        data = b"abcd" * 60 + b"wxyz" + b"abcd" * 10
        self.assertEqual(len(data), 284)
        self.assertEqual(len(data) % 256, 28)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "rope.pt"
            wrong_checkpoint = directory / "wrong.pt"
            source = directory / "source.bin"
            payload = directory / "payload.bcg"
            decoded = directory / "decoded.bin"
            write_checkpoint(checkpoint, seed=7)
            write_checkpoint(wrong_checkpoint, seed=8)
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

            wrong_output = directory / "wrong.bin"
            with self.assertRaisesRegex(ValueError, "checkpoint does not match"):
                decode_file(wrong_checkpoint, payload, wrong_output)
            self.assertFalse(wrong_output.exists())

            corrupted = directory / "corrupted.bcg"
            corrupted_blob = bytearray(blob)
            corrupted_blob[-1] ^= 1
            corrupted.write_bytes(corrupted_blob)
            corrupt_output = directory / "corrupt.bin"
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                decode_file(checkpoint, corrupted, corrupt_output)
            self.assertFalse(corrupt_output.exists())

            before = payload.read_bytes()
            with self.assertRaises(FileExistsError):
                encode_file(checkpoint, decoded, payload)
            self.assertEqual(payload.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
