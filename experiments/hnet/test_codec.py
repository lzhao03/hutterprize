import struct
import unittest

import torch

from .codec import (
    HEADER,
    L,
    MAGIC,
    decode,
    encode,
    frequencies_from_logits,
    rans_decode,
    rans_encode,
)
from .model import HNet


class TestFrequencies(unittest.TestCase):
    def test_positive_finite_frequencies_sum(self):
        torch.manual_seed(7)
        logits = torch.randn(5, 256)
        freq, cdf = frequencies_from_logits(logits)
        self.assertTrue(bool(torch.isfinite(freq.double()).all()))
        self.assertTrue(bool((freq > 0).all()))
        self.assertEqual(freq.sum(dim=1).tolist(), [65536] * 5)
        self.assertEqual(cdf[:, 0].tolist(), [0] * 5)
        self.assertEqual(cdf[:, -1].tolist(), [65536] * 5)


class TestRans(unittest.TestCase):
    def test_extreme_sequence_renorm_roundtrip(self):
        intervals = []
        for index in range(100):
            intervals.extend([(0, 1), (0, 65281), (1, 1), (2, 32767)])
        body = rans_encode(intervals)
        self.assertGreater(len(body), 4)
        rans_decode(body, intervals)

    def test_truncation_rejected(self):
        intervals = [(0, 1), (0, 65281), (1, 1)] * 30
        body = rans_encode(intervals)
        with self.assertRaises(ValueError):
            rans_decode(body[:-1], intervals)


class TestEndToEnd(unittest.TestCase):
    def test_real_hnet_roundtrip_arbitrary_bytes(self):
        torch.manual_seed(7)
        model = HNet(context=64, width=16, heads=2, inner_layers=1).eval()
        data = bytes([0, 1, 2, 3, 255, 254, 128, 97, 0, 10] * 11 + [0, 255, 42])
        payload = encode(model, data)
        magic, nbytes = HEADER.unpack(payload[: HEADER.size])
        self.assertEqual(magic, MAGIC)
        self.assertEqual(nbytes, len(data))
        self.assertEqual(decode(model, payload), data)

    def test_bad_header_rejected(self):
        torch.manual_seed(7)
        model = HNet(context=64, width=16, heads=2, inner_layers=1).eval()
        payload = HEADER.pack(b"BAD!", 1) + struct.pack("<I", L)
        with self.assertRaises(ValueError):
            decode(model, payload)


if __name__ == "__main__":
    unittest.main()
