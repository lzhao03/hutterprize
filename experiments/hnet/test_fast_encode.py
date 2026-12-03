import unittest

import torch

from .codec import HEADER, MAGIC, decode, encode, rans_encode
from .fast_encode import encode_candidate
from .model import HNet


class TestFastEncode(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = HNet(context=64, width=16, heads=2, inner_layers=1).eval()
        self.data = bytes((index * 37 + 11) % 256 for index in range(100))

    def test_empty_payload(self):
        expected = HEADER.pack(MAGIC, 0) + rans_encode([])
        for mode in ("prefix", "onepass"):
            with self.subTest(mode=mode):
                self.assertEqual(encode_candidate(self.model, b"", mode, 2), expected)
                self.assertEqual(decode(self.model, expected), b"")

    def test_prefix_thread1_matches_reference(self):
        self.assertEqual(
            encode_candidate(self.model, self.data, "prefix", 1),
            encode(self.model, self.data),
        )

    def test_partial_multirow_roundtrip_both_modes(self):
        for mode in ("prefix", "onepass"):
            for threads in (1, 2):
                with self.subTest(mode=mode, threads=threads):
                    payload = encode_candidate(self.model, self.data, mode, threads)
                    self.assertEqual(decode(self.model, payload), self.data)

    def test_thread_count_restored(self):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(3)
            encode_candidate(self.model, self.data, "onepass", 2)
            self.assertEqual(torch.get_num_threads(), 3)
        finally:
            torch.set_num_threads(old)

    def test_invalid_mode_and_threads_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown encode mode"):
            encode_candidate(self.model, self.data, "bad", 1)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            encode_candidate(self.model, self.data, "prefix", 0)


if __name__ == "__main__":
    unittest.main()
