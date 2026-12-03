import unittest

import numpy as np
import torch

from experiments.hnet.model import HNet

from .compare import COPY_BYTES, CopyTable, PPMPredictor, hnet_probabilities, score


def update_sequence(ppm, data):
    history = b""
    for symbol in data:
        ppm.update(history, symbol)
        history += bytes((symbol,))
    return history


class TestPPM(unittest.TestCase):
    def test_cold_start_and_first_count(self):
        ppm = PPMPredictor()
        symbol = ord("A")
        self.assertAlmostEqual(ppm.probability(b"", symbol), 1 / 256)
        ppm.update(b"", symbol)
        self.assertAlmostEqual(
            ppm.probability(b"", symbol), (1 + 1 / 256) / 2, places=15
        )
        self.assertAlmostEqual(ppm.probability(b"", ord("B")), (1 / 256) / 2, places=15)

    def test_probabilities_normalized_on_hand_populated_histories(self):
        ppm = PPMPredictor()
        history = update_sequence(ppm, b"abracadabra abracadabra")
        histories = [b"", b"a", b"abra", history, history[-8:]]
        for test_history in histories:
            with self.subTest(history=test_history):
                total = sum(
                    ppm.probability(test_history, symbol) for symbol in range(256)
                )
                self.assertAlmostEqual(total, 1.0, places=12)


class TestCopyTable(unittest.TestCase):
    def test_miss_before_seen_and_zero_value_candidate(self):
        table = CopyTable()
        key = b"12345678"
        self.assertIsNone(table.get(key))
        table.update(key, 0)
        self.assertIsNone(table.get(key[:-1]))
        self.assertEqual(table.get(key), 0)
        self.assertIsNotNone(table.get(key))

    def test_repeated_key_overwrites_without_refreshing_insertion_order(self):
        table = CopyTable(max_entries=2)
        first = b"12345678"
        second = b"abcdefgh"
        table.update(first, 0)
        table.update(second, 1)
        table.update(first, 2)
        table.update(b"ABCDEFGH", 3)
        self.assertIsNone(table.get(first))
        self.assertEqual(table.get(second), 1)


class TestScoring(unittest.TestCase):
    def test_bucket_counts_bits_and_savings_reconcile(self):
        data = b"abcdefghXabcdefghYabcdefghY"
        h = np.full(len(data), 1 / 256, dtype=np.float64)
        result = score(data, h)
        self.assertEqual(result["bytes"], len(data))
        self.assertEqual(
            sum(bucket["count"] for bucket in result["buckets"].values()), len(data)
        )
        for model in ("hnet", "ppm", "ppm_copy", "mix"):
            bucket_bits = sum(
                bucket["models"][model]["bits"] for bucket in result["buckets"].values()
            )
            self.assertAlmostEqual(
                bucket_bits, result["overall"]["models"][model]["bits"], places=9
            )
        for bucket in result["buckets"].values():
            self.assertAlmostEqual(
                bucket["copy_bits_saved_vs_ppm"],
                bucket["models"]["ppm"]["bits"] - bucket["models"]["ppm_copy"]["bits"],
                places=9,
            )
            self.assertAlmostEqual(
                bucket["mix_bits_saved_vs_hnet"],
                bucket["models"]["hnet"]["bits"] - bucket["models"]["mix"]["bits"],
                places=9,
            )
        self.assertAlmostEqual(
            result["overall"]["copy_bits_saved_vs_ppm"],
            sum(
                bucket["copy_bits_saved_vs_ppm"]
                for bucket in result["buckets"].values()
            ),
            places=9,
        )
        self.assertAlmostEqual(
            result["overall"]["mix_bits_saved_vs_hnet"],
            sum(
                bucket["mix_bits_saved_vs_hnet"]
                for bucket in result["buckets"].values()
            ),
            places=9,
        )

    def test_degenerate_no_attempts(self):
        data = b"abcdefgh"
        result = score(data, np.full(len(data), 1 / 256))
        copy_stats = result["copy"]
        self.assertEqual(copy_stats["attempts"], 0)
        self.assertEqual(copy_stats["coverage"], 0)
        self.assertEqual(copy_stats["unconditional_copy_hit_rate"], 0)
        self.assertIsNone(copy_stats["accuracy_on_attempts"])

    def test_degenerate_no_hits(self):
        data = b"abcdefghXabcdefghY"
        result = score(data, np.full(len(data), 1 / 256))
        copy_stats = result["copy"]
        self.assertGreater(copy_stats["attempts"], 0)
        self.assertEqual(copy_stats["correct"], 0)
        self.assertEqual(copy_stats["accuracy_on_attempts"], 0)


class TestHNetProbabilities(unittest.TestCase):
    def test_prefix_invariance_across_boundary_and_padded_partial_block(self):
        torch.manual_seed(23)
        model = HNet(context=64, width=16, heads=2, inner_layers=1).eval()
        prefix = bytes((index * 31 + 7) % 256 for index in range(70))
        first = prefix + bytes((index * 13 + 1) % 256 for index in range(30))
        second = prefix + bytes((index * 17 + 3) % 256 for index in range(30))
        device = torch.device("cpu")
        with torch.inference_mode():
            first_probs = hnet_probabilities(model, first, device, batch_rows=1)
            second_probs = hnet_probabilities(model, second, device, batch_rows=2)
        np.testing.assert_allclose(
            first_probs[:70], second_probs[:70], rtol=1e-6, atol=1e-8
        )
        self.assertEqual(first_probs[0], 1 / 256)
        self.assertTrue(np.all(np.isfinite(first_probs)))
        self.assertTrue(np.all(first_probs > 0))


if __name__ == "__main__":
    unittest.main()
