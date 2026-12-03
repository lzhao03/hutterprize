import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from .model import HNet
from .step0_cache import get_step0


class TestStep0Cache(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = {"context": 64, "width": 16, "heads": 2, "inner_layers": 1}
        model = HNet(**self.config)
        self.state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        self.data = bytes(range(64))

    def test_miss_then_hit_skips_encode_and_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = b"cached payload"
            with mock.patch(
                "experiments.hnet.step0_cache.encode", return_value=payload
            ) as encode_mock:
                got, status, key = get_step0(
                    self.data, self.config, self.state, directory
                )
            self.assertEqual((got, status), (payload, "encoded"))
            self.assertEqual(encode_mock.call_count, 1)

            with (
                mock.patch(
                    "experiments.hnet.step0_cache.encode",
                    side_effect=AssertionError("encode called on hit"),
                ),
                mock.patch(
                    "experiments.hnet.step0_cache.decode",
                    side_effect=AssertionError("decode called on hit"),
                ),
            ):
                got, status, hit_key = get_step0(
                    self.data, self.config, self.state, directory
                )
            self.assertEqual((got, status, hit_key), (payload, "hit", key))

    def test_changed_data_or_weights_produce_distinct_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("experiments.hnet.step0_cache.encode", return_value=b"x"):
                _, _, data_key = get_step0(
                    self.data, self.config, self.state, directory
                )
                changed_data = bytes([1]) + self.data[1:]
                _, _, changed_data_key = get_step0(
                    changed_data, self.config, self.state, directory
                )
                changed_state = {k: v.clone() for k, v in self.state.items()}
                first = sorted(changed_state)[0]
                changed_state[first] = changed_state[first] + 1
                _, _, changed_state_key = get_step0(
                    self.data, self.config, changed_state, directory
                )
            self.assertNotEqual(data_key, changed_data_key)
            self.assertNotEqual(data_key, changed_state_key)
            self.assertNotEqual(changed_data_key, changed_state_key)

    def test_corrupt_cache_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("experiments.hnet.step0_cache.encode", return_value=b"x"):
                _, _, key = get_step0(self.data, self.config, self.state, directory)
            path = Path(directory) / f"{key}.bin"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt step0 cache"):
                get_step0(self.data, self.config, self.state, directory)


if __name__ == "__main__":
    unittest.main()
