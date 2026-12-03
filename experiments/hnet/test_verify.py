import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from .model import HNet
from .verify import main


class TestVerify(unittest.TestCase):
    def make_run(self, root):
        run = Path(root) / "run"
        run.mkdir()
        config = {"context": 64, "width": 16, "heads": 2, "inner_layers": 1}
        torch.manual_seed(19)
        model = HNet(**config)
        torch.save({"config": config, "model": model.state_dict()}, run / "trained.pt")
        data = bytes((index * 29 + 3) % 256 for index in range(64))
        (run / "original.bin").write_bytes(data)
        return run, data

    def test_default_succeeds_without_step0_and_does_not_retrain(self):
        with tempfile.TemporaryDirectory() as directory:
            run, data = self.make_run(directory)
            checkpoint = run / "trained.pt"
            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            original_hash = hashlib.sha256(data).hexdigest()
            with mock.patch(
                "torch.optim.AdamW",
                side_effect=AssertionError("optimizer constructed during verification"),
            ):
                summary = main(["--run-dir", str(run)])
            output = run / "verification"
            self.assertTrue((output / "summary.json").is_file())
            self.assertFalse((run / "step0.pt").exists())
            self.assertFalse((output / "payload-step0.bin").exists())
            self.assertEqual(summary["workflow"], "verification")
            self.assertTrue(summary["byte_exact"])
            self.assertEqual(summary["original_sha256"], original_hash)
            self.assertEqual(summary["recovered_sha256"], original_hash)
            self.assertEqual(
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(), checkpoint_hash
            )
            self.assertEqual((run / "original.bin").read_bytes(), data)
            self.assertEqual(
                sorted(path.name for path in (output / "bundle").iterdir()),
                ["codec.py", "model.py", "payload.bin", "weights.pt"],
            )

    def test_failure_leaves_no_published_output(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.make_run(directory)
            output = run / "verification"
            with (
                mock.patch(
                    "experiments.hnet.verify.encode_candidate", return_value=b"bad"
                ),
                self.assertRaises(SystemExit),
            ):
                main(["--run-dir", str(run)])
            self.assertFalse(output.exists())
            self.assertEqual(
                [path.name for path in run.iterdir() if path.name.startswith("tmp")],
                [],
            )

    def test_refuses_to_overwrite_output(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.make_run(directory)
            output = run / "verification"
            output.mkdir()
            with self.assertRaises(SystemExit) as caught:
                main(["--run-dir", str(run)])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(list(output.iterdir()), [])

    def test_summary_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.make_run(directory)
            (run / "summary.json").write_text(
                json.dumps({"bytes": 1, "original_sha256": "bad"})
            )
            with self.assertRaises(SystemExit):
                main(["--run-dir", str(run)])
            self.assertFalse((run / "verification").exists())


if __name__ == "__main__":
    unittest.main()
