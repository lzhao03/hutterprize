import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.predictors.compare import score

from .finalize_mixer import finalize


class TestDeferredMixer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.raw = b"12345678a12345678a12345678b"
        self.probs = np.linspace(.03, .9, len(self.raw))
        self.manifest = dict(bytes=len(self.raw), slice=[41, 41+len(self.raw)],
                             original_sha256=hashlib.sha256(self.raw).hexdigest(),
                             probability_values_sha256=hashlib.sha256(self.probs).hexdigest(),
                             config={"kv_taps": 0}, variant="rope", training_stage_elapsed_s=5.,
                             estimated_bits_per_byte=float(-np.log2(self.probs).mean()))
        (self.run_dir/"training.json").write_text(json.dumps(self.manifest))
        (self.run_dir/"original.bin").write_bytes(self.raw)
        np.save(self.run_dir/"probs.npy", self.probs)

    def test_cpu_finalization_matches_direct_score_and_retries(self):
        expected = score(self.raw, self.probs)
        final = finalize(self.run_dir)
        self.assertEqual(final["mixer_execution"], "separate_cpu")
        self.assertAlmostEqual(final["overall_elapsed_s"], 5. + final["mixer_stage_elapsed_s"])
        mixer = json.loads((self.run_dir/"mixer.json").read_text())
        self.assertEqual(mixer["results"], expected)
        with patch("experiments.byte_transformer.finalize_mixer.score", side_effect=AssertionError):
            self.assertEqual(finalize(self.run_dir), final)
            (self.run_dir/"summary.json").unlink()
            self.assertEqual(finalize(self.run_dir)["mixture_elapsed_s"], final["mixture_elapsed_s"])

    def test_misordered_probabilities_fail_before_publishing(self):
        np.save(self.run_dir/"probs.npy", self.probs[::-1])
        with self.assertRaisesRegex(ValueError, "probability export"):
            finalize(self.run_dir)
        self.assertFalse((self.run_dir/"summary.json").exists())
        self.assertFalse((self.run_dir/"mixer.json").exists())
