import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .loop_classical_features import LoopClassicalFeatures
from .model import ByteTransformer
from .optimizers import make_optimizer


class TestLoopClassicalFeatures(unittest.TestCase):
    def test_target_alignment_alphabet_mapping_and_tail(self) -> None:
        alphabet = list(range(255, 47, -1))
        tokens = np.array([0, 1, 4, 3, 2, 9, 12], dtype=np.uint8)
        raw = bytes(alphabet[i] for i in tokens)
        prior = np.zeros((len(raw), 208), dtype="<f2")
        prior[np.arange(len(raw)), np.arange(len(raw)) + 20] = 1
        match = np.array([[208, 0], [5, 3], [6, 8], [208, 0], [9, 11], [10, 15], [11, 2]], dtype="u1")
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            tokens.tofile(directory / "tokens.u8")
            prior.tofile(directory / "prior.f16")
            match.tofile(directory / "match.u8")
            manifest = dict(rows=len(raw), raw_offset=100, raw_bytes=len(raw),
                            raw_sha256=hashlib.sha256(raw).hexdigest(), alphabet=alphabet)
            (directory / "manifest.json").write_text(json.dumps(manifest))
            # Use a nonzero slice offset, a shuffled batch, and a partial last window.
            features = LoopClassicalFeatures.open(directory, raw[1:], raw_offset=101)
            batch = features.batch(np.array([1, 0]), 4, torch.device("cpu"))
            log_p = batch["ppmd_log_probs"]
            torch.testing.assert_close(log_p.exp().sum(-1), torch.ones(2, 4))
            self.assertTrue(torch.isfinite(log_p).all())
            self.assertEqual(log_p[1].argmax(-1).tolist(), alphabet[21:25])
            self.assertEqual(log_p[0, :2].argmax(-1).tolist(), alphabet[25:27])
            self.assertEqual(batch["match_byte"].tolist(), [[245, 244, 256, 256], [250, 249, 256, 246]])
            self.assertEqual(batch["match_length"].tolist(), [[15, 2, 0, 0], [3, 8, 0, 11]])
            torch.testing.assert_close(log_p[0, 2:].exp(), torch.full((2, 256), 1 / 256))
            with self.assertRaises(ValueError):
                LoopClassicalFeatures.open(directory, bytes(reversed(raw)), raw_offset=100)

    def test_loaded_byte_loop_starts_identical_then_learns_causally(self) -> None:
        torch.manual_seed(9)
        cfg = dict(context=8, width=16, heads=4, layers=4, position_encoding="rope", loop_middle=True)
        plain = ByteTransformer(**cfg)
        model = ByteTransformer(**cfg, ppmd_match=True)
        loaded = model.load_state_dict(plain.state_dict(), strict=False)
        self.assertFalse(loaded.unexpected_keys)
        opt = make_optimizer(model, "anvil2-only", total_steps=10, cautious_decay=True)
        x, y = torch.randint(256, (2, 8)), torch.randint(256, (2, 8))
        features = dict(ppmd_log_probs=torch.randn(2, 8, 256).log_softmax(-1),
                        match_byte=torch.randint(257, (2, 8)), match_length=torch.randint(16, (2, 8)))
        logits = model(x, **features)
        torch.testing.assert_close(logits, plain(x), rtol=0, atol=0)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        self.assertEqual(len(loaded.missing_keys), 4)
        for name in loaded.missing_keys:
            grad = model.get_parameter(name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0, name)
        opt.step()
        with torch.no_grad():
            new_logits = model(x, **features)
            for keys in (("ppmd_log_probs",), ("match_byte", "match_length")):
                changed = {key: t.clone() for key, t in features.items()}
                for key in keys:
                    changed[key][:, 4:] = features[key][:, 4:].flip(1)
                changed_logits = model(x, **changed)
                torch.testing.assert_close(changed_logits[:, :4], new_logits[:, :4], rtol=0, atol=0)
                self.assertTrue(torch.any(changed_logits[:, 4:] != new_logits[:, 4:]), str(keys))
