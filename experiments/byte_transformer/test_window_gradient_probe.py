import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import ByteTransformer
from .optimizers import matrix_parameters_and_freeze
from .window_gradient_probe import WindowGradientProbe


class TestWindowGradientProbe(unittest.TestCase):
    def test_frozen_window_uses_its_own_gradient_and_preserves_training_state(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = ByteTransformer(
                context=4, width=8, heads=2, layers=4, position_encoding="rope", loop_middle=True,
            )
        parameters = matrix_parameters_and_freeze(model)
        y = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [1, 4, 3, 2], [2, 1, 1, -100]])
        x = F.pad(y[:, :-1], (1, 0))
        F.cross_entropy(model(x[:1]).flatten(0, 1), y[0]).backward()
        grad_before = [parameter.grad.clone() for parameter in parameters]
        model.blocks[0].eval()
        modes_before = [module.training for module in model.modules()]
        rng_before = torch.random.get_rng_state()

        def reference(index: int) -> tuple[float, Tensor]:
            loss = F.cross_entropy(model(x[index:index+1]).flatten(0, 1), y[index])
            gradients = torch.autograd.grad(loss, parameters)
            return loss.item() / math.log(2), torch.cat([gradient.flatten() for gradient in gradients])

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "window_gradients.jsonl"
            probe = WindowGradientProbe(log, model, x, y, window_count=2, corpus_offset=1000)
            self.assertEqual(probe.window_ids, sorted(set(probe.window_ids)))
            self.assertNotIn(3, probe.window_ids)
            index = probe.window_ids[0]
            references = []
            for epoch in range(3):
                if epoch:
                    with torch.no_grad():
                        model.emb.weight[epoch].add_(torch.arange(8) * 0.02)
                references.append(reference(index))
                weights = [parameter.detach().clone() for parameter in parameters]
                probe.measure(epoch=epoch, step=epoch * 10)
                torch.testing.assert_close(weights, parameters, rtol=0, atol=0)
            records = [json.loads(line) for line in log.read_text().splitlines()]

        torch.testing.assert_close(grad_before, [parameter.grad for parameter in parameters], rtol=0, atol=0)
        self.assertEqual(modes_before, [module.training for module in model.modules()])
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        self.assertEqual([(row["epoch"], row["window_index"]) for row in records],
                         [(epoch, window) for epoch in range(3) for window in probe.window_ids])
        for (bpb, grad), row in zip(references, records[::2], strict=True):
            self.assertEqual((row["byte_offset"], row["byte_count"]), (1000 + 4 * index, 4))
            self.assertAlmostEqual(row["bpb"], bpb, places=6)
            self.assertAlmostEqual(row["grad_l2"], grad.norm().item(), places=6)
            self.assertAlmostEqual(row["grad_l2"], math.hypot(*row["grad_l2_by_group"].values()), places=6)
            self.assertAlmostEqual(row["cosine_to_initial"],
                                   F.cosine_similarity(grad, references[0][1], dim=0).item(), places=6)
        self.assertIsNone(records[0]["cosine_to_previous"])
        self.assertAlmostEqual(records[4]["cosine_to_previous"],
                               F.cosine_similarity(references[2][1], references[1][1], dim=0).item(), places=6)


if __name__ == "__main__":
    unittest.main()
