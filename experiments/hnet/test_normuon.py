import unittest

import torch

from .normuon import NorMuon


GRADIENT = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 0.0, 3.0],
        [1.0, 0.0, 1.0],
        [2.0, 2.0, 0.0],
        [0.0, 1.0, 1.0],
    ]
)


class TestNorMuon(unittest.TestCase):
    def test_first_step_matches_muon_norm_and_equalizes_rows(self):
        torch.manual_seed(7)
        lr = 3e-4
        p_normuon = torch.zeros(6, 3)
        p_muon = torch.zeros(6, 3)
        p_normuon.grad = GRADIENT.clone()
        p_muon.grad = GRADIENT.clone()
        normuon = NorMuon([p_normuon], lr=lr, weight_decay=0.0)
        muon = torch.optim.Muon(
            [p_muon],
            lr=lr,
            weight_decay=0.0,
            adjust_lr_fn="match_rms_adamw",
        )

        normuon.step()
        muon.step()

        normuon_update_norm = p_normuon.norm()
        muon_update_norm = p_muon.norm()
        torch.testing.assert_close(
            normuon_update_norm, muon_update_norm, rtol=0.02, atol=0.0
        )

        row_norms = p_normuon.norm(dim=1)
        torch.testing.assert_close(
            row_norms,
            row_norms[0].expand_as(row_norms),
            rtol=1e-4,
            atol=1e-8,
        )
        self.assertEqual(normuon.state[p_normuon]["v"].shape, (6, 1))

    def test_zero_grad_steps_stay_finite_and_zero(self):
        p = torch.zeros(6, 3)
        p.grad = torch.zeros_like(p)
        optimizer = NorMuon([p], weight_decay=0.0)
        optimizer.step()
        optimizer.step()
        self.assertTrue(bool(torch.isfinite(p).all()))
        self.assertTrue(bool((p == 0).all()))


if __name__ == "__main__":
    unittest.main()
