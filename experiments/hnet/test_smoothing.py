import unittest

import torch

from .model import smooth_loop, smooth_scan


class TestSmoothing(unittest.TestCase):
    def test_loop_scan_outputs_and_gradients_match(self):
        torch.manual_seed(7)
        width = 5
        z_base = torch.randn(2, 31, width, dtype=torch.double)
        prob_base = torch.rand(2, 31, dtype=torch.double) * 0.999
        prob_base[:, ::5] = 1.0
        cotangent_base = torch.randn(2, 31, width, dtype=torch.double)

        for n in (1, 3, 16, 31):
            with self.subTest(n=n):
                z_values = z_base[:, :n]
                prob_values = prob_base[:, :n]
                cotangent = cotangent_base[:, :n]
                results = []
                for function in (smooth_loop, smooth_scan):
                    z = z_values.clone().requires_grad_()
                    prob = prob_values.clone().requires_grad_()
                    output = function(z, prob)
                    output.backward(cotangent)
                    results.append((output, z.grad, prob.grad, z, prob))

                loop_output, loop_z_grad, loop_p_grad, _, loop_prob = results[0]
                scan_output, scan_z_grad, scan_p_grad, _, scan_prob = results[1]
                torch.testing.assert_close(
                    loop_output, scan_output, rtol=1e-9, atol=1e-10
                )
                torch.testing.assert_close(
                    loop_z_grad, scan_z_grad, rtol=1e-9, atol=1e-10
                )
                loop_p_grad = (
                    torch.zeros_like(loop_prob) if loop_p_grad is None else loop_p_grad
                )
                scan_p_grad = (
                    torch.zeros_like(scan_prob) if scan_p_grad is None else scan_p_grad
                )
                torch.testing.assert_close(
                    loop_p_grad, scan_p_grad, rtol=1e-9, atol=1e-10
                )


if __name__ == "__main__":
    unittest.main()
