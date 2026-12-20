"""The DRL proximal gradient matches (mu/2)||w - w_global||^2."""

from __future__ import annotations

import unittest

import torch

from federated.aggregation.fedprox import add_proximal_gradient, proximal_term


class ProximalGradientTests(unittest.TestCase):
    def test_gradient_matches_the_scalar_penalty(self) -> None:
        weight = torch.tensor([2.0, -1.0], requires_grad=True)
        reference = torch.tensor([0.0, 0.0])
        weight.grad = torch.tensor([1.0, 1.0])
        add_proximal_gradient([weight], [reference], mu=0.5)
        loss = proximal_term([weight.detach().requires_grad_(True)], [reference], mu=0.5)
        loss.backward()
        # The added gradient is mu * (w - ref) on top of the task gradient.
        self.assertTrue(torch.equal(weight.grad, torch.tensor([2.0, 0.5])))

    def test_zero_mu_leaves_the_task_gradient(self) -> None:
        weight = torch.nn.Parameter(torch.tensor([3.0]))
        weight.grad = torch.tensor([4.0])
        add_proximal_gradient([weight], [torch.tensor([0.0])], mu=0.0)
        self.assertEqual(float(weight.grad), 4.0)

    def test_missing_gradient_is_skipped(self) -> None:
        weight = torch.nn.Parameter(torch.tensor([3.0]))
        add_proximal_gradient([weight], [torch.tensor([0.0])], mu=1.0)
        self.assertIsNone(weight.grad)


if __name__ == "__main__":
    unittest.main()
