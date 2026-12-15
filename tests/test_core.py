import unittest

import numpy as np
import torch

from torch import nn

from src.models.cnn import BaselineCNN
from src.data.cifar10 import create_split
from src.engine.interpretability import compute_gradcam
from src.engine.landscape import create_direction


class TestCNN(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.model = BaselineCNN()

    def test_parameter_count(self):

        count = sum(
            p.numel()
            for p in self.model.parameters()
            if p.requires_grad
        )

        self.assertEqual(count, 113738)

    def test_forward_shape(self):

        images = torch.randn(4, 3, 32, 32)

        logits = self.model(images)

        self.assertEqual(logits.shape, (4, 10))
        self.assertTrue(torch.isfinite(logits).all())

    def test_probability_distribution(self):

        images = torch.randn(4, 3, 32, 32)

        logits = self.model(images)
        probabilities = torch.softmax(logits, dim=1)

        self.assertTrue(torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(4),
            atol=1e-6
        ))

    def test_backward_pass(self):

        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 2, 3])

        logits = self.model(images)

        loss = nn.CrossEntropyLoss()(logits, labels)

        loss.backward()

        for parameter in self.model.parameters():

            self.assertIsNotNone(parameter.grad)

            self.assertTrue(
                torch.isfinite(parameter.grad).all()
            )

    def test_gradcam(self):

        self.model.eval()

        captured = {}

        def hook(module, inputs, output):
            captured["activations"] = output

        handle = self.model.features[7].register_forward_hook(
            hook
        )

        try:

            image = torch.randn(1, 3, 32, 32)
            logits = self.model(image)

            raw, heatmap = compute_gradcam(
                logits,
                captured["activations"],
                target=0
            )

        finally:
            handle.remove()

        self.assertEqual(raw.shape, (8, 8))
        self.assertEqual(heatmap.shape, (32, 32))

        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreaterEqual(heatmap.min(), 0)
        self.assertLessEqual(heatmap.max(), 1.000001)

    def test_filter_normalization(self):

        generator = torch.Generator().manual_seed(42)

        direction = create_direction(
            self.model,
            generator
        )

        for name, parameter in self.model.named_parameters():

            if parameter.ndim <= 1:

                self.assertEqual(
                    torch.count_nonzero(direction[name]).item(),
                    0
                )

                continue

            weights = parameter.detach().flatten(1)
            perturbation = direction[name].flatten(1)

            self.assertTrue(torch.allclose(
                weights.norm(dim=1),
                perturbation.norm(dim=1),
                atol=1e-6
            ))


class TestDataSplit(unittest.TestCase):

    def setUp(self):

        self.targets = [
            label
            for label in range(10)
            for _ in range(5000)
        ]

    def test_split_sizes(self):

        train, val = create_split(
            self.targets,
            seed=42
        )

        self.assertEqual(len(train), 45000)
        self.assertEqual(len(val), 5000)

    def test_no_data_leakage(self):

        train, val = create_split(
            self.targets,
            seed=42
        )

        self.assertTrue(
            set(train).isdisjoint(set(val))
        )

        self.assertEqual(
            set(train) | set(val),
            set(range(len(self.targets)))
        )

    def test_reproducible_split(self):

        first = create_split(self.targets, seed=42)
        second = create_split(self.targets, seed=42)

        self.assertEqual(first, second)

    def test_class_balance(self):

        _, val = create_split(
            self.targets,
            seed=42
        )

        labels = [
            self.targets[index]
            for index in val
        ]

        counts = np.bincount(labels, minlength=10)

        np.testing.assert_array_equal(
            counts,
            np.full(10, 500)
        )


if __name__ == "__main__":
    unittest.main()