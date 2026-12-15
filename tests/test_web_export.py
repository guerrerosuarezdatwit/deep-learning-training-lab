"""Tests for the residual model and the web exporter.

The exporter turns a PyTorch model into a flat op list with BatchNorm
folded into the convolutions (what web/js/engine.js executes). These tests
run that op list with a tiny NumPy interpreter and check it reproduces
PyTorch's logits, so the browser and the training code cannot drift apart.
"""

import unittest

import numpy as np
import torch

from src.models import build_model
from src.engine.experiment import validate_config, build_optimizer, build_scheduler
from scripts.export_web import Packer, describe


def run_ops(ops, head, tensors, x):
    """Reference interpreter for the exported op list (one CHW image)."""

    stack = []
    for op in ops:
        kind = op["op"]
        if kind == "conv":
            w, b = tensors[op["w"]], tensors[op["b"]]
            c, h, wd = x.shape
            padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
            out = np.zeros((w.shape[0], h, wd))
            for ky in range(3):
                for kx in range(3):
                    patch = padded[:, ky:ky + h, kx:kx + wd]
                    out += np.einsum("oc,chw->ohw", w[:, :, ky, kx], patch)
            x = out + b[:, None, None]
        elif kind == "relu":
            x = np.maximum(x, 0)
        elif kind == "maxpool":
            c, h, wd = x.shape
            x = x.reshape(c, h // 2, 2, wd // 2, 2).max(axis=(2, 4))
        elif kind == "push":
            stack.append(x)
        elif kind == "addpop":
            x = x + stack.pop()

    w, b = tensors[head["w"]], tensors[head["b"]]
    if head["type"] == "flatten_linear":
        return (w @ x.reshape(-1) + b) * head["scale"]
    return (w @ x.reshape(x.shape[0], -1).max(axis=1) + b) * head["scale"]


class TestResidualCNN(unittest.TestCase):

    def test_forward_and_features(self):

        model = build_model("ResidualCNN").eval()
        x = torch.randn(3, 3, 32, 32)

        self.assertEqual(model(x).shape, (3, 10))

        feats = model.forward_features(x)
        self.assertEqual(feats["res3"].shape, (3, 256, 4, 4))
        self.assertEqual(feats["embedding"].shape, (3, 256))

    def test_parameter_count(self):

        model = build_model("ResidualCNN")
        count = sum(p.numel() for p in model.parameters())
        self.assertEqual(count, 1646122)

    def test_unknown_model(self):

        with self.assertRaises(ValueError):
            build_model("NotAModel")


class TestExportEquivalence(unittest.TestCase):

    def check(self, name):

        torch.manual_seed(0)
        model = build_model(name).eval()

        # Give BatchNorm non-trivial statistics so folding is exercised.
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 2.0)
                module.weight.data.uniform_(0.5, 1.5)
                module.bias.data.uniform_(-0.2, 0.2)

        packer = Packer()
        ops, taps, head = describe(model, name, packer)

        blob = np.frombuffer(packer.blob(), dtype=np.float16)
        tensors = [
            blob[t["offset"]:t["offset"] + int(np.prod(t["shape"]))]
            .astype(np.float64).reshape(t["shape"])
            for t in packer.tensors
        ]

        x = torch.randn(1, 3, 32, 32)
        expected = model(x)[0].detach().numpy()
        actual = run_ops(ops, head, tensors, x[0].double().numpy())

        # float16 weights: small numeric differences, same ranking.
        np.testing.assert_allclose(actual, expected, atol=0.05, rtol=0.02)
        self.assertEqual(actual.argmax(), expected.argmax())
        self.assertEqual(len(taps), 6)

    def test_baseline_export(self):
        self.check("BaselineCNN")

    def test_residual_export(self):
        self.check("ResidualCNN")


class TestTrainingRecipe(unittest.TestCase):

    def config(self, **overrides):
        config = {
            "run_name": "t", "model": "ResidualCNN", "dataset": "CIFAR-10",
            "epochs": 3, "batch_size": 8, "learning_rate": 0.1,
            "optimizer": "SGD", "momentum": 0.9, "nesterov": True,
            "weight_decay": 5e-4, "scheduler": "onecycle",
            "label_smoothing": 0.1, "loss_function": "CrossEntropyLoss",
            "augmentation": True, "seed": 0, "num_workers": 0
        }
        config.update(overrides)
        return config

    def test_valid_config(self):
        validate_config(self.config())

    def test_invalid_scheduler(self):
        with self.assertRaises(ValueError):
            validate_config(self.config(scheduler="cosine-ish"))

    def test_onecycle_peaks_at_learning_rate(self):

        config = self.config()
        model = build_model("ResidualCNN")
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config, steps_per_epoch=10)

        lrs = []
        for _ in range(30):
            optimizer.step()
            scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])

        self.assertGreater(max(lrs), 0.095)
        self.assertLessEqual(max(lrs), 0.1 + 1e-9)
        self.assertLess(lrs[-1], 0.01)


if __name__ == "__main__":
    unittest.main()
