"""Residual CNN for CIFAR-10.

A compact ResNet-9 style network (the family used in the DAWNBench
CIFAR-10 speed records), scaled to half width so it still trains in a
few minutes on a laptop GPU and runs in a web browser.

Layout (default width=32):

    prep      Conv-BN-ReLU            32 x 32 x 32
    layer1    Conv-BN-ReLU + MaxPool  64 x 16 x 16
    res1      2 x Conv-BN-ReLU (+ skip)
    layer2    Conv-BN-ReLU + MaxPool  128 x 8 x 8
    layer3    Conv-BN-ReLU + MaxPool  256 x 4 x 4
    res3      2 x Conv-BN-ReLU (+ skip)
    head      GlobalMaxPool -> Linear 10
"""

import torch
from torch import nn


def conv_bn(in_channels, out_channels, pool=False):
    """3 x 3 convolution, batch norm, ReLU and optional 2 x 2 pooling."""

    layers = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    ]

    if pool:
        layers.append(nn.MaxPool2d(2))

    return nn.Sequential(*layers)


class Residual(nn.Module):
    """Two conv-bn-relu blocks with an identity shortcut."""

    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            conv_bn(channels, channels),
            conv_bn(channels, channels)
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualCNN(nn.Module):
    """ResNet-9 style classifier for 32 x 32 RGB images."""

    def __init__(self, num_classes=10, width=32):
        super().__init__()

        c = width

        self.prep = conv_bn(3, c)
        self.layer1 = conv_bn(c, 2 * c, pool=True)
        self.res1 = Residual(2 * c)
        self.layer2 = conv_bn(2 * c, 4 * c, pool=True)
        self.layer3 = conv_bn(4 * c, 8 * c, pool=True)
        self.res3 = Residual(8 * c)

        self.pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * c, num_classes)

        # Scaling the logits stabilises training with OneCycle.
        self.scale = 0.125

    # Named stages, in order. Used by the web exporter and
    # interpretability tools to tap intermediate activations.
    STAGES = ["prep", "layer1", "res1", "layer2", "layer3", "res3"]

    def forward_features(self, x):
        """Return every stage output plus the pooled embedding."""

        outputs = {}

        for name in self.STAGES:
            x = getattr(self, name)(x)
            outputs[name] = x

        outputs["embedding"] = self.flatten(self.pool(x))

        return outputs

    def forward(self, x):

        for name in self.STAGES:
            x = getattr(self, name)(x)

        x = self.flatten(self.pool(x))

        return self.fc(x) * self.scale
