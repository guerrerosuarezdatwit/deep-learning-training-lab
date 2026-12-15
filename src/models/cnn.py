
import torch
from torch import nn


class BaselineCNN(nn.Module):
    """Baseline convolutional neural network for CIFAR-10."""

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Convolutional Block 2
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Convolutional Block 3
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, num_classes)
        )

    def forward(self, x):
        """Perform forward propagation."""

        x = self.features(x)
        x = self.classifier(x)

        return x
