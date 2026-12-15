
from pathlib import Path
import random

import numpy as np
import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


def create_split(targets, seed=42):
    """Create reproducible, stratified train and validation splits."""

    rng = random.Random(seed)

    train_indices = []
    val_indices = []

    for label in range(10):

        indices = [
            i for i, target in enumerate(targets)
            if target == label
        ]

        rng.shuffle(indices)

        val_indices.extend(indices[:500])
        train_indices.extend(indices[500:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return train_indices, val_indices


def compute_channel_statistics(data, indices):
    """Calculate RGB statistics using training images only."""

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_squared_sum = np.zeros(3, dtype=np.float64)

    pixel_count = 0

    for start in range(0, len(indices), 1024):

        chunk = indices[start:start + 1024]

        pixels = (
            data[chunk]
            .reshape(-1, 3)
            .astype(np.float64) / 255.0
        )

        channel_sum += pixels.sum(axis=0)
        channel_squared_sum += (pixels ** 2).sum(axis=0)

        pixel_count += len(pixels)

    mean = channel_sum / pixel_count

    std = np.sqrt(
        channel_squared_sum / pixel_count - mean ** 2
    )

    return tuple(mean.tolist()), tuple(std.tolist())


def build_dataloaders(
    batch_size=64,
    seed=42,
    num_workers=0,
    augmentation=True
):
    """Build independent training, validation and test loaders."""

    raw_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=False
    )

    train_indices, val_indices = create_split(
        raw_dataset.targets,
        seed=seed
    )

    mean, std = compute_channel_statistics(
        raw_dataset.data,
        train_indices
    )

    print(f"Training RGB mean: {mean}")
    print(f"Training RGB std:  {std}")

    # Training transformations
    train_operations = []

    if augmentation:
        train_operations.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5)
        ])

    train_operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    train_transform = transforms.Compose(train_operations)

    # Validation and test transformations
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Separate dataset objects prevent transform conflicts
    raw_dataset.transform = train_transform

    val_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=eval_transform
    )

    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=False,
        transform=eval_transform
    )

    train_subset = Subset(raw_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    generator = torch.Generator().manual_seed(seed)

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=generator,
        **loader_options
    )

    val_loader = DataLoader(
        val_subset,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader
