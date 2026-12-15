
from pathlib import Path
from collections import Counter
import random

import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# Project configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "outputs" / "figures"

BATCH_SIZE = 64
SEED = 42


def load_dataset():
    """Download and load the CIFAR-10 training dataset."""

    dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    return dataset


def inspect_dataset(dataset):
    """Inspect dataset structure and individual samples."""

    image, label = dataset[0]

    print("\nDATASET INFORMATION")
    print("-" * 60)

    print(f"Total samples: {len(dataset):,}")
    print(f"Classes:       {len(dataset.classes)}")
    print(f"Image shape:   {image.shape}")
    print(f"Tensor dtype:  {image.dtype}")
    print(f"Minimum value: {image.min().item():.4f}")
    print(f"Maximum value: {image.max().item():.4f}")
    print(f"Sample label:  {label}")
    print(f"Sample class:  {dataset.classes[label]}")

    counts = Counter(dataset.targets)

    print("\nCLASS DISTRIBUTION")
    print("-" * 60)

    for index, class_name in enumerate(dataset.classes):
        print(f"{index} | {class_name:<12} | {counts[index]:,}")

    return counts


def visualize_samples(dataset):
    """Display two randomly selected images per class."""

    rng = random.Random(SEED)

    fig, axes = plt.subplots(
        2,
        10,
        figsize=(18, 4)
    )

    for label, class_name in enumerate(dataset.classes):

        indices = [
            i for i, target in enumerate(dataset.targets)
            if target == label
        ]

        selected = rng.sample(indices, 2)

        for row, index in enumerate(selected):

            image, _ = dataset[index]

            # Convert CHW to HWC for Matplotlib
            image = image.permute(1, 2, 0).numpy()

            axes[row, label].imshow(
                image,
                interpolation="nearest"
            )

            axes[row, label].set_title(class_name)
            axes[row, label].axis("off")

    fig.suptitle("CIFAR-10 — Sample Images by Class")
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "dataset_samples.png",
        dpi=200,
        bbox_inches="tight"
    )


def visualize_distribution(dataset, counts):
    """Plot the number of training samples per class."""

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        dataset.classes,
        [counts[i] for i in range(len(dataset.classes))]
    )

    ax.set_title("CIFAR-10 — Training Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Samples")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "class_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )


def inspect_batch(dataset):
    """Inspect the dimensions of a mini-batch."""

    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    images, labels = next(iter(loader))

    print("\nMINI-BATCH INFORMATION")
    print("-" * 60)

    print(f"Batch size:        {BATCH_SIZE}")
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")
    print(f"Batches per epoch: {len(loader)}")
    print(f"Total values:      {images.numel():,}")
    print(f"Tensor device:     {images.device}")


def main():

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 002 - CIFAR-10 Dataset Inspection")
    print("=" * 60)

    dataset = load_dataset()

    counts = inspect_dataset(dataset)

    inspect_batch(dataset)

    visualize_samples(dataset)
    visualize_distribution(dataset, counts)

    print(f"\nFigures saved to: {FIGURE_DIR}")
    print("[PASS] Dataset inspection completed.")

    plt.show()


if __name__ == "__main__":
    main()
