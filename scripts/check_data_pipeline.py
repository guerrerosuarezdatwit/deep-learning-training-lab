
from collections import Counter

import torch

from src.data.cifar10 import build_dataloaders


def main():

    torch.manual_seed(42)

    print("=" * 60)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 003 - Data Pipeline Verification")
    print("=" * 60)

    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=64,
        seed=42
    )

    print("\nDATASET SPLITS")
    print("-" * 60)

    for name, loader in [
        ("Training", train_loader),
        ("Validation", val_loader),
        ("Test", test_loader)
    ]:
        print(
            f"{name:<12} | "
            f"Samples: {len(loader.dataset):,} | "
            f"Batches: {len(loader)}"
        )

    train_indices = train_loader.dataset.indices
    val_indices = val_loader.dataset.indices

    targets = train_loader.dataset.dataset.targets

    train_counts = Counter(
        targets[i] for i in train_indices
    )

    val_counts = Counter(
        targets[i] for i in val_indices
    )

    assert len(train_indices) == 45000
    assert len(val_indices) == 5000
    assert len(test_loader.dataset) == 10000

    assert set(train_indices).isdisjoint(val_indices)

    assert all(train_counts[i] == 4500 for i in range(10))
    assert all(val_counts[i] == 500 for i in range(10))

    images, labels = next(iter(train_loader))

    print("\nBATCH INFORMATION")
    print("-" * 60)

    print(f"Image shape: {images.shape}")
    print(f"Label shape: {labels.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Label dtype: {labels.dtype}")
    print(f"Min value:   {images.min().item():.4f}")
    print(f"Max value:   {images.max().item():.4f}")

    assert images.shape == (64, 3, 32, 32)
    assert labels.shape == (64,)
    assert torch.isfinite(images).all()
    assert labels.dtype == torch.int64

    print("\n[PASS] Dataset sizes verified.")
    print("[PASS] No train-validation overlap.")
    print("[PASS] Balanced class distributions.")
    print("[PASS] Batch dimensions verified.")
    print("[PASS] Data pipeline completed successfully.")


if __name__ == "__main__":
    main()
