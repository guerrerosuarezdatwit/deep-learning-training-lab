
import torch
from torch import nn

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


def main():

    torch.manual_seed(42)

    device = torch.device("cuda")

    print("=" * 60)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 004 - CNN Architecture Verification")
    print("=" * 60)

    # Initialize the model
    model = BaselineCNN().to(device)

    print("\nMODEL ARCHITECTURE")
    print("-" * 60)
    print(model)

    # Count trainable parameters
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nTrainable parameters: {parameters:,}")

    # Load a real CIFAR-10 mini-batch
    train_loader, _, _ = build_dataloaders(
        batch_size=64,
        seed=42
    )

    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    # Inspect intermediate feature dimensions
    print("\nFEATURE MAP DIMENSIONS")
    print("-" * 60)

    with torch.no_grad():
        x = images

        print(f"Input: {tuple(x.shape)}")

        for index, layer in enumerate(model.features):
            x = layer(x)

            print(
                f"Layer {index + 1} | "
                f"{layer.__class__.__name__:<12} | "
                f"{tuple(x.shape)}"
            )

    # Forward propagation
    outputs = model(images)

    # Loss calculation
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)

    # Backpropagation
    loss.backward()

    # Predictions
    predictions = outputs.argmax(dim=1)

    accuracy = (
        (predictions == labels)
        .float()
        .mean()
        .item() * 100
    )

    print("\nFORWARD & BACKWARD TEST")
    print("-" * 60)

    print(f"Input shape:     {tuple(images.shape)}")
    print(f"Output shape:    {tuple(outputs.shape)}")
    print(f"Initial loss:    {loss.item():.6f}")
    print(f"Batch accuracy:  {accuracy:.2f}%")
    print(f"Output device:   {outputs.device}")

    # Inspect gradient magnitudes
    print("\nGRADIENT NORMS")
    print("-" * 60)

    for name, parameter in model.named_parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

        print(
            f"{name:<25} | "
            f"{parameter.grad.norm().item():.6f}"
        )

    # Automated verification
    assert parameters == 113738
    assert outputs.shape == (64, 10)
    assert outputs.is_cuda
    assert torch.isfinite(loss)

    print("\n[PASS] Parameter count verified.")
    print("[PASS] CNN forward propagation verified.")
    print("[PASS] Cross-entropy loss verified.")
    print("[PASS] Backpropagation verified.")
    print("[PASS] CNN architecture verified successfully.")


if __name__ == "__main__":
    main()
