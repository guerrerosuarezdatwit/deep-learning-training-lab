
import sys
import torch
import torchvision


def check_environment():
    """Display environment and GPU information."""

    print("=" * 60)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 001 - GPU Training Sanity Check")
    print("=" * 60)

    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"TorchVision: {torchvision.__version__}")
    print(f"CUDA:        {torch.version.cuda}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(0)

    print(f"GPU:         {properties.name}")
    print(f"VRAM:        {properties.total_memory / 1024**3:.2f} GiB")
    print(f"Device:      {device}")

    return device


def run_training_test(device):
    """Verify forward, backward, and optimization on the GPU."""

    # Input and ground truth
    x = torch.tensor(3.0, device=device)
    y = torch.tensor(10.0, device=device)

    # Trainable parameters
    w = torch.tensor(2.0, device=device, requires_grad=True)
    b = torch.tensor(1.0, device=device, requires_grad=True)

    # Optimizer configuration
    optimizer = torch.optim.SGD([w, b], lr=0.01)

    with torch.no_grad():
        initial_loss = ((w * x + b) - y).square().item()

    print("\nTRAINING")
    print("-" * 60)

    # Training loop
    for step in range(1, 26):

        optimizer.zero_grad()

        prediction = w * x + b

        loss = (prediction - y) ** 2

        loss.backward()

        optimizer.step()

        if step == 1 or step % 5 == 0:
            print(
                f"Step {step:02d} | "
                f"Prediction: {prediction.item():.6f} | "
                f"Loss: {loss.item():.6f}"
            )

    # Evaluate the updated parameters
    with torch.no_grad():
        final_prediction = w * x + b
        final_loss = (final_prediction - y) ** 2

    torch.cuda.synchronize()

    # Final results
    print("\nRESULTS")
    print("-" * 60)
    print(f"Final weight:     {w.item():.6f}")
    print(f"Final bias:       {b.item():.6f}")
    print(f"Final prediction: {final_prediction.item():.6f}")
    print(f"Initial loss:     {initial_loss:.6f}")
    print(f"Final loss:       {final_loss.item():.6f}")
    print(f"Tensor device:    {final_prediction.device}")

    assert final_prediction.is_cuda
    assert final_loss.item() < initial_loss
    assert final_loss.item() < 0.001

    print("\n[PASS] GPU training test completed successfully.")


if __name__ == "__main__":
    device = check_environment()
    run_training_test(device)
