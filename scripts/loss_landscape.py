
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from torch import nn

from src.data.cifar10 import build_dataloaders
from src.models.cnn import BaselineCNN
from src.engine.landscape import compute_landscape


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, required=True
    )

    parser.add_argument(
        "--resolution", type=int, default=11
    )

    parser.add_argument(
        "--span", type=float, default=1.0
    )

    parser.add_argument(
        "--direction-seed", type=int, default=42
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if args.span <= 0:
        raise ValueError("Span must be positive.")

    device = torch.device("cuda")

    run_dir = args.run_dir

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    summary = json.loads(
        (run_dir / "summary.json").read_text()
    )

    _, val_loader, _ = build_dataloaders(
        batch_size=256,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    # Cache the fixed validation dataset on the GPU.
    validation_batches = [
        (images.to(device), labels.to(device))
        for images, labels in val_loader
    ]

    model = BaselineCNN().to(device)

    checkpoint = run_dir / "checkpoints" / "best_model.pt"

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )
    )

    criterion = nn.CrossEntropyLoss()

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 011 - 3D Loss Landscape")
    print("=" * 70)
    print(f"Checkpoint: Epoch {summary['best_epoch']}")
    print(f"Resolution: {args.resolution} x {args.resolution}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    result = compute_landscape(
        model=model,
        loader=validation_batches,
        criterion=criterion,
        device=device,
        resolution=args.resolution,
        span=args.span,
        seed=args.direction_seed
    )

    center = args.resolution // 2

    center_loss = result["losses"][center, center]
    center_accuracy = result["accuracies"][center, center]

    expected_loss = summary["best_val_loss"]

    if not np.isclose(
        center_loss, expected_loss, atol=1e-3, rtol=0
    ):
        raise RuntimeError(
            "Landscape center does not match checkpoint loss."
        )

    output_dir = (
        run_dir / "landscape"
        / f"grid_{args.resolution}_span_{args.span}_seed_{args.direction_seed}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "landscape.npz",
        alphas=result["alphas"],
        betas=result["betas"],
        losses=result["losses"],
        accuracies=result["accuracies"]
    )

    torch.save({
        key: {
            name: tensor.cpu()
            for name, tensor in result[key].items()
        }
        for key in ("direction_1", "direction_2")
    }, output_dir / "directions.pt")

    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": summary["best_epoch"],
        "resolution": args.resolution,
        "span": args.span,
        "direction_seed": args.direction_seed,
        "dataset_split": "validation",
        "validation_samples": len(val_loader.dataset),
        "center_loss": float(center_loss),
        "center_accuracy": float(center_accuracy),
        "expected_loss": expected_loss,
        "perturb_biases": False
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=4)
    )

    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=result["alphas"],
        y=result["betas"],
        z=result["losses"],
        customdata=result["accuracies"],
        colorscale="Viridis",
        colorbar=dict(title="Loss"),
        hovertemplate=(
            "Alpha: %{x:.3f}<br>"
            "Beta: %{y:.3f}<br>"
            "Loss: %{z:.4f}<br>"
            "Accuracy: %{customdata:.2f}%"
            "<extra></extra>"
        )
    ))

    fig.add_trace(go.Scatter3d(
        x=[0],
        y=[0],
        z=[center_loss],
        mode="markers",
        name="Trained model",
        marker=dict(size=7, color="red")
    ))

    fig.update_layout(
        title="Baseline CNN - Validation Loss Landscape",
        template="plotly_dark",
        scene=dict(
            xaxis_title="Alpha",
            yaxis_title="Beta",
            zaxis_title="Cross-Entropy Loss",
            aspectmode="auto"
        ),
        margin=dict(l=0, r=0, b=0, t=60)
    )

    fig.write_html(
        str(output_dir / "loss_landscape.html")
    )

    print(f"\nExpected center loss: {expected_loss:.6f}")
    print(f"Computed center loss: {center_loss:.6f}")
    print(f"Center accuracy: {center_accuracy:.2f}%")
    print(f"Results saved to: {output_dir}")
    print("[PASS] Loss landscape completed.")


if __name__ == "__main__":
    main()
