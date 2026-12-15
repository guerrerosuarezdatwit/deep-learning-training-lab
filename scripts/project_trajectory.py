
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go

from torch import nn
from torch.nn.utils import parameters_to_vector
from sklearn.decomposition import PCA
from plotly.subplots import make_subplots

from src.data.cifar10 import build_dataloaders
from src.models.cnn import BaselineCNN
from src.engine.trainer import evaluate


@torch.no_grad()
def evaluate_vector(model, vector, loader, criterion, device):
    """Evaluate a complete parameter vector."""

    offset = 0

    for parameter in model.parameters():

        count = parameter.numel()

        parameter.copy_(
            vector[offset:offset + count].reshape_as(parameter)
        )

        offset += count

    return evaluate(model, loader, criterion, device)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, required=True
    )

    parser.add_argument(
        "--resolution", type=int, default=21
    )

    args = parser.parse_args()

    if args.resolution < 3 or args.resolution % 2 == 0:
        raise ValueError("Resolution must be odd and >= 3.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    run_dir = args.run_dir

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    summary = json.loads(
        (run_dir / "summary.json").read_text()
    )

    best_epoch = summary["best_epoch"]

    model = BaselineCNN()
    vectors = []

    # Load every checkpoint into parameter space.
    for epoch in range(config["epochs"] + 1):

        checkpoint = (
            run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt"
        )

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )

        vector = parameters_to_vector(
            model.parameters()
        ).detach().clone()

        vectors.append(vector)

    X = torch.stack(vectors).numpy()

    print(f"Checkpoint matrix: {X.shape}")

    # Find the principal directions of training.
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(X)

    basis = pca.components_

    # Anchor the coordinate system at the best checkpoint.
    origin = X[best_epoch].copy()
    displacements = X - origin

    coordinates = displacements @ basis.T

    reconstructed = coordinates @ basis

    residuals = np.linalg.norm(
        displacements - reconstructed, axis=1
    )

    explained_variance = pca.explained_variance_ratio_

    print(f"PC1 variance: {explained_variance[0]:.2%}")
    print(f"PC2 variance: {explained_variance[1]:.2%}")
    print(f"Total explained variance: {explained_variance.sum():.2%}")

    device = torch.device("cuda")
    model = model.to(device).eval()

    _, val_loader, _ = build_dataloaders(
        batch_size=256,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    batches = [
        (images.to(device), labels.to(device))
        for images, labels in val_loader
    ]

    criterion = nn.CrossEntropyLoss()

    base = torch.from_numpy(origin).to(device)
    directions = torch.from_numpy(basis).to(device)
    checkpoint_vectors = torch.from_numpy(X).to(device)

    # Sample a PCA plane containing the projected trajectory.
    spans = np.maximum(
        np.abs(coordinates).max(axis=0) * 1.1,
        0.01
    )

    alphas = np.linspace(
        -spans[0], spans[0], args.resolution
    )

    betas = np.linspace(
        -spans[1], spans[1], args.resolution
    )

    losses = np.zeros(
        (args.resolution, args.resolution)
    )

    total = args.resolution ** 2
    completed = 0

    for i, beta in enumerate(betas):

        for j, alpha in enumerate(alphas):

            vector = (
                base
                + float(alpha) * directions[0]
                + float(beta) * directions[1]
            )

            metrics = evaluate_vector(
                model, vector, batches, criterion, device
            )

            losses[i, j] = metrics["loss"]

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"PCA plane loss: {metrics['loss']:.6f}"
            )

    center = args.resolution // 2
    center_loss = losses[center, center]

    if not np.isclose(
        center_loss,
        summary["best_val_loss"],
        atol=1e-3,
        rtol=0
    ):
        raise RuntimeError("Center loss verification failed.")

    # Evaluate original and projected checkpoint states.
    rows = []

    for epoch, (alpha, beta) in enumerate(coordinates):

        original = evaluate_vector(
            model,
            checkpoint_vectors[epoch],
            batches,
            criterion,
            device
        )

        projected_vector = (
            base
            + float(alpha) * directions[0]
            + float(beta) * directions[1]
        )

        projected = evaluate_vector(
            model,
            projected_vector,
            batches,
            criterion,
            device
        )

        rows.append({
            "epoch": epoch,
            "pc1": float(alpha),
            "pc2": float(beta),
            "actual_loss": original["loss"],
            "projected_loss": projected["loss"],
            "actual_accuracy": original["accuracy"],
            "projected_accuracy": projected["accuracy"],
            "projection_residual": float(residuals[epoch])
        })

    output_dir = run_dir / "trajectory"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "trajectory.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        output_dir / "trajectory_landscape.npz",
        alphas=alphas,
        betas=betas,
        losses=losses,
        coordinates=coordinates,
        basis=basis,
        origin=origin,
        explained_variance=explained_variance,
        residuals=residuals
    )

    epochs = [row["epoch"] for row in rows]

    projected_losses = [
        row["projected_loss"] for row in rows
    ]

    customdata = np.array([
        [
            row["epoch"],
            row["actual_loss"],
            row["projected_loss"],
            row["projection_residual"]
        ]
        for row in rows
    ])

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "xy"}]],
        subplot_titles=(
            "3D Optimization Trajectory",
            "2D Contour Trajectory"
        )
    )

    fig.add_trace(
        go.Surface(
            x=alphas,
            y=betas,
            z=losses,
            coloraxis="coloraxis",
            opacity=0.85
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Contour(
            x=alphas,
            y=betas,
            z=losses,
            coloraxis="coloraxis",
            ncontours=30
        ),
        row=1,
        col=2
    )

    hover = (
        "Epoch: %{customdata[0]:.0f}<br>"
        "Actual loss: %{customdata[1]:.4f}<br>"
        "Projected loss: %{customdata[2]:.4f}<br>"
        "Projection residual: %{customdata[3]:.4f}"
        "<extra></extra>"
    )

    fig.add_trace(
        go.Scatter3d(
            x=coordinates[:, 0],
            y=coordinates[:, 1],
            z=projected_losses,
            mode="lines+markers",
            name="Projected trajectory",
            customdata=customdata,
            hovertemplate=hover,
            line=dict(color="white", width=4),
            marker=dict(
                size=4,
                color=epochs,
                colorscale="Turbo"
            )
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=coordinates[:, 0],
            y=coordinates[:, 1],
            mode="lines+markers",
            showlegend=False,
            customdata=customdata,
            hovertemplate=hover,
            line=dict(color="white", width=2),
            marker=dict(
                size=7,
                color=epochs,
                colorscale="Turbo"
            )
        ),
        row=1,
        col=2
    )

    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[center_loss],
            mode="markers",
            name=f"Best checkpoint - Epoch {best_epoch}",
            marker=dict(color="red", size=8, symbol="diamond")
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            showlegend=False,
            marker=dict(color="red", size=12, symbol="diamond")
        ),
        row=1,
        col=2
    )

    fig.update_scenes(
        xaxis_title="PC1",
        yaxis_title="PC2",
        zaxis_title="Validation Loss"
    )

    fig.update_xaxes(title_text="PC1", row=1, col=2)

    fig.update_yaxes(
        title_text="PC2",
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=2
    )

    fig.update_layout(
        title="CNN Optimization Trajectory - PCA",
        template="plotly_dark",
        height=800,
        coloraxis=dict(
            colorscale="Viridis",
            colorbar=dict(title="Loss")
        ),
        margin=dict(l=30, r=80, t=90, b=60)
    )

    fig.write_html(
        str(output_dir / "optimization_trajectory.html")
    )

    print("\nTRAJECTORY SUMMARY")
    print(f"Checkpoints: {len(rows)}")
    print(f"Parameters: {X.shape[1]:,}")
    print(f"PC1 explained variance: {explained_variance[0]:.2%}")
    print(f"PC2 explained variance: {explained_variance[1]:.2%}")
    print(f"Combined explained variance: {explained_variance.sum():.2%}")
    print(f"Best checkpoint: Epoch {best_epoch}")
    print(f"Center loss: {center_loss:.6f}")
    print(f"Initial actual loss: {rows[0]['actual_loss']:.6f}")
    print(f"Final actual loss: {rows[-1]['actual_loss']:.6f}")
    print(f"Results saved to: {output_dir}")
    print("[PASS] Optimization trajectory completed.")


if __name__ == "__main__":
    main()
