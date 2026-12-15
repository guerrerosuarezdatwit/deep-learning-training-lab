
import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--landscape-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    landscape_dir = args.landscape_dir

    with np.load(landscape_dir / "landscape.npz") as data:
        alphas = data["alphas"]
        betas = data["betas"]
        losses = data["losses"]
        accuracies = data["accuracies"]

    # Locate the original model.
    center_x = int(np.argmin(np.abs(alphas)))
    center_y = int(np.argmin(np.abs(betas)))

    center_loss = losses[center_y, center_x]
    center_accuracy = accuracies[center_y, center_x]

    # Locate the lowest sampled loss.
    min_y, min_x = np.unravel_index(
        np.argmin(losses),
        losses.shape
    )

    min_alpha = alphas[min_x]
    min_beta = betas[min_y]
    min_loss = losses[min_y, min_x]

    # Create synchronized scientific views.
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Validation Loss Landscape",
            "Validation Accuracy Landscape"
        ),
        horizontal_spacing=0.15
    )

    fig.add_trace(
        go.Contour(
            x=alphas,
            y=betas,
            z=losses,
            colorscale="Viridis",
            ncontours=25,
            colorbar=dict(
                title="Loss",
                x=0.43,
                len=0.75
            ),
            hovertemplate=(
                "Alpha: %{x:.3f}<br>"
                "Beta: %{y:.3f}<br>"
                "Loss: %{z:.6f}"
                "<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Contour(
            x=alphas,
            y=betas,
            z=accuracies,
            colorscale="Viridis",
            ncontours=25,
            colorbar=dict(
                title="Accuracy (%)",
                x=1.02,
                len=0.75
            ),
            hovertemplate=(
                "Alpha: %{x:.3f}<br>"
                "Beta: %{y:.3f}<br>"
                "Accuracy: %{z:.2f}%"
                "<extra></extra>"
            )
        ),
        row=1,
        col=2
    )

    # Mark the trained model on both maps.
    for col in (1, 2):

        fig.add_trace(
            go.Scatter(
                x=[0],
                y=[0],
                mode="markers",
                name="Trained model",
                showlegend=(col == 1),
                marker=dict(
                    color="red",
                    size=12,
                    symbol="diamond",
                    line=dict(color="white", width=1)
                )
            ),
            row=1,
            col=col
        )

    # Mark the minimum observed loss.
    fig.add_trace(
        go.Scatter(
            x=[min_alpha],
            y=[min_beta],
            mode="markers",
            name="Minimum sampled loss",
            marker=dict(
                color="cyan",
                size=17,
                symbol="circle-open",
                line=dict(width=2)
            )
        ),
        row=1,
        col=1
    )

    fig.update_xaxes(title_text="Alpha")
    fig.update_yaxes(title_text="Beta")

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1,
        row=1,
        col=1
    )

    fig.update_yaxes(
        scaleanchor="x2",
        scaleratio=1,
        row=1,
        col=2
    )

    fig.update_layout(
        title="CNN Parameter Space — Contour Explorer",
        template="plotly_dark",
        height=750,
        legend=dict(
            orientation="h",
            y=-0.18
        ),
        margin=dict(l=60, r=100, t=100, b=120)
    )

    output_path = landscape_dir / "contour_explorer.html"

    fig.write_html(str(output_path))

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 013 - Contour Explorer")
    print("=" * 65)

    print(f"Grid shape: {losses.shape}")
    print(f"Center loss: {center_loss:.6f}")
    print(f"Center accuracy: {center_accuracy:.2f}%")

    print("\nLANDSCAPE STATISTICS")
    print(f"Minimum sampled loss: {min_loss:.6f}")
    print(f"Maximum sampled loss: {losses.max():.6f}")
    print(f"Mean sampled loss: {losses.mean():.6f}")
    print(f"Minimum alpha: {min_alpha:+.3f}")
    print(f"Minimum beta: {min_beta:+.3f}")
    print(f"Center-to-minimum gap: {center_loss - min_loss:.6f}")
    print(f"Maximum sampled accuracy: {accuracies.max():.2f}%")

    print(f"\nResults saved to: {output_path}")
    print("[PASS] Contour explorer generated.")


if __name__ == "__main__":
    main()
