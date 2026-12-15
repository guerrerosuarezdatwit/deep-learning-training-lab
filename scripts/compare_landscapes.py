
import csv
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
OUTPUT_DIR = ROOT / "outputs" / "landscape_comparisons"

GRID_NAME = "grid_21_span_0.3_seed_42"


def load_landscapes():
    """Discover comparable parameter-space landscapes."""

    landscapes = []

    for path in sorted(
        EXPERIMENTS_DIR.glob(
            f"*/landscape/{GRID_NAME}/landscape.npz"
        )
    ):

        run_dir = path.parents[2]

        config = json.loads(
            (run_dir / "config.json").read_text()
        )

        metadata = json.loads(
            (path.parent / "metadata.json").read_text()
        )

        with np.load(path) as data:

            alphas = data["alphas"]
            betas = data["betas"]
            losses = data["losses"]
            accuracies = data["accuracies"]

        cx = int(np.argmin(np.abs(alphas)))
        cy = int(np.argmin(np.abs(betas)))

        center_loss = float(losses[cy, cx])

        landscapes.append({
            "name": config.get("run_name", run_dir.name),
            "run_id": run_dir.name,
            "alphas": alphas,
            "betas": betas,
            "losses": losses,
            "accuracies": accuracies,
            "center_loss": center_loss,
            "center_accuracy": float(accuracies[cy, cx]),
            "delta_loss": losses - center_loss,
            "epoch": metadata["checkpoint_epoch"],
            "split_seed": config["seed"],
            "metadata": metadata
        })

    return landscapes


def validate_landscapes(landscapes):
    """Verify compatible experimental conditions."""

    reference = landscapes[0]

    for item in landscapes:

        for axis in ("alphas", "betas"):

            if not np.array_equal(
                item[axis], reference[axis]
            ):
                raise ValueError("Incompatible sampling grids.")

        if item["split_seed"] != reference["split_seed"]:
            raise ValueError("Different dataset split seeds.")

        for key in (
            "dataset_split",
            "validation_samples",
            "direction_seed",
            "perturb_biases"
        ):

            if (
                item["metadata"][key]
                != reference["metadata"][key]
            ):
                raise ValueError(
                    f"Incompatible landscape setting: {key}"
                )


def plot_landscapes(landscapes, relative=False):
    """Render surfaces using shared visual scales."""

    metric = "delta_loss" if relative else "losses"

    label = "Delta Loss" if relative else "Loss"

    zmin = min(
        item[metric].min() for item in landscapes
    )

    zmax = max(
        item[metric].max() for item in landscapes
    )

    fig = make_subplots(
        rows=1,
        cols=len(landscapes),
        specs=[
            [{"type": "surface"} for _ in landscapes]
        ],
        subplot_titles=[
            f"{item['name']} | Epoch {item['epoch']}"
            for item in landscapes
        ],
        horizontal_spacing=0.04
    )

    for col, item in enumerate(landscapes, start=1):

        fig.add_trace(
            go.Surface(
                x=item["alphas"],
                y=item["betas"],
                z=item[metric],
                customdata=item["accuracies"],
                coloraxis="coloraxis",
                hovertemplate=(
                    "Alpha: %{x:.3f}<br>"
                    "Beta: %{y:.3f}<br>"
                    + label + ": %{z:.6f}<br>"
                    "Accuracy: %{customdata:.2f}%"
                    "<extra></extra>"
                )
            ),
            row=1,
            col=col
        )

        fig.add_trace(
            go.Scatter3d(
                x=[0],
                y=[0],
                z=[
                    0 if relative
                    else item["center_loss"]
                ],
                mode="markers",
                name="Trained checkpoint",
                showlegend=(col == 1),
                marker=dict(
                    size=6,
                    color="red"
                )
            ),
            row=1,
            col=col
        )

    fig.update_scenes(
        xaxis=dict(title="Alpha"),
        yaxis=dict(title="Beta"),
        zaxis=dict(
            title=label,
            range=[float(zmin), float(zmax)]
        ),
        aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.8),
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.2)
        )
    )

    fig.update_layout(
        title=f"CNN Landscape Comparison — {label}",
        template="plotly_dark",
        height=650,
        coloraxis=dict(
            colorscale="Viridis",
            cmin=float(zmin),
            cmax=float(zmax),
            colorbar=dict(title=label)
        ),
        legend=dict(
            orientation="h",
            y=-0.05
        ),
        margin=dict(l=20, r=80, t=90, b=50)
    )

    filename = (
        "relative_loss_comparison.html"
        if relative
        else "absolute_loss_comparison.html"
    )

    fig.write_html(str(OUTPUT_DIR / filename))


def save_statistics(landscapes):
    """Export numerical landscape comparisons."""

    rows = []

    for item in landscapes:

        losses = item["losses"]
        delta = item["delta_loss"]

        iy, ix = np.unravel_index(
            np.argmin(losses), losses.shape
        )

        rows.append({
            "experiment": item["run_id"],
            "checkpoint_epoch": item["epoch"],
            "center_loss": item["center_loss"],
            "center_accuracy": item["center_accuracy"],
            "minimum_loss": float(losses.min()),
            "maximum_loss": float(losses.max()),
            "mean_loss": float(losses.mean()),
            "mean_delta_loss": float(delta.mean()),
            "max_delta_loss": float(delta.max()),
            "center_to_minimum_gap": float(-delta.min()),
            "minimum_alpha": float(item["alphas"][ix]),
            "minimum_beta": float(item["betas"][iy]),
            "maximum_accuracy": float(
                item["accuracies"].max()
            )
        })

    with open(
        OUTPUT_DIR / "landscape_statistics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    landscapes = load_landscapes()

    if len(landscapes) < 2:
        raise RuntimeError(
            "At least two landscapes are required."
        )

    validate_landscapes(landscapes)

    plot_landscapes(landscapes, relative=False)
    plot_landscapes(landscapes, relative=True)

    statistics = save_statistics(landscapes)

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 014 - Comparative Loss Landscapes")
    print("=" * 70)

    for row in statistics:

        print(f"\n{row['experiment']}")
        print(f"Center loss: {row['center_loss']:.6f}")
        print(f"Minimum loss: {row['minimum_loss']:.6f}")
        print(f"Maximum loss: {row['maximum_loss']:.6f}")
        print(f"Mean delta loss: {row['mean_delta_loss']:.6f}")
        print(f"Max delta loss: {row['max_delta_loss']:.6f}")
        print(f"Minimum alpha: {row['minimum_alpha']:+.3f}")
        print(f"Minimum beta: {row['minimum_beta']:+.3f}")

        print(
            "Center-to-minimum gap: "
            f"{row['center_to_minimum_gap']:.6f}"
        )

    print(f"\nCompared landscapes: {len(landscapes)}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("[PASS] Landscape comparison completed.")


if __name__ == "__main__":
    main()
