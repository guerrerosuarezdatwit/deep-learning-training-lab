import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go

from sklearn.decomposition import PCA

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


@torch.inference_mode()
def extract_embeddings(model, loader, device):
    """Extract penultimate-layer features and predictions."""

    features = []
    labels = []
    predictions = []
    confidences = []

    captured = {}

    def hook(module, inputs, output):
        captured["embedding"] = output

    handle = model.classifier[0].register_forward_hook(hook)

    try:

        for images, targets in loader:

            images = images.to(device, non_blocking=True)

            logits = model(images)

            probabilities = torch.softmax(logits, dim=1)

            confidence, prediction = probabilities.max(dim=1)

            features.append(captured["embedding"].cpu())
            labels.append(targets.cpu())
            predictions.append(prediction.cpu())
            confidences.append(confidence.cpu())

    finally:
        handle.remove()

    return {
        "features": torch.cat(features).numpy(),
        "labels": torch.cat(labels).numpy(),
        "predictions": torch.cat(predictions).numpy(),
        "confidences": torch.cat(confidences).numpy()
    }


def plot_embeddings(coordinates, result, classes, output_path):
    """Create an interactive three-dimensional feature space."""

    labels = result["labels"]
    predictions = result["predictions"]
    confidences = result["confidences"]

    correct = labels == predictions

    colors = [
        "#38bdf8",
        "#f97316",
        "#a3e635",
        "#e879f9",
        "#eab308",
        "#ef4444",
        "#14b8a6",
        "#818cf8",
        "#f8fafc",
        "#a16207"
    ]

    fig = go.Figure()
    trace_status = []

    for class_index, class_name in enumerate(classes):

        for status in (True, False):

            mask = (
                (labels == class_index)
                & (correct == status)
            )

            indices = np.flatnonzero(mask)

            if len(indices) == 0:
                continue

            customdata = [
                [
                    int(i),
                    classes[labels[i]],
                    classes[predictions[i]],
                    float(confidences[i])
                ]
                for i in indices
            ]

            fig.add_trace(go.Scatter3d(
                x=coordinates[mask, 0],
                y=coordinates[mask, 1],
                z=coordinates[mask, 2],

                mode="markers",
                name=class_name,
                legendgroup=class_name,
                showlegend=status,

                marker=dict(
                    size=3 if status else 5,
                    color=colors[class_index],
                    symbol="circle" if status else "x",
                    opacity=0.75 if status else 1.0
                ),

                customdata=customdata,

                hovertemplate=(
                    "Sample: %{customdata[0]}<br>"
                    "Ground truth: %{customdata[1]}<br>"
                    "Prediction: %{customdata[2]}<br>"
                    "Confidence: %{customdata[3]:.2%}"
                    "<extra></extra>"
                )
            ))

            trace_status.append(status)

    fig.update_layout(
        title="CNN Feature Space — PCA 3D",
        template="plotly_dark",
        height=850,

        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3",
            aspectmode="data"
        ),

        legend=dict(
            title="Ground Truth Class",
            itemsizing="constant"
        ),

        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0,
                y=1.08,

                buttons=[
                    dict(
                        label="All Predictions",
                        method="update",
                        args=[{
                            "visible": [
                                True for _ in trace_status
                            ]
                        }]
                    ),

                    dict(
                        label="Correct Only",
                        method="update",
                        args=[{
                            "visible": [
                                status for status in trace_status
                            ]
                        }]
                    ),

                    dict(
                        label="Incorrect Only",
                        method="update",
                        args=[{
                            "visible": [
                                not status
                                for status in trace_status
                            ]
                        }]
                    )
                ]
            )
        ],

        margin=dict(l=0, r=20, t=100, b=0)
    )

    fig.write_html(str(output_path))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, required=True
    )

    args = parser.parse_args()
    run_dir = args.run_dir

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    summary = json.loads(
        (run_dir / "summary.json").read_text()
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = BaselineCNN().to(device)

    model.load_state_dict(
        torch.load(
            run_dir / "checkpoints" / "best_model.pt",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    _, val_loader, _ = build_dataloaders(
        batch_size=256,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    dataset = val_loader.dataset
    classes = dataset.dataset.classes

    print("Extracting validation feature embeddings...")

    result = extract_embeddings(
        model, val_loader, device
    )

    X = result["features"]

    assert X.shape == (len(dataset), 2048)
    assert np.isfinite(X).all()

    correct = result["labels"] == result["predictions"]

    accuracy = float(correct.mean() * 100)

    if not np.isclose(
        accuracy,
        summary["best_model_val_accuracy"],
        atol=0.05,
        rtol=0
    ):
        raise RuntimeError(
            "Feature extraction accuracy verification failed."
        )

    print(f"Feature matrix: {X.shape}")
    print(f"Validation accuracy: {accuracy:.2f}%")

    print("Computing PCA projection...")

    pca = PCA(
        n_components=3,
        svd_solver="randomized",
        random_state=42
    )

    coordinates = pca.fit_transform(X)

    output_dir = run_dir / "feature_space"
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "feature_embeddings.npz",
        features=X,
        coordinates=coordinates,
        labels=result["labels"],
        predictions=result["predictions"],
        confidences=result["confidences"],
        explained_variance=pca.explained_variance_ratio_,
        pca_components=pca.components_,
        pca_mean=pca.mean_
    )

    with open(
        output_dir / "feature_space.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "sample_index",
            "dataset_index",
            "pc1",
            "pc2",
            "pc3",
            "ground_truth",
            "prediction",
            "confidence",
            "correct"
        ])

        for i in range(len(X)):

            writer.writerow([
                i,
                dataset.indices[i],
                *coordinates[i],
                classes[result["labels"][i]],
                classes[result["predictions"][i]],
                result["confidences"][i],
                bool(correct[i])
            ])

    report = {
        "method": "PCA",
        "samples": len(X),
        "original_dimensions": X.shape[1],
        "projected_dimensions": 3,
        "target_layer": "classifier.0",
        "explained_variance": (
            pca.explained_variance_ratio_.tolist()
        ),
        "combined_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "validation_accuracy": accuracy,
        "correct_predictions": int(correct.sum()),
        "incorrect_predictions": int((~correct).sum())
    }

    (output_dir / "feature_space_summary.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    plot_embeddings(
        coordinates,
        result,
        classes,
        output_dir / "feature_space_explorer.html"
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 022 - 3D Feature Space Explorer")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Feature space exploration completed.")


if __name__ == "__main__":
    main()