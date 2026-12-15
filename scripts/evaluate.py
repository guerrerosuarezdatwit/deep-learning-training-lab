
from pathlib import Path
import argparse
import csv
import json

import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.data.cifar10 import build_dataloaders
from src.models.cnn import BaselineCNN
from src.engine.evaluator import collect_predictions


def save_figure(fig, path):
    """Save and close a Matplotlib figure."""

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(labels, predictions, classes, output_dir):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=range(len(classes))
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    ax.set_title("Baseline CNN — Validation Confusion Matrix")

    save_figure(fig, output_dir / "confusion_matrix.png")

    return matrix


def plot_class_accuracy(matrix, classes, output_dir):

    accuracy = matrix.diagonal() / matrix.sum(axis=1) * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(classes, accuracy)

    ax.bar_label(bars, fmt="%.1f%%", padding=3)

    ax.set_xlim(0, 110)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Per-Class Validation Accuracy")
    ax.invert_yaxis()

    save_figure(fig, output_dir / "per_class_accuracy.png")


def plot_confidence(results, output_dir):

    confidence = results["confidence"].numpy()
    correct = results["correct"].numpy()

    fig, ax = plt.subplots(figsize=(10, 5))

    bins = np.linspace(0, 1, 21)

    ax.hist(
        confidence[correct],
        bins=bins,
        alpha=0.65,
        label="Correct"
    )

    ax.hist(
        confidence[~correct],
        bins=bins,
        alpha=0.65,
        label="Incorrect"
    )

    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Number of Images")
    ax.set_title("Prediction Confidence Distribution")
    ax.legend()

    save_figure(fig, output_dir / "confidence_distribution.png")


def plot_predictions(results, classes, mean, std, output_dir):

    images = results["images"]
    labels = results["labels"]
    predictions = results["predictions"]
    confidence = results["confidence"]
    correct = results["correct"]

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    # Select high-confidence correct and incorrect predictions
    for mask, filename, title in [
        (
            correct,
            "correct_predictions.png",
            "High-Confidence Correct Predictions"
        ),
        (
            ~correct,
            "misclassified_images.png",
            "High-Confidence Incorrect Predictions"
        )
    ]:

        indices = torch.where(mask)[0]

        order = confidence[indices].argsort(
            descending=True
        )

        selected = indices[order[:12]]

        fig, axes = plt.subplots(
            3, 4, figsize=(12, 9)
        )

        for ax in axes.flat:
            ax.axis("off")

        for ax, index in zip(axes.flat, selected):

            index = index.item()

            # Reverse input normalization
            image = images[index] * std + mean
            image = image.clamp(0, 1)
            image = image.permute(1, 2, 0).numpy()

            actual = classes[labels[index].item()]
            predicted = classes[predictions[index].item()]
            score = confidence[index].item() * 100

            ax.imshow(image, interpolation="nearest")

            ax.set_title(
                f"True: {actual}\n"
                f"Pred: {predicted} ({score:.1f}%)",
                fontsize=10
            )

        fig.suptitle(title)

        save_figure(fig, output_dir / filename)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    output_dir = run_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", encoding="utf-8") as file:
        config = json.load(file)

    device = torch.device("cuda")

    # Reconstruct the original data pipeline
    _, val_loader, _ = build_dataloaders(
        batch_size=config["batch_size"],
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    dataset = val_loader.dataset.dataset
    classes = dataset.classes

    normalization = dataset.transform.transforms[-1]

    # Load the best trained checkpoint
    model = BaselineCNN().to(device)

    state_dict = torch.load(
        run_dir / "checkpoints" / "best_model.pt",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 006 - Classification & Error Analysis")
    print("=" * 70)

    results = collect_predictions(
        model,
        val_loader,
        device
    )

    labels = results["labels"].numpy()
    predictions = results["predictions"].numpy()

    accuracy = accuracy_score(labels, predictions)

    report = classification_report(
        labels,
        predictions,
        labels=range(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

    print("\nCLASSIFICATION REPORT")
    print("-" * 70)

    print(classification_report(
        labels,
        predictions,
        labels=range(len(classes)),
        target_names=classes,
        zero_division=0
    ))

    # Save evaluation metrics
    summary = {
        "split": "validation",
        "samples": len(labels),
        "accuracy": float(accuracy),
        "correct_predictions": int(results["correct"].sum()),
        "incorrect_predictions": int((~results["correct"]).sum()),
        "mean_confidence": float(results["confidence"].mean()),
        "classification_report": report
    }

    with open(
        output_dir / "evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    # Save individual predictions
    with open(
        output_dir / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "dataset_index",
            "ground_truth",
            "prediction",
            "confidence",
            "correct"
        ])

        for i in range(len(labels)):

            writer.writerow([
                val_loader.dataset.indices[i],
                classes[labels[i]],
                classes[predictions[i]],
                results["confidence"][i].item(),
                results["correct"][i].item()
            ])

    # Generate evaluation figures
    matrix = plot_confusion_matrix(
        labels, predictions, classes, output_dir
    )

    np.save(
        output_dir / "confusion_matrix.npy",
        matrix
    )

    plot_class_accuracy(matrix, classes, output_dir)
    plot_confidence(results, output_dir)

    plot_predictions(
        results,
        classes,
        normalization.mean,
        normalization.std,
        output_dir
    )

    assert len(labels) == 5000
    assert matrix.sum() == len(labels)

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Evaluation completed successfully.")


if __name__ == "__main__":
    main()
