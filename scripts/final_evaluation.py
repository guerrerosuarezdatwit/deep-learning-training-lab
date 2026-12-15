import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


@torch.inference_mode()
def evaluate_test_set(model, loader, device):
    """Evaluate a frozen model on the held-out test set."""

    model.eval()

    criterion = torch.nn.CrossEntropyLoss(
        reduction="sum"
    )

    predictions = []
    targets = []

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits detected.")

        total_loss += criterion(logits, labels).item()
        total_samples += labels.size(0)

        predictions.append(
            logits.argmax(dim=1).cpu()
        )

        targets.append(labels.cpu())

    predictions = torch.cat(predictions).numpy()
    targets = torch.cat(targets).numpy()

    return {
        "loss": total_loss / total_samples,
        "predictions": predictions,
        "targets": targets
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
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

    checkpoint = run_dir / "checkpoints" / "best_model.pt"

    checkpoint_hash = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    model = BaselineCNN().to(device)

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )
    )

    _, _, test_loader = build_dataloaders(
        batch_size=256,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    classes = test_loader.dataset.classes

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 032 - Final Test Set Evaluation")
    print("=" * 70)

    print(f"Selected epoch: {summary['best_epoch']}")
    print(f"Device: {device}")
    print(f"Test samples: {len(test_loader.dataset)}")

    assert len(test_loader.dataset) == 10000

    result = evaluate_test_set(
        model,
        test_loader,
        device
    )

    predictions = result["predictions"]
    targets = result["targets"]

    correct = int((predictions == targets).sum())
    accuracy = correct / len(targets) * 100

    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(len(classes)))
    )

    output_dir = run_dir / "final_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_summary = {
        "dataset_split": "test",
        "samples": len(targets),
        "checkpoint_epoch": summary["best_epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "validation_accuracy": (
            summary["best_model_val_accuracy"]
        ),
        "test_accuracy": accuracy,
        "test_loss": result["loss"],
        "correct_predictions": correct,
        "incorrect_predictions": len(targets) - correct,
        "validation_test_gap_pp": (
            summary["best_model_val_accuracy"] - accuracy
        ),
        "classification_report": report
    }

    (output_dir / "test_summary.json").write_text(
        json.dumps(final_summary, indent=4),
        encoding="utf-8"
    )

    np.save(
        output_dir / "confusion_matrix.npy",
        matrix
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    ax.set_title("Baseline CNN - Final Test Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output_dir / "test_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))

    recalls = [
        report[name]["recall"] * 100
        for name in classes
    ]

    bars = ax.bar(classes, recalls)

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall (%)")
    ax.set_title("Final Test Set - Per-Class Recall")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_dir / "test_per_class_accuracy.png",
        dpi=200
    )

    plt.close(fig)

    print("\nFINAL EVALUATION RESULTS")
    print("-" * 70)

    print(
        f"Validation accuracy: "
        f"{summary['best_model_val_accuracy']:.2f}%"
    )

    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Test loss: {result['loss']:.6f}")
    print(f"Correct predictions: {correct:,}")
    print(f"Incorrect predictions: {len(targets) - correct:,}")

    print(
        f"Validation-test gap: "
        f"{final_summary['validation_test_gap_pp']:+.2f} pp"
    )

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        targets,
        predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    ))

    print(f"Results saved to: {output_dir}")
    print("[PASS] Final test evaluation completed.")


if __name__ == "__main__":
    main()