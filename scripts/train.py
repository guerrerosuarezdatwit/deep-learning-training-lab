import argparse

from src.engine.experiment import (
    load_config,
    build_optimizer,
    build_scheduler
)

from pathlib import Path
from datetime import datetime
import csv
import json
import random
import time

import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

from src.data.cifar10 import build_dataloaders
from src.models import build_model
from src.engine.trainer import train_one_epoch, evaluate


ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    """Initialize random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_history(history, run_dir):
    """Generate training and validation curves."""

    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss curves
    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        marker="o",
        label="Training"
    )

    axes[0].plot(
        epochs,
        [row["val_loss"] for row in history],
        marker="o",
        label="Validation"
    )

    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Accuracy curves
    axes[1].plot(
        epochs,
        [row["train_accuracy"] for row in history],
        marker="o",
        label="Training"
    )

    axes[1].plot(
        epochs,
        [row["val_accuracy"] for row in history],
        marker="o",
        label="Validation"
    )

    axes[1].axhline(
        10,
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.suptitle(f"{run_dir.name.split('_')[0]} — CIFAR-10")
    fig.tight_layout()

    fig.savefig(
        run_dir / "training_curves.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Deep Learning Training Lab"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "adam_baseline.yaml"
    )

    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration without training."
    )

    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Train on CPU when CUDA is unavailable (slow)."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of epochs in the config."
    )

    args = parser.parse_args()

    CONFIG = load_config(args.config)

    if args.epochs is not None:
        CONFIG["epochs"] = args.epochs

    if args.check_config:
        print(json.dumps(CONFIG, indent=4))
        print("\n[PASS] Configuration validated.")
        return

    set_seed(CONFIG["seed"])

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError(
            "CUDA is not available (use --allow-cpu to force CPU)."
        )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Create a unique experiment directory
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_name = CONFIG["run_name"]

    run_dir = (
    ROOT / "experiments" / f"{run_name}_{timestamp}"
)

    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)

    # Load data
    train_loader, val_loader, _ = build_dataloaders(
        batch_size=CONFIG["batch_size"],
        seed=CONFIG["seed"],
        num_workers=CONFIG["num_workers"],
        augmentation=CONFIG["augmentation"]
    )

    # Initialize model, loss function and optimizer
    model = build_model(CONFIG["model"]).to(device)

    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=CONFIG.get("label_smoothing", 0.0)
    )

    # Validation loss is always plain cross-entropy so runs compare fairly.
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, CONFIG)

    scheduler = build_scheduler(
        optimizer, CONFIG, steps_per_epoch=len(train_loader)
    )

    scaler = (
        torch.amp.GradScaler("cuda")
        if CONFIG.get("amp", False) and device.type == "cuda"
        else None
    )

    # Record experiment configuration
    config = {
        **CONFIG,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda" else "cpu"
        ),
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset)
    }

    with open(
        run_dir / "config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=4)

    # Save the original, untrained model
    torch.save(
        model.state_dict(),
        checkpoint_dir / "epoch_000.pt"
    )

    history = []
    best_val_loss = float("inf")
    best_epoch = 0

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print(f"Model: {CONFIG['model']}")
    print("=" * 70)

    print(f"GPU: {config['gpu']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print(f"Batch size: {CONFIG['batch_size']}")
    print(f"Learning rate: {CONFIG['learning_rate']}")
    print(f"Run directory: {run_dir}\n")

    total_start = time.perf_counter()

    # Main training loop
    for epoch in range(1, CONFIG["epochs"] + 1):

        sync()
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scheduler=scheduler,
            scaler=scaler
        )

        val_metrics = evaluate(
            model,
            val_loader,
            eval_criterion,
            device
        )

        sync()

        elapsed = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_seconds": elapsed
        }

        history.append(row)

        # Save weights after every epoch
        torch.save(
            model.state_dict(),
            checkpoint_dir / f"epoch_{epoch:03d}.pt"
        )

        # Select the best model using validation loss
        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_model.pt"
            )

        # Persist metrics after every epoch
        with open(
            run_dir / "metrics.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(row.keys())
            )

            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Train Acc: {row['train_accuracy']:.2f}% | "
            f"Val Loss: {row['val_loss']:.4f} | "
            f"Val Acc: {row['val_accuracy']:.2f}% | "
            f"Time: {elapsed:.2f}s",
            flush=True
        )

    total_seconds = time.perf_counter() - total_start

    plot_history(history, run_dir)

    best_metrics = history[best_epoch - 1]

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_model_val_accuracy": best_metrics[
            "val_accuracy"
        ],
        "total_training_seconds": total_seconds
    }

    with open(
        run_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTRAINING SUMMARY")
    print("-" * 70)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(
        "Best model validation accuracy: "
        f"{summary['best_model_val_accuracy']:.2f}%"
    )
    print(f"Total training time: {total_seconds:.2f}s")
    print(f"Results saved to: {run_dir}")
    print("[DONE] Training completed successfully.")


if __name__ == "__main__":
    main()
