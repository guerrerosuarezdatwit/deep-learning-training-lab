import argparse
import csv
import json
import random
import time

from pathlib import Path
from statistics import median

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


CONFIGURATIONS = [
    ("FP32_workers_0", False, 0),
    ("AMP_workers_0", True, 0),
    ("FP32_workers_2", False, 2),
    ("AMP_workers_2", True, 2)
]

REPETITIONS = 2
BATCH_SIZE = 64


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def benchmark_training(
    dataset,
    checkpoint,
    mixed_precision,
    workers,
    seed,
    learning_rate
):

    set_seed(seed)

    device = torch.device("cuda")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed)
    )

    model = BaselineCNN().to(device)
    model.load_state_dict(checkpoint)
    model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=mixed_precision
    )

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device)

    samples = 0
    steps = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for images, labels in loader:

        images = images.to(
            device, non_blocking=True
        )

        labels = labels.to(
            device, non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=mixed_precision
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)

        total_loss += loss.detach() * batch_size

        total_correct += (
            outputs.detach().argmax(dim=1) == labels
        ).sum()

        samples += batch_size
        steps += 1

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    mean_loss = total_loss.item() / samples
    accuracy = total_correct.item() / samples * 100

    if not np.isfinite(mean_loss):
        raise RuntimeError("Non-finite training loss.")

    return {
        "samples": samples,
        "batch_steps": steps,
        "training_seconds": elapsed,
        "throughput_images_sec": samples / elapsed,
        "peak_memory_mib": peak_memory,
        "train_loss": mean_loss,
        "train_accuracy": accuracy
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

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    train_loader, _, _ = build_dataloaders(
        batch_size=BATCH_SIZE,
        seed=config["seed"],
        num_workers=0,
        augmentation=True
    )

    # Start every trial from the same initial weights.
    checkpoint = torch.load(
        run_dir / "checkpoints" / "epoch_000.pt",
        map_location="cpu",
        weights_only=True
    )

    results = []

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 028 - Training Pipeline Optimization")
    print("=" * 70)

    for trial in range(REPETITIONS):

        # Reverse execution order in the second repetition.
        configurations = (
            CONFIGURATIONS
            if trial % 2 == 0
            else CONFIGURATIONS[::-1]
        )

        for name, amp, workers in configurations:

            metrics = benchmark_training(
                dataset=train_loader.dataset,
                checkpoint=checkpoint,
                mixed_precision=amp,
                workers=workers,
                seed=config["seed"],
                learning_rate=config["learning_rate"]
            )

            row = {
                "configuration": name,
                "trial": trial + 1,
                "mixed_precision": amp,
                "num_workers": workers,
                "batch_size": BATCH_SIZE,
                **metrics
            }

            results.append(row)

            print(
                f"{name:20} | "
                f"Trial: {trial + 1} | "
                f"Time: {metrics['training_seconds']:.2f}s | "
                f"Throughput: "
                f"{metrics['throughput_images_sec']:.2f} img/s | "
                f"Memory: {metrics['peak_memory_mib']:.2f} MiB | "
                f"Loss: {metrics['train_loss']:.4f}"
            )

    output_dir = run_dir / "performance"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "training_benchmark.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    summaries = {}

    for name, _, _ in CONFIGURATIONS:

        rows = [
            row for row in results
            if row["configuration"] == name
        ]

        summaries[name] = {
            "median_training_seconds": median(
                row["training_seconds"] for row in rows
            ),
            "median_throughput": median(
                row["throughput_images_sec"] for row in rows
            ),
            "median_peak_memory_mib": median(
                row["peak_memory_mib"] for row in rows
            )
        }

    baseline = summaries["FP32_workers_0"][
        "median_training_seconds"
    ]

    for name, metrics in summaries.items():

        metrics["speedup"] = (
            baseline / metrics["median_training_seconds"]
        )

    report = {
        "repetitions": REPETITIONS,
        "epochs_per_trial": 1,
        "includes_data_loading": True,
        "includes_augmentation": True,
        "includes_data_transfer": True,
        "includes_validation": False,
        "results": summaries
    }

    (output_dir / "training_benchmark.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nTRAINING PERFORMANCE SUMMARY")
    print(json.dumps(summaries, indent=4))

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Training benchmark completed.")


if __name__ == "__main__":
    main()