
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
OUTPUT_DIR = ROOT / "outputs" / "comparisons"


def load_experiments():
    """Discover completed training experiments."""

    experiments = []

    for run_dir in sorted(EXPERIMENTS_DIR.iterdir()):

        if not run_dir.is_dir():
            continue

        required_files = [
            "config.json",
            "metrics.csv",
            "summary.json"
        ]

        if not all(
            (run_dir / name).is_file()
            for name in required_files
        ):
            continue

        with open(run_dir / "config.json") as file:
            config = json.load(file)

        with open(run_dir / "summary.json") as file:
            summary = json.load(file)

        with open(run_dir / "metrics.csv", newline="") as file:
            metrics = [
                {key: float(value) for key, value in row.items()}
                for row in csv.DictReader(file)
            ]

        if len(metrics) != config["epochs"]:
            print(f"[SKIP] Incomplete run: {run_dir.name}")
            continue

        experiments.append({
            "name": run_dir.name,
            "config": config,
            "summary": summary,
            "metrics": metrics
        })

    return experiments


def save_comparison_table(experiments):
    """Export experiment-level statistics."""

    rows = []

    for experiment in experiments:

        config = experiment["config"]
        summary = experiment["summary"]
        metrics = experiment["metrics"]

        rows.append({
            "experiment": experiment["name"],
            "optimizer": config["optimizer"],
            "learning_rate": config["learning_rate"],
            "epochs": config["epochs"],
            "best_epoch": summary["best_epoch"],
            "best_val_loss": summary["best_val_loss"],
            "selected_model_accuracy":
                summary["best_model_val_accuracy"],
            "highest_val_accuracy":
                max(row["val_accuracy"] for row in metrics),
            "final_val_accuracy": metrics[-1]["val_accuracy"],
            "training_seconds":
                summary["total_training_seconds"]
        })

    path = OUTPUT_DIR / "experiment_summary.csv"

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(experiments, metric, title, ylabel):
    """Compare a metric across completed experiments."""

    fig, ax = plt.subplots(figsize=(12, 6))

    for experiment in experiments:

        metrics = experiment["metrics"]

        epochs = [row["epoch"] for row in metrics]
        values = [row[metric] for row in metrics]

        line, = ax.plot(
            epochs,
            values,
            linewidth=2,
            label=experiment["name"]
        )

        if metric.startswith("val_"):

            best_epoch = experiment["summary"]["best_epoch"]
            best_index = epochs.index(best_epoch)

            ax.scatter(
                best_epoch,
                values[best_index],
                color=line.get_color(),
                edgecolor="black",
                s=80,
                zorder=5
            )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{metric}_comparison.png",
        dpi=200
    )

    plt.close(fig)


def plot_training_time(experiments):
    """Compare observed training runtimes."""

    names = [exp["name"] for exp in experiments]

    times = [
        exp["summary"]["total_training_seconds"]
        for exp in experiments
    ]

    fig, ax = plt.subplots(figsize=(12, 5))

    bars = ax.barh(names, times)

    ax.bar_label(bars, fmt="%.2f s", padding=5)
    ax.set_xlim(0, max(times) * 1.2)
    ax.set_xlabel("Training time (seconds)")
    ax.set_title("Experiment Runtime Comparison")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "training_time_comparison.png",
        dpi=200
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = load_experiments()

    if not experiments:
        raise RuntimeError("No completed experiments found.")

    save_comparison_table(experiments)

    metrics = {
        "train_loss": ("Training Loss Comparison", "Loss"),
        "val_loss": ("Validation Loss Comparison", "Loss"),
        "train_accuracy": (
            "Training Accuracy Comparison", "Accuracy (%)"
        ),
        "val_accuracy": (
            "Validation Accuracy Comparison", "Accuracy (%)"
        )
    }

    for metric, (title, ylabel) in metrics.items():
        plot_comparison(experiments, metric, title, ylabel)

    plot_training_time(experiments)

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 010 - Experiment Comparison")
    print("=" * 70)

    for experiment in experiments:

        summary = experiment["summary"]

        print(
            f"{experiment['name']} | "
            f"Val Acc: "
            f"{summary['best_model_val_accuracy']:.2f}% | "
            f"Best Epoch: {summary['best_epoch']}"
        )

    print(f"\nCompleted experiments: {len(experiments)}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("[PASS] Experiment comparison completed.")


if __name__ == "__main__":
    main()
