import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(path):
    """Load inference benchmark measurements."""

    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    results = {}

    for row in rows:

        name = row["configuration"]

        memory = row["peak_allocated_memory_mib"]

        results.setdefault(name, []).append({
            "batch_size": int(row["batch_size"]),
            "latency": float(row["median_latency_ms"]),
            "p95_latency": float(row["p95_latency_ms"]),
            "throughput": float(row["throughput_images_sec"]),
            "memory": float(memory) if memory else None
        })

    for rows in results.values():
        rows.sort(key=lambda row: row["batch_size"])

    return results


def plot_metric(
    results,
    metric,
    title,
    ylabel,
    output_path,
    log_scale=False
):
    """Generate a performance scaling visualization."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, rows in results.items():

        valid = [
            row for row in rows
            if row[metric] is not None
        ]

        if not valid:
            continue

        ax.plot(
            [row["batch_size"] for row in valid],
            [row[metric] for row in valid],
            marker="o",
            linewidth=2,
            markersize=6,
            label=name
        )

    ax.set_title(title)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel(ylabel)

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 16, 64, 128, 256])
    ax.set_xticklabels([1, 16, 64, 128, 256])

    if log_scale:
        ax.set_yscale("log")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)

    plt.close(fig)


def calculate_speedup(results):
    """Calculate GPU throughput speedup relative to CPU."""

    cpu = {
        row["batch_size"]: row["throughput"]
        for row in results["CPU FP32"]
    }

    speedups = {}

    for name, rows in results.items():

        if name == "CPU FP32":
            continue

        speedups[name] = [
            {
                "batch_size": row["batch_size"],
                "speedup": (
                    row["throughput"]
                    / cpu[row["batch_size"]]
                )
            }
            for row in rows
        ]

    return speedups


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    performance_dir = args.run_dir / "performance"

    results = load_results(
        performance_dir / "inference_benchmark.csv"
    )

    output_dir = performance_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_metric(
        results,
        "latency",
        "Inference Latency Scaling",
        "Median Batch Latency (ms)",
        output_dir / "latency_scaling.png",
        log_scale=True
    )

    plot_metric(
        results,
        "p95_latency",
        "P95 Inference Latency",
        "P95 Batch Latency (ms)",
        output_dir / "p95_latency_scaling.png",
        log_scale=True
    )

    plot_metric(
        results,
        "throughput",
        "Inference Throughput Scaling",
        "Images per Second",
        output_dir / "throughput_scaling.png"
    )

    plot_metric(
        results,
        "memory",
        "CUDA Memory Scaling",
        "Peak Allocated Memory (MiB)",
        output_dir / "memory_scaling.png"
    )

    speedups = calculate_speedup(results)

    plot_metric(
        speedups,
        "speedup",
        "GPU Throughput Speedup Relative to CPU",
        "Speedup (x)",
        output_dir / "speedup_scaling.png"
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 025 - Performance Analysis")
    print("=" * 65)

    for name, rows in results.items():

        best = max(
            rows,
            key=lambda row: row["throughput"]
        )

        print(f"\n{name}")
        print(f"Optimal tested batch: {best['batch_size']}")
        print(
            f"Peak throughput: "
            f"{best['throughput']:,.2f} images/sec"
        )

    print("\nGPU SPEEDUP")

    for name, rows in speedups.items():

        for row in rows:

            print(
                f"{name:16} | "
                f"Batch: {row['batch_size']:3d} | "
                f"Speedup: {row['speedup']:.2f}x"
            )

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Performance analysis completed.")


if __name__ == "__main__":
    main()