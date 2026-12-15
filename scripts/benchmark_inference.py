import argparse
import csv
import json
import platform
import time

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


BATCH_SIZES = [1, 16, 64, 128, 256]

WARMUP_ITERATIONS = 10
BENCHMARK_ITERATIONS = 50


def synchronize(device):
    """Wait for pending GPU operations."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(model, images, device, mixed_precision):
    """Measure steady-state inference performance."""

    batch_size = images.shape[0]

    precision_context = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )
        if mixed_precision
        else nullcontext()
    )

    latencies = []
    peak_memory = None

    with precision_context:

        # Warm-up iterations.
        for _ in range(WARMUP_ITERATIONS):
            model(images)

        synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Measure individual batch latency.
        for _ in range(BENCHMARK_ITERATIONS):

            start = time.perf_counter()

            model(images)

            synchronize(device)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed * 1000)

        # Measure sustained throughput.
        synchronize(device)

        start = time.perf_counter()

        for _ in range(BENCHMARK_ITERATIONS):
            model(images)

        synchronize(device)

        total_time = time.perf_counter() - start

        if device.type == "cuda":

            peak_memory = (
                torch.cuda.max_memory_allocated(device)
                / 1024**2
            )

    latencies = np.asarray(latencies)

    return {
        "batch_size": batch_size,
        "mean_latency_ms": float(latencies.mean()),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "throughput_images_sec": (
            batch_size * BENCHMARK_ITERATIONS
            / total_time
        ),
        "peak_allocated_memory_mib": peak_memory
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    run_dir = args.run_dir

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    _, val_loader, _ = build_dataloaders(
        batch_size=256,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    # Reuse the same normalized images across benchmarks.
    reference_images, _ = next(iter(val_loader))

    checkpoint = torch.load(
        run_dir / "checkpoints" / "best_model.pt",
        map_location="cpu",
        weights_only=True
    )

    configurations = [
        ("CPU FP32", "cpu", False),
        ("CUDA FP32", "cuda", False),
        ("CUDA AMP FP16", "cuda", True)
    ]

    results = []

    print("=" * 75)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 024 - Inference Performance Benchmark")
    print("=" * 75)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CPU threads: {torch.get_num_threads()}")

    for name, device_name, mixed_precision in configurations:

        device = torch.device(device_name)

        model = BaselineCNN().to(device)
        model.load_state_dict(checkpoint)
        model.eval()

        print(f"\nCONFIGURATION: {name}")
        print("-" * 75)

        for batch_size in BATCH_SIZES:

            images = reference_images[:batch_size].to(device)

            metrics = benchmark(
                model,
                images,
                device,
                mixed_precision
            )

            row = {
                "configuration": name,
                "device": device_name,
                **metrics
            }

            results.append(row)

            memory = metrics["peak_allocated_memory_mib"]

            memory_text = (
                f"{memory:.2f} MiB"
                if memory is not None
                else "N/A"
            )

            print(
                f"Batch: {batch_size:3d} | "
                f"Median: {metrics['median_latency_ms']:8.3f} ms | "
                f"Throughput: "
                f"{metrics['throughput_images_sec']:10.2f} img/s | "
                f"Memory: {memory_text}"
            )

            del images

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_dir = run_dir / "performance"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "inference_benchmark.csv",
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

    report = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "gpu": torch.cuda.get_device_name(0),
            "pytorch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "cpu_threads": torch.get_num_threads()
        },
        "warmup_iterations": WARMUP_ITERATIONS,
        "benchmark_iterations": BENCHMARK_ITERATIONS,
        "input_resolution": [3, 32, 32],
        "includes_data_transfer": False,
        "includes_preprocessing": False,
        "results": results
    }

    (output_dir / "inference_benchmark.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(f"\nConfigurations evaluated: {len(results)}")
    print(f"Results saved to: {output_dir}")
    print("[PASS] Inference benchmark completed.")


if __name__ == "__main__":
    main()