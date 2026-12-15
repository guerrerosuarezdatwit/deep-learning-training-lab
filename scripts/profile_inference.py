import argparse
import json
from pathlib import Path
from contextlib import nullcontext

import torch

from torch.profiler import (
    profile,
    record_function,
    ProfilerActivity
)

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


WARMUP_ITERATIONS = 20
PROFILE_ITERATIONS = 20
BATCH_SIZE = 256


@torch.inference_mode()
def profile_model(model, images, mixed_precision, output_dir):

    name = "amp_fp16" if mixed_precision else "fp32"

    precision_context = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        )
        if mixed_precision
        else nullcontext()
    )

    with precision_context:

        # Warm up the model before collecting profiling data.
        for _ in range(WARMUP_ITERATIONS):
            model(images)

        torch.cuda.synchronize()

        with profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ],
            record_shapes=True,
            profile_memory=True
        ) as prof:

            for _ in range(PROFILE_ITERATIONS):

                with record_function("cnn_forward_pass"):
                    model(images)

            torch.cuda.synchronize()

    events = prof.key_averages()

    cuda_table = events.table(
        sort_by="self_cuda_time_total",
        row_limit=25
    )

    cpu_table = events.table(
        sort_by="self_cpu_time_total",
        row_limit=25
    )

    (output_dir / f"{name}_cuda_operations.txt").write_text(
        cuda_table,
        encoding="utf-8"
    )

    (output_dir / f"{name}_cpu_operations.txt").write_text(
        cpu_table,
        encoding="utf-8"
    )

    prof.export_chrome_trace(
        str(output_dir / f"{name}_trace.json")
    )

    print(f"\n{'=' * 75}")
    print(f"PRECISION: {name.upper()}")
    print(f"{'=' * 75}")

    print(cuda_table)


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

    device = torch.device("cuda")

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
        batch_size=BATCH_SIZE,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    images, _ = next(iter(val_loader))
    images = images.to(device)

    output_dir = run_dir / "performance" / "profiling"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 027 - CUDA Inference Profiling")
    print("=" * 75)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Profiled iterations: {PROFILE_ITERATIONS}")

    profile_model(
        model,
        images,
        mixed_precision=False,
        output_dir=output_dir
    )

    profile_model(
        model,
        images,
        mixed_precision=True,
        output_dir=output_dir
    )

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] CUDA profiling completed.")


if __name__ == "__main__":
    main()