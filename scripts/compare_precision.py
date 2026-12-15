import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


@torch.inference_mode()
def compare_precision(model, loader, device):

    fp32_outputs = []
    fp16_outputs = []
    targets = []

    # Compare both precision modes on identical inputs.
    for images, labels in loader:

        images = images.to(device)

        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):
            logits_fp32 = model(images)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            logits_fp16 = model(images)

        fp32_outputs.append(logits_fp32.float().cpu())
        fp16_outputs.append(logits_fp16.float().cpu())
        targets.append(labels.cpu())

    return (
        torch.cat(fp32_outputs),
        torch.cat(fp16_outputs),
        torch.cat(targets)
    )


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

    device = torch.device("cuda")

    config = json.loads(
        (run_dir / "config.json").read_text()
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

    classes = val_loader.dataset.dataset.classes

    fp32, fp16, labels = compare_precision(
        model, val_loader, device
    )

    if not (
        torch.isfinite(fp32).all()
        and torch.isfinite(fp16).all()
    ):
        raise RuntimeError("Non-finite logits detected.")

    # Evaluate both outputs in FP32.
    probs32 = torch.softmax(fp32, dim=1)
    probs16 = torch.softmax(fp16, dim=1)

    pred32 = fp32.argmax(dim=1)
    pred16 = fp16.argmax(dim=1)

    correct32 = pred32 == labels
    correct16 = pred16 == labels

    accuracy32 = float(correct32.double().mean() * 100)
    accuracy16 = float(correct16.double().mean() * 100)

    logit_error = (fp32 - fp16).abs()
    probability_error = (probs32 - probs16).abs()

    changed = pred32 != pred16

    report = {
        "samples": len(labels),
        "batch_size": 256,

        "fp32_accuracy": accuracy32,
        "fp16_accuracy": accuracy16,

        "accuracy_difference_pp": (
            accuracy16 - accuracy32
        ),

        "fp32_loss": float(
            F.cross_entropy(fp32, labels)
        ),

        "fp16_loss": float(
            F.cross_entropy(fp16, labels)
        ),

        "prediction_agreement_percent": float(
            (~changed).double().mean() * 100
        ),

        "changed_predictions": int(changed.sum()),

        "correct_to_incorrect": int(
            (correct32 & ~correct16).sum()
        ),

        "incorrect_to_correct": int(
            (~correct32 & correct16).sum()
        ),

        "mean_absolute_logit_error": float(
            logit_error.mean()
        ),

        "maximum_absolute_logit_error": float(
            logit_error.max()
        ),

        "mean_absolute_probability_error": float(
            probability_error.mean()
        ),

        "maximum_absolute_probability_error": float(
            probability_error.max()
        )
    }

    output_dir = run_dir / "performance"
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "precision_comparison.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    # Save samples whose predicted class changed.
    with open(
        output_dir / "precision_changed_predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "sample_index",
            "ground_truth",
            "fp32_prediction",
            "fp16_prediction",
            "fp32_confidence",
            "fp16_confidence"
        ])

        for i in torch.where(changed)[0].tolist():

            writer.writerow([
                i,
                classes[int(labels[i])],
                classes[int(pred32[i])],
                classes[int(pred16[i])],
                float(probs32[i].max()),
                float(probs16[i].max())
            ])

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 026 - Mixed Precision Analysis")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Precision comparison completed.")


if __name__ == "__main__":
    main()