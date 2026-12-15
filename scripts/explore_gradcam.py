import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.engine.interpretability import compute_gradcam
from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, required=True
    )

    parser.add_argument(
        "--sample-index", type=int, default=0
    )

    args = parser.parse_args()
    run_dir = args.run_dir

    config = json.loads(
        (run_dir / "config.json").read_text()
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
        batch_size=64,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    dataset = val_loader.dataset

    if not 0 <= args.sample_index < len(dataset):
        raise ValueError("Invalid sample index.")

    classes = dataset.dataset.classes

    image, label = dataset[args.sample_index]
    label = int(label)

    image = image.unsqueeze(0).to(device)

    # Capture the final spatial activation tensor.
    captured = {}

    def forward_hook(module, inputs, output):
        captured["activations"] = output

    handle = model.features[7].register_forward_hook(
        forward_hook
    )

    try:

        with torch.enable_grad():

            logits = model(image)

            probabilities = torch.softmax(
                logits.detach(), dim=1
            )[0]

            prediction = int(
                probabilities.argmax().item()
            )

            activations = captured["activations"]

            predicted_raw, predicted_cam = compute_gradcam(
                logits,
                activations,
                prediction,
                retain_graph=True
            )

            true_raw, true_cam = compute_gradcam(
                logits,
                activations,
                label
            )

    finally:
        handle.remove()

    # Reverse dataset normalization.
    normalization = dataset.dataset.transform.transforms[-1]

    mean = np.asarray(
        normalization.mean
    )[:, None, None]

    std = np.asarray(
        normalization.std
    )[:, None, None]

    rgb = image.detach().cpu().numpy()[0]
    rgb = np.clip(rgb * std + mean, 0, 1)
    rgb = rgb.transpose(1, 2, 0)

    output_dir = (
        run_dir / "architecture"
        / f"sample_{args.sample_index:05d}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Visualize class-specific attribution.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5),
        layout="constrained"
    )

    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title(
        f"Original Image\nTrue: {classes[label]}"
    )

    targets = [
        (
            axes[1],
            predicted_cam,
            prediction,
            "Predicted Class"
        ),
        (
            axes[2],
            true_cam,
            label,
            "Ground Truth Class"
        )
    ]

    for ax, heatmap, target, title in targets:

        ax.imshow(rgb, interpolation="nearest")

        overlay = ax.imshow(
            heatmap,
            cmap="inferno",
            vmin=0,
            vmax=1,
            alpha=0.65 * heatmap,
            interpolation="bilinear"
        )

        ax.set_title(
            f"{title}: {classes[target]}\n"
            f"Probability: {probabilities[target]:.2%}"
        )

    for ax in axes:
        ax.axis("off")

    fig.colorbar(
        overlay,
        ax=axes[1:],
        shrink=0.75,
        label="Normalized class relevance"
    )

    fig.suptitle(
        "Baseline CNN - Grad-CAM Analysis",
        fontsize=16
    )

    fig.savefig(
        output_dir / "gradcam_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Store numerical maps for future analysis.
    np.savez_compressed(
        output_dir / "gradcam.npz",
        predicted_raw=predicted_raw,
        predicted_heatmap=predicted_cam,
        ground_truth_raw=true_raw,
        ground_truth_heatmap=true_cam
    )

    report = {
        "sample_index": args.sample_index,
        "target_layer": "features.7",
        "activation_shape": list(activations.shape),
        "ground_truth": classes[label],
        "prediction": classes[prediction],
        "prediction_confidence": float(
            probabilities[prediction]
        ),
        "ground_truth_probability": float(
            probabilities[label]
        ),
        "correct": prediction == label,
        "predicted_raw_max": float(predicted_raw.max()),
        "ground_truth_raw_max": float(true_raw.max())
    }

    (output_dir / "gradcam_summary.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 021 - Grad-CAM Analysis")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print(f"\nResults saved to: {output_dir}")
    print("[PASS] Grad-CAM analysis completed.")


if __name__ == "__main__":
    main()