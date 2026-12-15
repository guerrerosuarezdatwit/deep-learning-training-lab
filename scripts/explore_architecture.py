import argparse
import json
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


def capture_activations(model, image):
    """Capture real intermediate tensors using forward hooks."""

    records = []
    activations = {}
    handles = []

    def record(name, layer_type, tensor, parameters):

        array = tensor.detach().cpu().numpy()[0].copy()

        activations[name] = array

        records.append({
            "name": name,
            "type": layer_type,
            "shape": list(array.shape),
            "parameters": parameters,
            "minimum": float(array.min()),
            "maximum": float(array.max()),
            "mean": float(array.mean()),
            "std": float(array.std())
        })

    def create_hook(name):

        def hook(module, inputs, output):

            parameters = sum(
                p.numel()
                for p in module.parameters(recurse=False)
                if p.requires_grad
            )

            record(
                name,
                type(module).__name__,
                output,
                parameters
            )

        return hook

    record("input", "Input", image, 0)

    for name, module in model.named_modules():

        if name and not list(module.children()):

            handles.append(
                module.register_forward_hook(
                    create_hook(name)
                )
            )

    try:

        with torch.inference_mode():
            logits = model(image)

    finally:

        for handle in handles:
            handle.remove()

    return logits, records, activations


def create_block(x, width, height, depth, color, hover):
    """Create a three-dimensional tensor block."""

    y = height / 2
    z = depth / 2

    return go.Mesh3d(
        x=[x, x+width, x+width, x,
           x, x+width, x+width, x],

        y=[-y, -y, y, y,
           -y, -y, y, y],

        z=[-z, -z, -z, -z,
           z, z, z, z],

        i=[0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3],
        j=[1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4],
        k=[2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7],

        color=color,
        opacity=0.85,
        flatshading=True,
        text=[hover] * 8,
        hoverinfo="text",
        showscale=False
    )


def plot_architecture(records, output_path):
    """Visualize tensor dimensions as interactive 3D blocks."""

    colors = {
        "Input": "#94a3b8",
        "Conv2d": "#38bdf8",
        "ReLU": "#a78bfa",
        "MaxPool2d": "#34d399",
        "Flatten": "#fbbf24",
        "Linear": "#f87171"
    }

    fig = go.Figure()

    position = 0
    previous = None

    for layer in records:

        shape = layer["shape"]
        layer_type = layer["type"]

        if len(shape) == 3:

            channels, height, width = shape

            block_width = 0.35 + 0.30 * np.log2(channels)
            block_height = max(0.7, height / 7)
            block_depth = max(0.7, width / 7)

        else:

            block_width = 0.65
            block_height = 0.7
            block_depth = 1 + 0.45 * np.log2(shape[0])

        shape_text = " × ".join(map(str, shape))

        hover = (
            f"{layer['name']}<br>"
            f"Type: {layer_type}<br>"
            f"Shape: {shape_text}<br>"
            f"Parameters: {layer['parameters']:,}<br>"
            f"Minimum: {layer['minimum']:.4f}<br>"
            f"Maximum: {layer['maximum']:.4f}<br>"
            f"Mean: {layer['mean']:.4f}<br>"
            f"Std: {layer['std']:.4f}"
        )

        if previous is not None:

            fig.add_trace(go.Scatter3d(
                x=[previous, position],
                y=[0, 0],
                z=[0, 0],
                mode="lines",
                line=dict(color="#64748b", width=4),
                hoverinfo="skip",
                showlegend=False
            ))

        fig.add_trace(create_block(
            position,
            block_width,
            block_height,
            block_depth,
            colors.get(layer_type, "#ffffff"),
            hover
        ))

        fig.add_trace(go.Scatter3d(
            x=[position + block_width / 2],
            y=[0],
            z=[block_depth / 2 + 0.6],
            mode="text",
            text=[f"{layer_type}<br>{shape_text}"],
            textfont=dict(size=11),
            hoverinfo="skip",
            showlegend=False
        ))

        previous = position + block_width
        position = previous + 0.9

    fig.update_layout(
        title="CNN Architecture Explorer",
        template="plotly_dark",
        height=850,
        showlegend=False,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="manual",
            aspectratio=dict(x=3.5, y=1, z=1),
            camera=dict(
                eye=dict(x=0.8, y=-2.2, z=0.9)
            )
        ),
        margin=dict(l=0, r=0, t=60, b=0)
    )

    fig.write_html(str(output_path))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--sample-index",
        type=int,
        default=0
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

    model.load_state_dict(torch.load(
        run_dir / "checkpoints" / "best_model.pt",
        map_location=device,
        weights_only=True
    ))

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

    image, label = dataset[args.sample_index]
    image = image.unsqueeze(0).to(device)

    classes = dataset.dataset.classes

    logits, records, activations = capture_activations(
        model, image
    )

    probabilities = torch.softmax(logits, dim=1)[0]
    prediction = int(probabilities.argmax().item())

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert sum(
        layer["parameters"] for layer in records
    ) == total_parameters

    output_dir = (
        run_dir / "architecture"
        / f"sample_{args.sample_index:05d}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "activations.npz",
        **activations
    )

    report = {
        "sample_index": args.sample_index,
        "ground_truth": classes[label],
        "prediction": classes[prediction],
        "confidence": float(probabilities[prediction]),
        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(classes)
        },
        "total_parameters": total_parameters,
        "layers": records
    }

    (output_dir / "architecture.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    plot_architecture(
        records,
        output_dir / "architecture_explorer.html"
    )

    print("=" * 70)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 018 - CNN Architecture Explorer")
    print("=" * 70)

    for layer in records:

        print(
            f"{layer['name']:20} | "
            f"{layer['type']:12} | "
            f"{str(layer['shape']):18} | "
            f"Params: {layer['parameters']:,}"
        )

    print(f"\nTotal parameters: {total_parameters:,}")
    print(f"Ground truth: {classes[label]}")
    print(f"Prediction: {classes[prediction]}")
    print(f"Confidence: {probabilities[prediction]:.2%}")
    print(f"Results saved to: {output_dir}")
    print("[PASS] Architecture exploration completed.")


if __name__ == "__main__":
    main()