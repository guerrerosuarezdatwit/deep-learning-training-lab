import argparse
import json
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go

from torch import nn
from plotly.subplots import make_subplots

from src.models.cnn import BaselineCNN


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir", type=Path, required=True
    )

    parser.add_argument(
        "--sample-index", type=int, default=0
    )

    args = parser.parse_args()

    model = BaselineCNN()

    model.load_state_dict(
        torch.load(
            args.run_dir / "checkpoints" / "best_model.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    sample_dir = (
        args.run_dir / "architecture"
        / f"sample_{args.sample_index:05d}"
    )

    payload = {}

    with np.load(sample_dir / "activations.npz") as data:

        for name, module in model.named_modules():

            if not isinstance(module, nn.Conv2d):
                continue

            weights = module.weight.detach().numpy()
            maps = data[name]

            assert weights.shape[0] == maps.shape[0]

            payload[name] = {
                "weights": weights.tolist(),
                "activations": maps.tolist(),
                "shape": list(weights.shape),
                "weight_limit": max(
                    float(np.abs(weights).max()), 1e-8
                ),
                "activation_limit": max(
                    float(np.abs(maps).max()), 1e-8
                )
            }

    first = next(iter(payload.values()))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Learned Kernel Weights",
            "Output Feature Map"
        ),
        horizontal_spacing=0.22
    )

    fig.add_trace(
        go.Heatmap(
            z=first["weights"][0][0],
            colorscale="RdBu",
            zmin=-first["weight_limit"],
            zmax=first["weight_limit"],
            texttemplate="%{z:.3f}",
            colorbar=dict(
                title="Weight",
                x=0.43,
                len=0.8
            )
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Heatmap(
            z=first["activations"][0],
            colorscale="RdBu",
            zmin=-first["activation_limit"],
            zmax=first["activation_limit"],
            zsmooth=False,
            colorbar=dict(
                title="Activation",
                x=1.02,
                len=0.8
            )
        ),
        row=1,
        col=2
    )

    for col, axis in [(1, "x"), (2, "x2")]:

        fig.update_yaxes(
            autorange="reversed",
            scaleanchor=axis,
            scaleratio=1,
            constrain="domain",
            row=1,
            col=col
        )

        fig.update_xaxes(
            constrain="domain",
            row=1,
            col=col
        )

    fig.update_layout(
        title="CNN Convolutional Kernel Explorer",
        template="plotly_dark",
        height=600,
        width=1100,
        margin=dict(l=60, r=100, t=90, b=60)
    )

    javascript = """
    const layers = LAYER_DATA;
    const graph = document.getElementById('{plot_id}');

    document.body.style.background = '#121212';
    document.body.style.color = '#ffffff';
    document.body.style.fontFamily = 'Arial, sans-serif';

    graph.style.margin = 'auto';

    const panel = document.createElement('div');

    panel.style.cssText =
        'padding:20px; display:flex; gap:20px;' +
        'justify-content:center; align-items:center;';

    panel.innerHTML = `
        <label>Layer:
            <select id="layer"></select>
        </label>

        <label>Output filter:
            <select id="filter"></select>
        </label>

        <label>Input channel:
            <select id="channel"></select>
        </label>

        <span id="info"></span>
    `;

    graph.parentNode.insertBefore(panel, graph);

    const layerSelect = document.getElementById('layer');
    const filterSelect = document.getElementById('filter');
    const channelSelect = document.getElementById('channel');

    for (const name of Object.keys(layers)) {
        layerSelect.add(new Option(name, name));
    }

    function populate(select, count) {

        select.innerHTML = '';

        for (let i = 0; i < count; i++) {
            select.add(new Option(i, i));
        }
    }

    function update() {

        const layer = layers[layerSelect.value];
        const filter = Number(filterSelect.value);
        const channel = Number(channelSelect.value);

        const kernel = layer.weights[filter][channel];
        const activation = layer.activations[filter];

        const height = activation.length;
        const width = activation[0].length;

        Plotly.restyle(graph, {
            z: [kernel],
            zmin: -layer.weight_limit,
            zmax: layer.weight_limit
        }, [0]);

        Plotly.update(graph, {
            z: [activation],
            zmin: -layer.activation_limit,
            zmax: layer.activation_limit
        }, {
            'xaxis2.range': [-0.5, width - 0.5],
            'yaxis2.range': [height - 0.5, -0.5]
        }, [1]);

        document.getElementById('info').textContent =
            'Weight tensor: ' + layer.shape.join(' × ');
    }

    function updateLayer() {

        const layer = layers[layerSelect.value];

        populate(filterSelect, layer.shape[0]);
        populate(channelSelect, layer.shape[1]);

        update();
    }

    layerSelect.addEventListener('change', updateLayer);
    filterSelect.addEventListener('change', update);
    channelSelect.addEventListener('change', update);

    updateLayer();
    """

    javascript = javascript.replace(
        "LAYER_DATA",
        json.dumps(payload)
    )

    output_path = sample_dir / "kernel_explorer.html"

    fig.write_html(
        str(output_path),
        post_script=javascript
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 020 - Convolutional Kernel Explorer")
    print("=" * 65)

    total_filters = 0
    total_weights = 0

    for name, layer in payload.items():

        shape = layer["shape"]

        total_filters += shape[0]
        total_weights += int(np.prod(shape))

        print(f"{name:15} | Weight tensor: {shape}")

    print(f"\nTotal filters: {total_filters}")
    print(f"Total convolutional weights: {total_weights:,}")
    print(f"Results saved to: {output_path}")
    print("[PASS] Kernel explorer generated.")


if __name__ == "__main__":
    main()