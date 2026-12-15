import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()
    sample_dir = args.sample_dir

    report = json.loads(
        (sample_dir / "architecture.json").read_text()
    )

    with np.load(sample_dir / "activations.npz") as data:

        image = data["input"]

        layers = {
            name: data[name]
            for name in data.files
            if name != "input" and data[name].ndim == 3
        }

    # Restore the original CIFAR-10 RGB image.
    mean = np.array([
        0.4913508384,
        0.4820681520,
        0.4465497813
    ])[:, None, None]

    std = np.array([
        0.2471324133,
        0.2436211924,
        0.2617214190
    ])[:, None, None]

    rgb = np.clip(image * std + mean, 0, 1)
    rgb = np.round(rgb.transpose(1, 2, 0) * 255)
    rgb = rgb.astype(np.uint8)

    layer_types = {
        layer["name"]: layer["type"]
        for layer in report["layers"]
    }

    payload = {}

    for name, maps in layers.items():

        if maps.min() < 0:

            limit = max(float(np.abs(maps).max()), 1e-8)

            vmin = -limit
            vmax = limit
            colorscale = "RdBu"

        else:

            vmin = 0
            vmax = max(float(maps.max()), 1e-8)
            colorscale = "Viridis"

        payload[name] = {
            "type": layer_types[name],
            "shape": list(maps.shape),
            "maps": maps.tolist(),
            "vmin": vmin,
            "vmax": vmax,
            "colorscale": colorscale
        }

    first = next(iter(payload))
    initial = payload[first]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Original Input",
            "Feature Map Activation"
        ),
        horizontal_spacing=0.15
    )

    fig.add_trace(
        go.Image(z=rgb),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Heatmap(
            z=initial["maps"][0],
            zmin=initial["vmin"],
            zmax=initial["vmax"],
            colorscale=initial["colorscale"],
            zsmooth=False,
            colorbar=dict(title="Activation"),
            hovertemplate=(
                "X: %{x}<br>"
                "Y: %{y}<br>"
                "Activation: %{z:.6f}"
                "<extra></extra>"
            )
        ),
        row=1,
        col=2
    )

    fig.update_yaxes(
        autorange="reversed",
        scaleanchor="x2",
        scaleratio=1,
        row=1,
        col=2
    )

    fig.update_layout(
        title=(
            f"Feature Map Explorer | "
            f"True: {report['ground_truth']} | "
            f"Prediction: {report['prediction']} | "
            f"Confidence: {report['confidence']:.2%}"
        ),
        template="plotly_dark",
        height=650,
        margin=dict(l=50, r=100, t=100, b=50)
    )

    # Interactive layer and channel controls.
    javascript = """
    const layers = LAYER_DATA;
    const graph = document.getElementById('{plot_id}');

    document.body.style.background = '#121212';
    document.body.style.color = '#ffffff';
    document.body.style.fontFamily = 'Arial, sans-serif';

    const panel = document.createElement('div');

    panel.style.cssText =
        'padding:20px; display:flex; gap:20px;' +
        'align-items:center; flex-wrap:wrap;';

    panel.innerHTML = `
        <label>Layer:
            <select id="layer-select"></select>
        </label>

        <label>Channel:
            <select id="channel-select"></select>
        </label>

        <span id="tensor-info"></span>
    `;

    graph.parentNode.insertBefore(panel, graph);

    const layerSelect =
        document.getElementById('layer-select');

    const channelSelect =
        document.getElementById('channel-select');

    const tensorInfo =
        document.getElementById('tensor-info');

    for (const name of Object.keys(layers)) {

        layerSelect.add(
            new Option(
                name + ' — ' + layers[name].type,
                name
            )
        );
    }

    function updateMap() {

        const layer = layers[layerSelect.value];
        const channel = Number(channelSelect.value);

        const map = layer.maps[channel];
        const [channels, height, width] = layer.shape;

        Plotly.update(
            graph,
            {
                z: [map],
                zmin: layer.vmin,
                zmax: layer.vmax,
                colorscale: [layer.colorscale]
            },
            {
                'xaxis2.range': [-0.5, width - 0.5],
                'yaxis2.range': [height - 0.5, -0.5]
            },
            [1]
        );

        tensorInfo.textContent =
            'Tensor: ' + layer.shape.join(' × ') +
            ' | Channel: ' + (channel + 1) +
            '/' + channels;
    }

    function updateChannels() {

        const layer = layers[layerSelect.value];

        channelSelect.innerHTML = '';

        for (let i = 0; i < layer.shape[0]; i++) {
            channelSelect.add(new Option(i, i));
        }

        updateMap();
    }

    layerSelect.addEventListener(
        'change',
        updateChannels
    );

    channelSelect.addEventListener(
        'change',
        updateMap
    );

    updateChannels();
    """

    javascript = javascript.replace(
        "LAYER_DATA",
        json.dumps(payload)
    )

    output_path = sample_dir / "feature_map_explorer.html"

    fig.write_html(
        str(output_path),
        post_script=javascript
    )

    total_maps = sum(
        maps.shape[0] for maps in layers.values()
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 019 - Feature Map Explorer")
    print("=" * 65)

    for name, maps in layers.items():

        print(
            f"{name:15} | "
            f"{layer_types[name]:12} | "
            f"{maps.shape}"
        )

    print(f"\nSpatial layers: {len(layers)}")
    print(f"Available feature maps: {total_maps}")
    print(f"Ground truth: {report['ground_truth']}")
    print(f"Prediction: {report['prediction']}")
    print(f"Results saved to: {output_path}")
    print("[PASS] Feature map explorer generated.")


if __name__ == "__main__":
    main()