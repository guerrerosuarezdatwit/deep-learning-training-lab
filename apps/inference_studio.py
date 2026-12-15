import argparse
import sys
from pathlib import Path
from io import BytesIO

import streamlit as st
import plotly.graph_objects as go

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.engine.inference import (
    load_inference_model,
    predict_image
)


@st.cache_resource
def get_engine(run_dir):
    """Keep the model loaded between UI interactions."""

    return load_inference_model(Path(run_dir))


def main(run_dir=None):

    if run_dir is None:

        st.set_page_config(
            page_title="CNN Inference Studio",
            page_icon="🔬",
            layout="wide"
        )

        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--run-dir",
            type=Path,
            required=True
        )

        args = parser.parse_args()
        run_dir = args.run_dir

    st.title("CNN Inference Studio")

    st.caption(
        "Deep Learning Training & Evaluation Lab"
    )

    engine = get_engine(
        str(Path(run_dir).resolve())
    )

    st.sidebar.header("Model Configuration")

    st.sidebar.write("Architecture: BaselineCNN")
    st.sidebar.write("Dataset: CIFAR-10")
    st.sidebar.write("Parameters: 113,738")
    st.sidebar.write(f"Device: {engine['device']}")

    st.sidebar.divider()

    source = st.sidebar.radio(
        "Image Source",
        [
            "Validation Dataset",
            "Upload Image",
            "Webcam"
        ]
    )

    image = None
    ground_truth = None

    if source == "Validation Dataset":

        dataset = engine["dataset"]

        index = st.sidebar.number_input(
            "Sample Index",
            min_value=0,
            max_value=len(dataset) - 1,
            value=0,
            step=1
        )

        original_index = dataset.indices[int(index)]

        image = Image.fromarray(
            dataset.dataset.data[original_index]
        )

        label = dataset.dataset.targets[original_index]

        ground_truth = engine["classes"][label]

    elif source == "Upload Image":

        uploaded = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded is not None:

            image = Image.open(
                BytesIO(uploaded.getvalue())
            )

    elif source == "Webcam":

        captured = st.camera_input(
            "Capture an image"
        )

        if captured is not None:

            image = Image.open(
                BytesIO(captured.getvalue())
            )

    if image is None:

        st.info("Select or capture an image.")
        st.stop()

    image = ImageOps.exif_transpose(image).convert("RGB")

    result = predict_image(image, engine)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Class",
        result["prediction"].title()
    )

    col2.metric(
        "Confidence",
        f"{result['confidence']:.2%}"
    )

    col3.metric(
        "Input Resolution",
        "32 × 32"
    )

    if ground_truth is not None:

        if result["prediction"] == ground_truth:
            st.success(f"Correct prediction: {ground_truth}")

        else:
            st.error(
                f"Incorrect prediction | "
                f"Ground truth: {ground_truth}"
            )

    else:

        st.warning(
            "This model is limited to the ten CIFAR-10 "
            "classes. Out-of-distribution images may "
            "produce unreliable predictions."
        )

    image_col, input_col, chart_col = st.columns(
        [1, 1, 2]
    )

    with image_col:

        st.subheader("Original Image")

        st.image(image, width=280)

    with input_col:

        st.subheader("CNN Input")

        preview = result["model_input"].resize(
            (256, 256),
            Image.Resampling.NEAREST
        )

        st.image(preview, width=280)

    with chart_col:

        st.subheader("Class Probabilities")

        ranked = sorted(
            result["probabilities"].items(),
            key=lambda item: item[1],
            reverse=True
        )

        names = [name for name, _ in ranked]
        values = [value * 100 for _, value in ranked]

        fig = go.Figure(go.Bar(
            x=values,
            y=names,
            orientation="h",
            text=[f"{value:.2f}%" for value in values],
            marker_color=[
                "#22c55e"
                if name == result["prediction"]
                else "#64748b"
                for name in names
            ]
        ))

        fig.update_layout(
            template="plotly_dark",
            height=420,
            xaxis=dict(
                title="Softmax probability (%)",
                range=[0, 100]
            ),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=10, t=20, b=20)
        )

        st.plotly_chart(fig)

    with st.expander("Raw Model Outputs"):

        for name, logit in zip(
            engine["classes"],
            result["logits"]
        ):

            st.write(
                f"{name}: {logit:.6f}"
            )


if __name__ == "__main__":
    main()