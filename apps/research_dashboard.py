import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from apps.inference_studio import main as inference_studio


EXPERIMENTS = ROOT / "experiments"
OUTPUTS = ROOT / "outputs"


st.set_page_config(
    page_title="Deep Learning Research Lab",
    page_icon="🔬",
    layout="wide"
)


def read_json(path):
    """Load a JSON experiment artifact."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def discover_experiments():
    """Discover completed training runs."""

    experiments = {}

    for path in sorted(EXPERIMENTS.iterdir()):

        if not path.is_dir():
            continue

        if not all(
            (path / filename).is_file()
            for filename in (
                "config.json",
                "summary.json",
                "metrics.csv"
            )
        ):
            continue

        experiments[path.name] = {
            "path": path,
            "config": read_json(path / "config.json"),
            "summary": read_json(path / "summary.json")
        }

    return experiments


def show_html(path):
    """Render a trusted local interactive visualization."""

    if not path.is_file():

        st.warning("Visualization is unavailable.")
        return

    if hasattr(st, "iframe"):

        st.iframe(
            path,
            height=950
        )

    else:

        from streamlit.components.v1 import html

        html(
            path.read_text(encoding="utf-8"),
            height=950,
            scrolling=True
        )


def show_artifact(path):
    """Display a saved research artifact."""

    if not path.is_file():

        st.warning("Artifact is unavailable.")
        return

    suffix = path.suffix.lower()

    if suffix == ".html":
        show_html(path)

    elif suffix == ".png":
        st.image(str(path))

    elif suffix == ".csv":
        st.dataframe(pd.read_csv(path))

    elif suffix == ".json":
        st.json(read_json(path))

    elif suffix == ".txt":
        st.code(path.read_text(encoding="utf-8"))


def artifact_browser(paths, label="Visualization"):
    """Select and display available experiment artifacts."""

    paths = sorted(
        {path for path in paths if path.is_file()}
    )

    if not paths:

        st.info(
            "No artifacts have been generated for this run."
        )

        return

    selected = st.selectbox(
        label,
        paths,
        format_func=lambda path: str(
            path.relative_to(ROOT)
        ).replace("\\", "/")
    )

    show_artifact(selected)


def overview(experiments, selected):
    """Display laboratory-level statistics."""

    summary = selected["summary"]
    config = selected["config"]

    st.header("Research Overview")

    columns = st.columns(4)

    columns[0].metric(
        "Validation Accuracy",
        f"{summary['best_model_val_accuracy']:.2f}%"
    )

    columns[1].metric(
        "Validation Loss",
        f"{summary['best_val_loss']:.4f}"
    )

    columns[2].metric(
        "Selected Epoch",
        summary["best_epoch"]
    )

    columns[3].metric(
        "Training Time",
        f"{summary['total_training_seconds']:.2f} s"
    )

    st.subheader("Experiment Registry")

    rows = []

    for name, experiment in experiments.items():

        cfg = experiment["config"]
        result = experiment["summary"]

        rows.append({
            "Experiment": cfg.get("run_name", name),
            "Optimizer": cfg["optimizer"],
            "Learning Rate": cfg["learning_rate"],
            "Epochs": cfg["epochs"],
            "Best Epoch": result["best_epoch"],
            "Validation Accuracy (%)": (
                result["best_model_val_accuracy"]
            ),
            "Validation Loss": result["best_val_loss"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True
    )

    with st.expander("Selected Experiment Configuration"):
        st.json(config)

    st.caption(
        "Checkpoints are selected by minimum validation loss."
    )


def training_evaluation(run_dir):

    st.header("Training & Evaluation")

    paths = [
        run_dir / "training_curves.png",
        run_dir / "metrics.csv",
        run_dir / "evaluation" / "evaluation_summary.json"
    ]

    paths += list(
        (run_dir / "evaluation").glob("*.png")
    )

    # Include held-out test evaluation artifacts.
    final_test_dir = run_dir / "final_test"

    paths += list(final_test_dir.glob("*.png"))
    paths += list(final_test_dir.glob("*.json"))

    paths += list(
        (OUTPUTS / "comparisons").glob("*.png")
    )

    paths += list(
        (OUTPUTS / "comparisons").glob("*.csv")
    )

    artifact_browser(paths)


def landscape_explorer(run_dir):

    st.header("Loss Landscape Explorer")

    paths = list(
        (run_dir / "landscape").rglob("*.html")
    )

    paths += list(
        (run_dir / "trajectory").glob("*.html")
    )

    paths += list(
        (OUTPUTS / "landscape_comparisons").glob("*.html")
    )

    paths += [
        OUTPUTS
        / "landscape_comparisons"
        / "geometry_analysis.json",

        OUTPUTS
        / "landscape_comparisons"
        / "landscape_statistics.csv"
    ]

    artifact_browser(paths)

    st.caption(
        "Loss landscapes represent sampled two-dimensional "
        "sections of the model parameter space."
    )


def architecture_explorer(run_dir):

    st.header("Architecture & Interpretability")

    architecture_dir = run_dir / "architecture"

    samples = sorted(
        path for path in architecture_dir.glob("sample_*")
        if path.is_dir()
    )

    if not samples:

        st.info(
            "No architecture samples are available."
        )

        return

    sample = st.selectbox(
        "Captured Sample",
        samples,
        format_func=lambda path: path.name
    )

    paths = list(sample.glob("*.html"))
    paths += list(sample.glob("*.png"))
    paths += list(sample.glob("*.json"))

    artifact_browser(
        paths,
        label="Interpretability Tool"
    )


def feature_space_explorer(run_dir):

    st.header("Feature Space Explorer")

    directory = run_dir / "feature_space"

    artifact_browser([
        directory / "feature_space_explorer.html",
        directory / "feature_space_summary.json"
    ])

    st.caption(
        "PCA projections do not preserve every dimension "
        "of the original feature embeddings."
    )


def performance_explorer(run_dir):

    st.header("GPU Performance Engineering")

    directory = run_dir / "performance"

    paths = list(directory.glob("*.json"))
    paths += list(directory.glob("*.csv"))
    paths += list(directory.rglob("*.png"))
    paths += list(directory.rglob("*.txt"))

    artifact_browser(
        paths,
        label="Performance Analysis"
    )

    st.caption(
        "Inference benchmarks exclude preprocessing "
        "and host-to-device transfers."
    )


def main():

    experiments = discover_experiments()

    if not experiments:

        st.error("No completed experiments found.")
        st.stop()

    names = list(experiments)

    default_run = min(
        names,
        key=lambda name: experiments[name]["summary"][
            "best_val_loss"
        ]
    )

    st.sidebar.title("Research Lab")

    selected_name = st.sidebar.selectbox(
        "Experiment",
        names,
        index=names.index(default_run)
    )

    selected = experiments[selected_name]
    run_dir = selected["path"]

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Training & Evaluation",
            "Loss Landscape",
            "Architecture & Interpretability",
            "Feature Space",
            "GPU Performance",
            "Inference Studio"
        ]
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Deep Learning Training & Evaluation Lab"
    )

    st.title("Deep Learning Research Lab")

    st.caption(
        "Computer Vision | Optimization | Interpretability "
        "| GPU Computing"
    )

    if page == "Overview":

        overview(experiments, selected)

    elif page == "Training & Evaluation":

        training_evaluation(run_dir)

    elif page == "Loss Landscape":

        landscape_explorer(run_dir)

    elif page == "Architecture & Interpretability":

        architecture_explorer(run_dir)

    elif page == "Feature Space":

        feature_space_explorer(run_dir)

    elif page == "GPU Performance":

        performance_explorer(run_dir)

    elif page == "Inference Studio":

        inference_studio(run_dir=run_dir)


if __name__ == "__main__":
    main()