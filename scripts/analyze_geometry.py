import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
OUTPUT = ROOT / "outputs" / "landscape_comparisons"


def analyze_projection(path):
    """Measure PCA projection fidelity."""

    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True
    )

    loss_error = np.abs(
        data["actual_loss"] - data["projected_loss"]
    )

    accuracy_error = np.abs(
        data["actual_accuracy"] - data["projected_accuracy"]
    )

    return {
        "checkpoints": len(data),
        "mean_loss_error": float(loss_error.mean()),
        "max_loss_error": float(loss_error.max()),
        "mean_accuracy_error_pp": float(accuracy_error.mean()),
        "max_accuracy_error_pp": float(accuracy_error.max()),
        "worst_accuracy_epoch": int(
            data["epoch"][accuracy_error.argmax()]
        ),
        "mean_projection_residual": float(
            data["projection_residual"].mean()
        )
    }


def analyze_curvature(path):
    """Estimate the Hessian in landscape coordinates."""

    with np.load(path) as data:
        x = data["alphas"]
        y = data["betas"]
        L = data["losses"]

    j = len(x) // 2
    i = len(y) // 2

    dx = x[j + 1] - x[j]
    dy = y[i + 1] - y[i]

    center = L[i, j]

    hxx = (
        L[i, j + 1] - 2 * center + L[i, j - 1]
    ) / dx**2

    hyy = (
        L[i + 1, j] - 2 * center + L[i - 1, j]
    ) / dy**2

    hxy = (
        L[i + 1, j + 1]
        - L[i + 1, j - 1]
        - L[i - 1, j + 1]
        + L[i - 1, j - 1]
    ) / (4 * dx * dy)

    H = np.array([
        [hxx, hxy],
        [hxy, hyy]
    ])

    eigenvalues = np.linalg.eigvalsh(H)

    return {
        "center_loss": float(center),
        "hessian": H.tolist(),
        "min_eigenvalue": float(eigenvalues[0]),
        "max_eigenvalue": float(eigenvalues[1]),
        "hessian_trace": float(np.trace(H)),
        "anisotropy_ratio": (
            float(eigenvalues[1] / eigenvalues[0])
            if eigenvalues[0] > 0 else None
        )
    }


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    report = {
        "projection_fidelity": {},
        "local_curvature": {}
    }

    for path in EXPERIMENTS.glob("*/trajectory/trajectory.csv"):
        report["projection_fidelity"][path.parents[1].name] = (
            analyze_projection(path)
        )

    for path in EXPERIMENTS.glob(
        "*/landscape/grid_21_span_0.3_seed_42/landscape.npz"
    ):
        report["local_curvature"][path.parents[2].name] = (
            analyze_curvature(path)
        )

    output_path = OUTPUT / "geometry_analysis.json"

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("=" * 65)
    print("DEEP LEARNING TRAINING LAB")
    print("Experiment 017 - Geometry Analysis")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print(f"\nResults saved to: {output_path}")
    print("[PASS] Geometry analysis completed.")


if __name__ == "__main__":
    main()