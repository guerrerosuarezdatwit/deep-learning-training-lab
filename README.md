# Deep Learning Training & Evaluation Lab

A PyTorch research and engineering project for image classification, optimization geometry, model interpretability, and GPU performance. A compact convolutional neural network is trained from scratch on CIFAR-10, without pretrained weights or transfer learning.

The project combines reusable training and evaluation modules, controlled experiments, interactive scientific visualizations, and a local Streamlit research dashboard.

## Results at a glance

| Metric | Observed result |
|---|---:|
| Trainable parameters | 113,738 |
| Validation accuracy (selected checkpoint) | 81.10% |
| Held-out test accuracy | **80.45%** |
| Held-out test cross-entropy loss | 0.584294 |
| Correct test predictions | 8,045 / 10,000 |
| PCA trajectory explained variance (2 components) | 84.03% |
| Peak measured inference throughput | 297,518 images/s |
| AMP FP16 prediction agreement with FP32 | 99.96% |
| Core unit tests | 10/10 passed |

Performance measurements are specific to the experimental environment and exclude preprocessing and host-to-device transfer for the inference microbenchmark. See the [research report](docs/research_report.md) for methodology and limitations.

## Research capabilities

- Stratified training/validation split, training-only normalization, data augmentation and YAML-based experiment configuration.
- Reusable training and evaluation engines, epoch checkpoints, learning curves, confusion matrices and error analysis.
- Interactive 3D loss surfaces with filter-wise normalization, contours, comparative sensitivity analysis, PCA optimization trajectories and finite-difference curvature estimates.
- CNN architecture inspection, forward hooks, 672 spatial feature maps, 10,336 individual 3 × 3 kernel slices, Grad-CAM and 3D feature embeddings.
- CPU/CUDA benchmarks, automatic mixed precision, numerical agreement analysis, PyTorch profiling and training pipeline comparisons.
- Local inference application and integrated research dashboard for browsing generated artifacts.

## Model architecture

```text
RGB input          3 × 32 × 32
Conv2d + ReLU      32 × 32 × 32
MaxPool2d          32 × 16 × 16
Conv2d + ReLU      64 × 16 × 16
MaxPool2d          64 × 8 × 8
Conv2d + ReLU      128 × 8 × 8
MaxPool2d          128 × 4 × 4
Flatten            2,048
Linear             10 logits
```

Each convolution uses a 3 × 3 kernel with padding of one; pooling halves spatial resolution. The model produces logits for cross-entropy training. Softmax is used for probability-like scores during inference.

## Repository layout

```text
apps/             Streamlit inference studio and research dashboard
configs/          YAML training configurations
src/data/         Dataset splitting and preprocessing
src/models/       CNN architecture
src/engine/       Training, evaluation, landscape and inference modules
scripts/          Reproducible experiment entry points
tests/            Core unit tests
docs/             Research report and documentation
outputs/          Generated comparisons and figures (local)
experiments/      Generated runs, checkpoints and analysis artifacts (local)
data/             CIFAR-10 dataset (local)
```

## Setup

The original experiments used Windows, Python 3.12.10, an NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.12.1+cu130 and TorchVision 0.27.1+cu130 (CUDA 13.0 runtime).

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Use the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) to select a compatible build for other hardware. Several research scripts require CUDA; the CPU unit tests do not. `requirements-lock.txt` records the original environment and is not intended as a universal installation command.

Download the dataset locally before running experiments:

```powershell
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
```

## Reproduce a training run

```powershell
python -m scripts.train --config configs/adam_baseline.yaml --check-config
python -m scripts.train --config configs/adam_baseline.yaml
python -m scripts.train --config configs/sgd_momentum.yaml
python -m scripts.train --config configs/adam_extended.yaml
python -m scripts.compare_experiments
```

`--check-config` validates configuration only; it does not train. Each training run creates a separate timestamped experiment directory. The model is selected using minimum validation loss. Seeds are recorded, but strict deterministic execution was not enforced, so exact metrics may differ on repeated runs.

Set `$run` to the directory of the completed Adam Extended experiment you wish to inspect (replace the example name):

```powershell
$run = 'experiments/adam_extended_YYYYMMDD_HHMMSS_ffffff'
python -m scripts.evaluate --run-dir $run
python -m scripts.loss_landscape --run-dir $run --resolution 21 --span 0.3
python -m scripts.plot_contours --landscape-dir "$run/landscape/grid_21_span_0.3_seed_42"
python -m scripts.project_trajectory --run-dir $run --resolution 21
python -m scripts.explore_architecture --run-dir $run --sample-index 0
python -m scripts.explore_feature_maps --sample-dir "$run/architecture/sample_00000"
python -m scripts.explore_kernels --run-dir $run --sample-index 0
python -m scripts.explore_gradcam --run-dir $run --sample-index 0
python -m scripts.explore_feature_space --run-dir $run
```

For comparative landscapes, generate the same 21 × 21 grid and span for Adam Baseline and SGD Momentum, then run `python -m scripts.compare_landscapes` and `python -m scripts.analyze_geometry`.

For GPU analysis:

```powershell
python -m scripts.benchmark_inference --run-dir $run
python -m scripts.analyze_performance --run-dir $run
python -m scripts.compare_precision --run-dir $run
python -m scripts.profile_inference --run-dir $run
python -m scripts.benchmark_training --run-dir $run
```

Use the test set only after selecting and freezing a model on validation data:

```powershell
python -m scripts.final_evaluation --run-dir $run
```

## Launch the research dashboard

```powershell
python -m streamlit run apps/research_dashboard.py --server.address=localhost
```

The application is intended to run locally at `http://localhost:8501`. It discovers completed training runs and displays their available artifacts. Some pages require the corresponding analysis scripts to have been run first. For standalone inference:

```powershell
python -m streamlit run apps/inference_studio.py --server.address=localhost -- --run-dir $run
```

The classifier is restricted to the ten CIFAR-10 classes. High softmax scores do not establish correctness or out-of-distribution reliability. Webcam and external-image predictions should be interpreted accordingly.

## Scope and limitations

This is an educational research laboratory, not a state-of-the-art CIFAR-10 classifier or production service. The loss landscapes are sampled low-dimensional slices, PCA can distort parameter trajectories and embeddings, and Grad-CAM provides noncausal attribution. Performance results are hardware- and workload-dependent. Unit tests cover core modules; comprehensive dashboard integration testing is a separate task.

Potential extensions include UMAP, adversarial robustness, additional datasets and more extensive performance profiling.

## References

- Krizhevsky, A. (2009). [Learning Multiple Layers of Features from Tiny Images / CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- Li, H., et al. (2018). [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913).
- Selvaraju, R. R., et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/).
