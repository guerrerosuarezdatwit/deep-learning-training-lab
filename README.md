# Deep Learning Training & Evaluation Lab

**[Open the interactive 3D lab →](https://guerrerosuarezdatwit.github.io/deep-learning-training-lab/)**

![Every feature map of the network lighting up for one image](docs/img/network.gif)

Two convolutional networks trained from scratch on CIFAR-10 (no pretrained weights), and a browser lab that lets you look inside them: every feature map of every layer lights up as the network runs on an image you pick, upload or draw. The networks run client-side with a small inference engine written for this project, verified against PyTorch.

| | Baseline CNN | Residual CNN |
|---|---:|---:|
| Test accuracy (10,000 held-out images) | 80.45% | **92.56%** |
| Parameters | 113,738 | 1,646,122 |
| Calibration error (ECE) | 0.036 | 0.088 |
| Recipe | Adam, constant LR, 30 epochs | SGD Nesterov, OneCycle, label smoothing, 30 epochs |
| Training time (RTX 4060 Laptop) | 8.9 min | 36 min |

The residual network makes 62% fewer test mistakes (744 vs. 1,955). Its higher calibration error is expected: label smoothing makes a network under-confident, which the lab's reliability diagram shows.

## What you can do in the lab

| View | What it shows |
|---|---|
| **Network** | Each layer as a stack of translucent slices, one per channel, showing its real activation map. Click a layer to fan its channels out, hover a slice to inspect it. Class activation maps show which pixels pushed the decision; click any class to see the evidence for it. Pick from 1,500 test images, upload a photo or paint one. |
| **Neurons** | The classic node-and-edge diagram, drawn from the real network: each node is one channel with its live feature map inside, edges show how strongly each filter carries this image's signal forward, and the last layer shows exact contributions for and against every class. Click a class to trace the channels behind it. |
| **Loss landscape** | Validation loss on the plane spanned by the two principal directions of the actual training trajectory (Li et al., 2018), with the optimizer's path from random weights to the selected checkpoint. Play it back epoch by epoch. |
| **Feature space** | 3D t-SNE of how each network represents 1,500 test images, morphing from initialization to the end of training. |
| **Results** | Learning curves, per-class accuracy, an interactive confusion matrix that shows the mixed-up images, and a reliability diagram. |

![Neurons view: every channel with its live feature map, tracing the evidence for a class](docs/img/neurons.png)

![Loss landscape with the training trajectory](docs/img/landscape.png)

## Baseline results in detail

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

Performance measurements are specific to the experimental environment and exclude preprocessing and host-to-device transfer for the inference microbenchmark. See the [research report](docs/research_report.md) for methodology and limitations.

## Research capabilities

- Stratified training/validation split, training-only normalization, data augmentation and YAML-based experiment configuration.
- Reusable training and evaluation engines, epoch checkpoints, learning curves, confusion matrices and error analysis.
- Interactive 3D loss surfaces with filter-wise normalization, contours, comparative sensitivity analysis, PCA optimization trajectories and finite-difference curvature estimates.
- CNN architecture inspection, forward hooks, feature maps, kernel slices, Grad-CAM and 3D feature embeddings.
- CPU/CUDA benchmarks, automatic mixed precision, numerical agreement analysis, PyTorch profiling and training pipeline comparisons.
- A browser lab (`web/`) and a local Streamlit research dashboard.

## Model architectures

```text
Baseline CNN                          Residual CNN (ResNet-9, half width)
RGB input          3 × 32 × 32        RGB input            3 × 32 × 32
Conv2d + ReLU      32 × 32 × 32       prep    Conv-BN-ReLU 32 × 32 × 32
MaxPool2d          32 × 16 × 16       layer1  Conv-BN-ReLU + MaxPool  64 × 16 × 16
Conv2d + ReLU      64 × 16 × 16       res1    2 × Conv-BN-ReLU + skip 64 × 16 × 16
MaxPool2d          64 × 8 × 8         layer2  Conv-BN-ReLU + MaxPool  128 × 8 × 8
Conv2d + ReLU      128 × 8 × 8        layer3  Conv-BN-ReLU + MaxPool  256 × 4 × 4
MaxPool2d          128 × 4 × 4        res3    2 × Conv-BN-ReLU + skip 256 × 4 × 4
Flatten            2,048              Global max pool      256
Linear             10 logits          Linear               10 logits (× 0.125)
```

All convolutions use 3 × 3 kernels with padding of one. Softmax is used for probability-like scores during inference.

## Repository layout

```text
apps/             Streamlit inference studio and research dashboard
configs/          YAML training configurations
src/data/         Dataset splitting and preprocessing
src/models/       BaselineCNN, ResidualCNN and the model registry
src/engine/       Training, evaluation, landscape and inference modules
scripts/          Reproducible experiment entry points (export_web.py builds the web lab)
web/              Interactive 3D lab (static site, deployed to GitHub Pages)
tests/            Unit tests, including PyTorch vs. web-engine equivalence
docs/             Research report and images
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

## Train the residual network

```powershell
python -m scripts.train --config configs/resnet_onecycle.yaml
```

`ResidualCNN` is a half-width ResNet-9 (the architecture family behind the DAWNBench CIFAR-10 speed records): batch normalization, two residual blocks, global max pooling, SGD with Nesterov momentum, a OneCycle learning-rate schedule, label smoothing, weight decay and mixed precision. It has 1.65M parameters and trains in a few minutes on an RTX 4060. `--allow-cpu` trains without CUDA (slowly) and `--epochs N` overrides the config.

## Build the 3D web lab

```powershell
$base   = 'experiments/adam_extended_YYYYMMDD_HHMMSS_ffffff'
$resnet = 'experiments/resnet_onecycle_YYYYMMDD_HHMMSS_ffffff'
python -m scripts.export_web --run-dir $base --id baseline --run-dir $resnet --id resnet
node web/tools/check_engine.mjs web/data
cd web; python -m http.server 8000   # open http://localhost:8000
```

`scripts/export_web.py` folds BatchNorm into the convolutions and writes each network as a small op list with float16 weights, plus everything the views need: test-set evaluation, a loss surface on the PCA plane of the real training trajectory, and 3D t-SNE embeddings at several epochs. The browser runs the networks with a dependency-free engine (`web/js/engine.js`); `check_engine.mjs` and `tests/test_web_export.py` verify it reproduces PyTorch's logits. Pushing `web/` to `main` deploys it to GitHub Pages through `.github/workflows/pages.yml`.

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
