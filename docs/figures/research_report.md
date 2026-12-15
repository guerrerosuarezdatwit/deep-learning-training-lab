# Training Dynamics, Loss Geometry, Interpretability, and GPU Performance of a Compact CNN

**Project:** Deep Learning Training & Evaluation Lab  
**Experimental period:** December 11–12, 2026  
**Dataset:** CIFAR-10

## Abstract

This study develops a reproducible experimental framework for training and investigating a compact convolutional neural network (CNN) on CIFAR-10. A 113,738-parameter model trained from scratch achieved 81.10% validation accuracy and 80.45% held-out test accuracy. Experiments investigated optimizer configurations, extended training, filter-normalized loss landscapes, projected optimization trajectories, class-specific attribution and GPU execution. In three sampled parameter-space planes, SGD with momentum exhibited the lowest mean loss increase and estimated local curvature, despite lower validation accuracy than the extended Adam run. A two-dimensional PCA projection explained 84.03% of the variance between 31 saved parameter states, but introduced substantial prediction distortion at initialization. At batch size 256, automatic mixed-precision inference achieved approximately 1.99× the throughput of the default FP32 CUDA configuration while preserving 99.96% prediction agreement on validation data. The results demonstrate the value of distinguishing predictive performance, geometry, numerical precision and computational efficiency rather than treating them as interchangeable measures.

## 1. Objectives and experimental design

The project investigates four questions: how training duration and optimizer configuration affect validation performance; how trained models respond to parameter perturbations; how internal representations and attribution can be inspected; and how hardware, batch size and precision influence computational performance. It also implements reusable research software and visualization tools.

### Data and environment

| Partition | Images | Purpose |
|---|---:|---|
| Training | 45,000 | Parameter optimization |
| Validation | 5,000 | Checkpoint selection and research analysis |
| Test | 10,000 | Final held-out evaluation |

The original training partition was divided using stratified sampling with seed 42, reserving 500 images from each class for validation. Channel normalization statistics were computed on training images only. Training used random crops with padding and horizontal flips; evaluation used deterministic tensor conversion and normalization. The test partition was not used for reported model selection.

Experiments ran on Windows using Python 3.12.10, PyTorch 2.12.1+cu130, TorchVision 0.27.1+cu130, and an NVIDIA GeForce RTX 4060 Laptop GPU. The model used three padded 3 × 3 convolutional layers (32, 64 and 128 output channels), ReLU activations, 2 × 2 max pooling, flattening and a ten-output linear classifier. The number of trainable parameters was 113,738. No pretrained weights were used.

## 2. Training and generalization

All four main runs used cross-entropy, batch size 64, augmentation, and seed 42. The lowest validation loss determined each selected checkpoint. The SGD run used momentum 0.9.

| Run | Learning rate | Epochs | Selected epoch | Selected val. accuracy | Min. val. loss | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Original Adam | 0.001 | 10 | 10 | 78.34% | 0.6450 | 236.63 |
| Adam Baseline | 0.001 | 10 | 10 | 77.52% | 0.6579 | 188.02 |
| SGD + momentum | 0.01 | 10 | 9 | 75.78% | 0.7001 | 183.62 |
| Adam Extended | 0.001 | 30 | 22 | 81.10% | 0.5698 | 535.31 |

The repeated ten-epoch Adam run differed by 0.82 percentage points, indicating similar but not identical outcomes. Strict deterministic execution was not enforced. The extended run reached its highest validation accuracy (81.70%) at epoch 26, whereas its lowest validation loss occurred at epoch 22. By epoch 30, training loss had decreased from 0.5450 to 0.5050 relative to epoch 22 while validation loss rose from 0.5698 to 0.6146. This is compatible with emerging overfitting, not definitive evidence of its onset. Training metrics were collected during updates on augmented inputs, so they are not a strictly matched estimate of the generalization gap.

### Held-out evaluation

The extended Adam checkpoint at epoch 22 was frozen for final evaluation.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 81.10% | 80.45% |
| Cross-entropy | 0.569789 | 0.584294 |
| Correct | 4,055 | 8,045 |
| Incorrect | 945 | 1,955 |

The validation–test accuracy gap was 0.65 percentage points. This supports generalization to the reserved CIFAR-10 test partition, not arbitrary external imagery. On the test set, ship recall was approximately 92%, whereas cat recall was approximately 63%; automobile had an F1 score of approximately 0.90. These class-specific metrics are rounded from the terminal classification report. The evaluation script records the checkpoint SHA-256 digest in its generated JSON to identify the evaluated weights.

## 3. Loss landscape and local geometry

Following the filter-wise normalization approach of Li et al. (2018), random directions were scaled to the norms of individual convolutional filters and linear weight rows; biases were held fixed. For a selected checkpoint θ*, validation cross-entropy was sampled as L(θ* + αd₁ + βd₂). The initial 11 × 11 grid used span ±1.0; the comparative 21 × 21 grids used span ±0.3 and seed 42. Each point evaluated all 5,000 validation images. Center losses agreed with the stored checkpoint loss within the 0.001 tolerance.

| Model | Center loss | Mean ΔLoss | Max ΔLoss | Estimated min. eigenvalue | Estimated max. eigenvalue | Trace | Anisotropy ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adam Baseline | 0.657895 | 0.572674 | 2.098007 | 8.8335 | 25.7883 | 34.6218 | 2.9194 |
| Adam Extended | 0.569789 | 0.762221 | 3.748105 | 10.8162 | 20.7632 | 31.5794 | 1.9196 |
| SGD + momentum | 0.700058 | 0.276492 | 1.291335 | 5.3261 | 9.2361 | 14.5622 | 1.7341 |

ΔLoss denotes the difference relative to the center loss of each model. The approximate 2 × 2 Hessian was calculated using centered finite differences with grid step 0.03. All estimated eigenvalues were positive in the sampled coordinates. The extended Adam model had the lowest unperturbed loss but the largest mean loss increase over the sampled grid. Its maximum local eigenvalue was lower than that of Adam Baseline, illustrating that local curvature and broader-region sensitivity need not rank models in the same order.

SGD exhibited the lowest sampled sensitivity. This result does not establish a general optimizer effect: learning rates and selected epochs differ, and only one direction pair per model was used for this comparison. Filter normalization depends on each model's weights; the coordinate systems are relative, not identical orthonormal parameter-space planes. The estimated eigenvalues are not the spectrum of the full model Hessian. Positive curvature alone does not establish stationarity or a local minimum. Parameter perturbation sensitivity is also distinct from robustness to adversarial input perturbations.

## 4. Optimization trajectory projection

The extended run retained 31 checkpoints (epochs 0–30), producing a matrix of 31 × 113,738 parameter values. PCA was fitted to the checkpoint states, and the projection plane was anchored at the epoch-22 checkpoint. Validation losses of original and reconstructed states were evaluated separately.

| Metric | Result |
|---|---:|
| PC1 explained variance | 71.92% |
| PC2 explained variance | 12.11% |
| Combined explained variance | 84.03% |
| Mean absolute loss error | 0.069757 |
| Maximum absolute loss error | 0.810358 |
| Mean absolute accuracy error | 2.5413 percentage points |
| Maximum absolute accuracy error | 40.12 percentage points (epoch 0) |

The projection is useful for observing the broad evolution of saved parameter states but does not preserve every prediction. The large initialization error shows why explained variance alone is insufficient to establish functional fidelity. Connecting checkpoints in a plot does not recover the exact path of the 21,120 batch updates. The surface is sampled and interpolated, whereas projected checkpoint losses were evaluated directly.

## 5. Internal representations and interpretability

Forward hooks captured actual intermediate tensors. The architecture explorer recorded shapes and activation statistics; the feature map explorer exposed 672 spatial maps across nine layers for a selected image. The kernel explorer exposed 224 convolutional filters containing 93,024 weights and 224 biases (10,336 individual 3 × 3 slices).

Grad-CAM was evaluated at the last post-ReLU spatial tensor, `features.7` (128 × 8 × 8). Validation sample 0, labeled bird, was predicted as deer (58.41% softmax score; bird 33.06%). The relevance maps showed prominent responses outside the apparent object, motivating a hypothesis of contextual shortcut learning. The maps have coarse native resolution and independent normalization; they do not demonstrate causality or establish reliance on background features without interventions.

The penultimate-layer feature matrix contained 5,000 × 2,048 values. Its three-dimensional PCA projection explained only 9.58% of the observed feature variance. Visible class overlap in this projection cannot be interpreted as proof of poor separation in the original representation. UMAP and quantitative neighborhood analysis remain potential extensions.

## 6. GPU performance and numerical accuracy

The inference microbenchmark used repeated batches already resident on the measured device, 10 warm-up iterations and 50 timed iterations per measurement mode. Latency measurements synchronized CUDA after each forward pass; throughput used a separate repeated-forward measurement. Data loading, preprocessing and host-to-device transfer were excluded.

| Batch | CPU FP32 (img/s) | CUDA default FP32 (img/s) | CUDA AMP FP16 (img/s) |
|---:|---:|---:|---:|
| 1 | 2,661.67 | 1,785.55 | 783.90 |
| 16 | 7,244.95 | 20,512.29 | 12,309.78 |
| 64 | 9,493.55 | 164,445.79 | 54,185.95 |
| 128 | 6,367.38 | 178,720.03 | 108,834.28 |
| 256 | 5,079.89 | 149,830.62 | 297,518.05 |

CPU median latency was lowest for batch size one (0.335 ms). At batch size 256, AMP reached 58.57× the same-batch CPU throughput and 1.99× default FP32 CUDA throughput. Peak PyTorch allocated CUDA memory decreased from 75.56 to 47.56 MiB (approximately 37%). These figures are not application-level throughput or total device VRAM consumption. The best CPU throughput across the tested batches was 9,493.55 images/s, giving a best-observed GPU-to-CPU throughput ratio of approximately 31.34×.

On the same 5,000 validation images, default FP32 accuracy was 81.10% and AMP accuracy was 81.08%. Only two predicted classes changed, yielding 99.96% agreement and a net reduction of one correct prediction. Mean absolute logit error was 0.002625. The profiler recorded 35.825 ms versus 17.461 ms total self CUDA time for default FP32 and AMP, respectively, across 20 profiled batches of 256 images. Kernel names indicated TF32 execution in some default FP32 convolutions; this is not a strict full-FP32 arithmetic reference. Profiling incurs overhead, and overlapping operator and kernel entries must not be summed indiscriminately.

### Training pipeline benchmark

Each configuration was tested twice for one training epoch, batch size 64, from identical initial weights. The second repetition reversed configuration order. Data loading, augmentation, transfers and parameter updates were included; validation was excluded. The epoch-level median results were:

| Configuration | Seconds | Images/s | Peak allocated MiB | Speedup |
|---|---:|---:|---:|---:|
| Default FP32, 0 workers | 13.94 | 3,229 | 47.92 | 1.00× |
| AMP, 0 workers | 18.53 | 2,430 | 35.96 | 0.75× |
| Default FP32, 2 workers | 16.92 | 2,667 | 47.92 | 0.82× |
| AMP, 2 workers | 18.28 | 2,478 | 35.96 | 0.76× |

The original training precision and worker configuration was fastest under these conditions. AMP reduced peak allocated memory by approximately 25% but increased training time. Potential explanations include conversion and scaling overhead and the small workload; worker startup costs on Windows may also contribute. These mechanisms were not isolated. Trials include worker startup, have no separate warm-up, and augmentations may differ across worker settings. Long-run performance with persistent workers was not tested.

## 7. Research software, reproducibility and limitations

The laboratory implements configuration-driven training, separate run artifacts, reusable evaluation and interpretability modules, and interactive Plotly and Streamlit tools. Ten CPU unit tests passed, covering parameter count, forward shape, probability normalization, backpropagation, Grad-CAM, filter normalization, and synthetic split integrity and reproducibility. The standalone inference application reproduced the known validation sample prediction; the integrated dashboard server started successfully. Comprehensive integrated UI testing, webcam and upload workflows were not established by the recorded evidence.

The study is exploratory. Optimizer comparisons confound optimizer and learning rate; more seeds and matched training budgets are needed for causal or statistical claims. Validation data was repeatedly inspected, and the held-out test result should be preserved rather than used to tune the model. Benchmark repeatability and hardware utilization require further controlled measurement. No claim is made about adversarial robustness, production readiness or state-of-the-art performance.

## 8. Conclusion

A small CNN trained from scratch achieved 80.45% held-out CIFAR-10 accuracy. The experiments identified meaningful distinctions between validation accuracy and loss-based selection, local and broader parameter sensitivity, PCA variance and functional fidelity, and inference and training performance. The resulting laboratory provides a foundation for future work on robust computer vision and efficient deep learning without treating the current exploratory results as universal conclusions.

## References

1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [CIFAR-10 dataset and technical report](https://www.cs.toronto.edu/~kriz/cifar.html).
2. Li, H., Xu, Z., Taylor, G., Studer, C., & Goldstein, T. (2018). *Visualizing the Loss Landscape of Neural Nets*. NeurIPS. [arXiv:1712.09913](https://arxiv.org/abs/1712.09913).
3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
4. PyTorch. [CUDA semantics and automatic mixed precision documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html).
