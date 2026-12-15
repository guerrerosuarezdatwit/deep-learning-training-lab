"""Export trained runs for the interactive 3D web lab (web/).

For every run directory this writes web/data/<run_id>/:

    model.json    Network as a small op list (BatchNorm folded into the
                  convolutions), tensor offsets, normalisation, metrics.
    weights.b64.txt  All tensors as little-endian float16, base64 encoded.
    eval.json     History, confusion matrix, per-class accuracy,
                  reliability diagram, predictions on the gallery.
    landscape.json  Loss surface on the plane spanned by the top-2 PCA
                  directions of the training trajectory, plus the
                  trajectory itself (Li et al., 2018).
    embedding.json  3D t-SNE of the penultimate features of the gallery
                  images at several epochs (chained initialisation so the
                  points move smoothly from epoch to epoch).

and a shared web/data/gallery.png + gallery.json with a stratified set
of test images used for every view, plus web/data/index.json.

The browser runs the network itself (web/js/engine.js); a few reference
inputs/logits are stored in web/data/<run_id>/check.json so that
`node web/tools/check_engine.mjs` can prove both implementations agree.

Usage:

    python -m scripts.export_web --run-dir experiments/adam_extended_... \
                                 --run-dir experiments/resnet_onecycle_...
"""

import argparse
import base64
import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from src.data.cifar10 import create_split, compute_channel_statistics
from src.models import build_model


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cifar-10-batches-py"

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_batch(name):
    with open(DATA_DIR / name, "rb") as file:
        batch = pickle.load(file, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(batch["labels"])


def load_cifar():
    """Return uint8 NHWC arrays for train and test plus the split."""

    parts = [load_batch(f"data_batch_{i}") for i in range(1, 6)]
    train_x = np.concatenate([p[0] for p in parts])
    train_y = np.concatenate([p[1] for p in parts])
    test_x, test_y = load_batch("test_batch")

    train_idx, val_idx = create_split(train_y.tolist(), seed=42)
    mean, std = compute_channel_statistics(train_x, train_idx)

    return {
        "train_x": train_x, "train_y": train_y,
        "test_x": test_x, "test_y": test_y,
        "val_idx": np.array(val_idx),
        "mean": np.array(mean, dtype=np.float32),
        "std": np.array(std, dtype=np.float32)
    }


def to_tensor(images, mean, std):
    x = images.astype(np.float32) / 255.0
    x = (x - mean) / std
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def gallery_indices(test_y, per_class, seed=7):
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(10):
        idx = np.flatnonzero(test_y == c)
        picks.append(rng.choice(idx, per_class, replace=False))
    order = np.stack(picks, axis=1).reshape(-1)  # interleave classes
    return order


# --------------------------------------------------------------------------
# Model -> op list
# --------------------------------------------------------------------------

class Packer:
    """Collect tensors into one float16 blob."""

    def __init__(self):
        self.chunks = []
        self.offset = 0
        self.tensors = []

    def add(self, array):
        array = np.ascontiguousarray(array, dtype=np.float16)
        entry = {"offset": self.offset, "shape": list(array.shape)}
        self.chunks.append(array.tobytes())
        self.offset += array.size
        self.tensors.append(entry)
        return len(self.tensors) - 1

    def blob(self):
        return b"".join(self.chunks)


def fold_conv(conv, bn=None):
    w = conv.weight.detach().double().numpy()
    b = (
        conv.bias.detach().double().numpy()
        if conv.bias is not None else np.zeros(w.shape[0])
    )
    if bn is not None:
        g = bn.weight.detach().double().numpy()
        beta = bn.bias.detach().double().numpy()
        mu = bn.running_mean.double().numpy()
        var = bn.running_var.double().numpy()
        s = g / np.sqrt(var + bn.eps)
        w = w * s[:, None, None, None]
        b = (b - mu) * s + beta
    return w, b


def conv_ops(seq, packer):
    """Translate an nn.Sequential of Conv/BN/ReLU/MaxPool into ops."""

    ops = []
    modules = list(seq)
    i = 0
    while i < len(modules):
        m = modules[i]
        if isinstance(m, nn.Conv2d):
            bn = None
            if i + 1 < len(modules) and isinstance(modules[i + 1], nn.BatchNorm2d):
                bn = modules[i + 1]
                i += 1
            w, b = fold_conv(m, bn)
            ops.append({
                "op": "conv", "w": packer.add(w), "b": packer.add(b),
                "cin": int(w.shape[1]), "cout": int(w.shape[0])
            })
        elif isinstance(m, nn.ReLU):
            ops.append({"op": "relu"})
        elif isinstance(m, nn.MaxPool2d):
            ops.append({"op": "maxpool"})
        elif isinstance(m, nn.Sequential):
            ops.extend(conv_ops(m, packer))
        else:
            raise TypeError(f"Unsupported module: {m}")
        i += 1
    return ops


def describe(model, name, packer):
    """Return (ops, taps, head) for the browser engine."""

    if name == "BaselineCNN":
        feats = list(model.features)
        ops, taps = [], []
        labels = [
            ("conv1", "Conv 3x3 + ReLU"), ("pool1", "MaxPool 2x2"),
            ("conv2", "Conv 3x3 + ReLU"), ("pool2", "MaxPool 2x2"),
            ("conv3", "Conv 3x3 + ReLU"), ("pool3", "MaxPool 2x2")
        ]
        groups = [feats[0:2], feats[2:3], feats[3:5], feats[5:6], feats[6:8], feats[8:9]]
        for (tap, label), group in zip(labels, groups):
            ops.extend(conv_ops(nn.Sequential(*group), packer))
            ops.append({"op": "tap", "name": tap})
            taps.append({"name": tap, "label": label})
        lin = model.classifier[1]
        head = {
            "type": "flatten_linear",
            "w": packer.add(lin.weight.detach().numpy()),
            "b": packer.add(lin.bias.detach().numpy()),
            "scale": 1.0
        }
        return ops, taps, head

    if name == "ResidualCNN":
        ops, taps = [], []
        labels = {
            "prep": "Conv-BN-ReLU", "layer1": "Conv-BN-ReLU + Pool",
            "res1": "Residual block", "layer2": "Conv-BN-ReLU + Pool",
            "layer3": "Conv-BN-ReLU + Pool", "res3": "Residual block"
        }
        for stage in model.STAGES:
            module = getattr(model, stage)
            if stage.startswith("res"):
                ops.append({"op": "push"})
                ops.extend(conv_ops(module.block, packer))
                ops.append({"op": "addpop"})
            else:
                ops.extend(conv_ops(module, packer))
            ops.append({"op": "tap", "name": stage})
            taps.append({"name": stage, "label": labels[stage]})
        head = {
            "type": "gmp_linear",
            "w": packer.add(model.fc.weight.detach().numpy()),
            "b": packer.add(model.fc.bias.detach().numpy()),
            "scale": float(model.scale)
        }
        return ops, taps, head

    raise ValueError(name)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

@torch.no_grad()
def predict(model, x, batch=500):
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def features_of(model, name, x, batch=500):
    """Representation used for the embedding.

    ResidualCNN: the 256-d pooled feature vector the classifier reads.
    BaselineCNN has no pooled/hidden layer (its classifier reads a 2,048-d
    spatial map whose neighbourhoods barely group by class), so its 10 class
    scores (logits) are used instead.
    """

    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            if name == "ResidualCNN":
                out.append(model.forward_features(xb)["embedding"])
            else:
                out.append(model(xb))
    return torch.cat(out).numpy()


def param_vector(state, names):
    return torch.cat([state[n].flatten().float() for n in names])


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def round_list(array, digits=4):
    return np.round(np.asarray(array, dtype=np.float64), digits).tolist()


# --------------------------------------------------------------------------
# Landscape along the PCA plane of the trajectory
# --------------------------------------------------------------------------

def landscape(model, run_dir, epochs, best_epoch, x, y, res, margin):
    ckpt = run_dir / "checkpoints"
    names = [n for n, _ in model.named_parameters()]
    final = load_state(ckpt / "best_model.pt")
    theta = param_vector(final, names)

    vectors = [
        param_vector(load_state(ckpt / f"epoch_{e:03d}.pt"), names) - theta
        for e in epochs
    ]
    diffs = torch.stack(vectors).double()
    # PCA without centering on the mean: directions from the optimum.
    _, s, vh = torch.linalg.svd(diffs, full_matrices=False)
    d1, d2 = vh[0], vh[1]
    explained = (s[:2] ** 2 / (s ** 2).sum()).tolist()
    coords = (diffs @ torch.stack([d1, d2]).T).numpy()

    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = (hi - lo)
    lo = lo - margin * span
    hi = hi + margin * span
    alphas = np.linspace(lo[0], hi[0], res)
    betas = np.linspace(lo[1], hi[1], res)

    criterion = nn.CrossEntropyLoss()
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    base_state = {k: v.clone() for k, v in final.items()}

    def evaluate_at(vector):
        offset = 0
        state = {k: v.clone() for k, v in base_state.items()}
        for n in names:
            count = state[n].numel()
            state[n] = vector[offset:offset + count].reshape_as(state[n]).float()
            offset += count
        model.load_state_dict(state)
        # BatchNorm nets are evaluated with batch statistics so that
        # points far from the optimum are not judged by its buffers.
        model.train(has_bn)
        with torch.no_grad():
            logits = model(x)
            loss = criterion(logits, y).item()
            acc = (logits.argmax(1) == y).float().mean().item() * 100
        return loss, acc

    theta64 = theta.double()
    loss_grid = np.zeros((res, res))
    acc_grid = np.zeros((res, res))
    start = time.time()
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            v = (theta64 + a * d1 + b * d2).float()
            loss_grid[i, j], acc_grid[i, j] = evaluate_at(v)
        print(f"    landscape row {i + 1}/{res} ({time.time() - start:.0f}s)", flush=True)

    traj = []
    for e, c in zip(epochs, coords):
        loss, acc = evaluate_at(param_vector(load_state(ckpt / f"epoch_{e:03d}.pt"), names))
        traj.append({"epoch": e, "a": float(c[0]), "b": float(c[1]), "loss": loss, "acc": acc})

    model.load_state_dict(final)
    model.eval()

    return {
        "alphas": round_list(alphas, 5), "betas": round_list(betas, 5),
        "loss": round_list(loss_grid), "acc": round_list(acc_grid, 2),
        "trajectory": traj, "best_epoch": best_epoch,
        "explained_variance": explained,
        "images": int(len(x)),
        "batch_norm_mode": "batch statistics" if has_bn else "n/a"
    }


# --------------------------------------------------------------------------
# Embedding through training
# --------------------------------------------------------------------------

def embeddings(model, name, run_dir, epochs, x, seed=0):
    ckpt = run_dir / "checkpoints"
    feats = {}
    for e in epochs:
        model.load_state_dict(load_state(ckpt / f"epoch_{e:03d}.pt"))
        feats[e] = features_of(model, name, x)
    model.load_state_dict(load_state(ckpt / "best_model.pt"))

    coords = {}
    init = "pca"
    for e in sorted(epochs, reverse=True):
        # Standard recipe: centre, reduce to 50 dims with PCA, then t-SNE.
        f = feats[e] - feats[e].mean(0)
        f = PCA(n_components=min(50, f.shape[1]), random_state=seed).fit_transform(f)
        tsne = TSNE(
            n_components=3, perplexity=30, init=init,
            random_state=seed, max_iter=1000
        )
        z = tsne.fit_transform(f)
        z = z - np.median(z, axis=0)
        z = np.clip(z / np.percentile(np.abs(z), 99), -1.15, 1.15)
        coords[e] = z
        # Warm start the previous (earlier) epoch from this layout, with the
        # small scale sklearn uses for its own PCA initialisation.
        init = z / z[:, 0].std() * 1e-4
        print(f"    t-SNE epoch {e} done", flush=True)
    return coords, feats


# --------------------------------------------------------------------------
# Main export per run
# --------------------------------------------------------------------------

def export_run(run_dir, out_root, data, gallery, args):
    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    name = config["model"]
    run_id = args.ids.get(str(run_dir), run_dir.name.rsplit("_", 3)[0])
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n== {run_id} ({name}) from {run_dir}")

    model = build_model(name)
    model.load_state_dict(load_state(run_dir / "checkpoints" / "best_model.pt"))
    model.eval()

    mean, std = data["mean"], data["std"]
    test_x = to_tensor(data["test_x"], mean, std)
    test_y = torch.from_numpy(data["test_y"])

    # ---- weights / ops
    packer = Packer()
    ops, taps, head = describe(model, name, packer)
    # Base64 text so every static host serves it (some refuse .bin).
    (out / "weights.b64.txt").write_text(base64.b64encode(packer.blob()).decode("ascii"))
    (out / "weights.bin").unlink(missing_ok=True)

    # ---- full test evaluation
    logits = predict(model, test_x)
    probs = torch.softmax(logits, 1)
    conf, pred = probs.max(1)
    correct = (pred == test_y)
    test_acc = correct.float().mean().item() * 100
    test_loss = nn.functional.cross_entropy(logits, test_y).item()
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(test_y.numpy(), pred.numpy()):
        cm[t, p] += 1

    bins = np.linspace(0, 1, 16)
    reliability, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        if n:
            acc_b = correct[mask].float().mean().item()
            conf_b = conf[mask].mean().item()
            ece += n / len(conf) * abs(acc_b - conf_b)
            reliability.append({"lo": lo, "hi": hi, "n": n, "acc": acc_b, "conf": conf_b})
    print(f"    test accuracy {test_acc:.2f}%  loss {test_loss:.4f}  ECE {ece:.4f}")

    # ---- gallery predictions
    g_logits = logits[gallery]
    g_probs = torch.softmax(g_logits, 1)

    # ---- history
    with open(run_dir / "metrics.csv", newline="", encoding="utf-8") as f:
        history = [
            {k: float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    epochs_trained = int(config["epochs"])
    best_epoch = int(summary["best_epoch"])

    # ---- engine reference values
    check_idx = gallery[:6]
    check = {
        "inputs": [round_list(test_x[i].numpy().reshape(-1), 6) for i in check_idx],
        "logits": [round_list(logits[i].numpy(), 6) for i in check_idx]
    }
    (out / "check.json").write_text(json.dumps(check))

    params = sum(p.numel() for p in model.parameters())
    pretty = {
        "BaselineCNN": "Baseline CNN",
        "ResidualCNN": "Residual CNN (ResNet-9, half width)"
    }[name]

    model_json = {
        "id": run_id, "name": pretty, "arch": name,
        "params": int(params), "classes": CLASSES,
        "mean": mean.tolist(), "std": std.tolist(),
        "ops": ops, "taps": taps, "head": head,
        "tensors": packer.tensors, "dtype": "float16"
    }
    (out / "model.json").write_text(json.dumps(model_json))

    eval_json = {
        "id": run_id, "name": pretty, "params": int(params),
        "config": {k: config[k] for k in config if k in (
            "epochs", "batch_size", "learning_rate", "optimizer", "momentum",
            "nesterov", "weight_decay", "scheduler", "label_smoothing",
            "augmentation", "amp", "gpu", "device"
        )},
        "best_epoch": best_epoch,
        "training_seconds": summary.get("total_training_seconds"),
        "history": history,
        "test": {"accuracy": test_acc, "loss": test_loss, "ece": ece, "n": len(test_y)},
        "confusion": cm.tolist(),
        "per_class": [float(cm[i, i] / cm[i].sum() * 100) for i in range(10)],
        "reliability": reliability,
        "gallery_pred": g_probs.argmax(1).tolist(),
        "gallery_conf": round_list(g_probs.max(1).values.numpy(), 4)
    }
    (out / "eval.json").write_text(json.dumps(eval_json))

    # ---- landscape
    if not args.skip_landscape:
        rng = np.random.default_rng(0)
        val_idx = rng.choice(data["val_idx"], args.landscape_images, replace=False)
        lx = to_tensor(data["train_x"][val_idx], mean, std)
        ly = torch.from_numpy(data["train_y"][val_idx])
        epochs = list(range(0, epochs_trained + 1))
        print(f"    landscape {args.landscape_res}x{args.landscape_res} on {len(lx)} validation images")
        land = landscape(model, run_dir, epochs, best_epoch, lx, ly,
                         args.landscape_res, args.landscape_margin)
        (out / "landscape.json").write_text(json.dumps(land))

    # ---- embedding
    if not args.skip_embedding:
        wanted = sorted({0, 1, 2, 4, epochs_trained // 2, best_epoch, epochs_trained})
        wanted = [e for e in wanted if e <= epochs_trained]
        gx = test_x[gallery[:args.embed_images]]
        gy = data["test_y"][gallery[:args.embed_images]]
        coords, feats = embeddings(model, name, run_dir, wanted, gx)
        frames = []
        for e in wanted:
            sil = float(silhouette_score(coords[e], gy))
            frames.append({"epoch": e, "silhouette": sil, "xyz": round_list(coords[e].reshape(-1), 3)})
        (out / "embedding.json").write_text(json.dumps({
            "n": int(len(gx)), "frames": frames,
            "feature_dim": int(feats[wanted[-1]].shape[1]),
            "source": "class scores (logits)" if name == "BaselineCNN" else "pooled feature vector"
        }))

    return {
        "id": run_id, "name": pretty, "arch": name, "params": int(params),
        "test_accuracy": test_acc, "test_loss": test_loss, "ece": ece,
        "epochs": epochs_trained, "best_epoch": best_epoch,
        "has_landscape": (out / "landscape.json").exists(),
        "has_embedding": (out / "embedding.json").exists()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--id", action="append", default=[],
                        help="Optional id per run (same order as --run-dir).")
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "data")
    parser.add_argument("--gallery-per-class", type=int, default=150)
    parser.add_argument("--embed-images", type=int, default=1500)
    parser.add_argument("--landscape-res", type=int, default=25)
    parser.add_argument("--landscape-images", type=int, default=2000)
    parser.add_argument("--landscape-margin", type=float, default=0.35)
    parser.add_argument("--skip-landscape", action="store_true")
    parser.add_argument("--skip-embedding", action="store_true")
    args = parser.parse_args()
    args.ids = {str(r): i for r, i in zip(args.run_dir, args.id)}

    torch.manual_seed(0)
    if torch.cuda.is_available():
        print("Note: export runs on CPU; it is fast enough for these models.")

    args.out.mkdir(parents=True, exist_ok=True)
    data = load_cifar()
    gallery = gallery_indices(data["test_y"], args.gallery_per_class)

    # Shared gallery atlas (40 images per row).
    cols = 40
    rows = int(np.ceil(len(gallery) / cols))
    atlas = np.zeros((rows * 32, cols * 32, 3), dtype=np.uint8)
    for k, idx in enumerate(gallery):
        r, c = divmod(k, cols)
        atlas[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] = data["test_x"][idx]
    Image.fromarray(atlas).save(args.out / "gallery.png")
    (args.out / "gallery.json").write_text(json.dumps({
        "cols": cols, "size": 32, "count": int(len(gallery)),
        "test_index": gallery.tolist(),
        "labels": data["test_y"][gallery].tolist()
    }))

    index_path = args.out / "index.json"
    runs = json.loads(index_path.read_text())["runs"] if index_path.exists() else []
    for run_dir in args.run_dir:
        info = export_run(run_dir, args.out, data, gallery, args)
        runs = [r for r in runs if r["id"] != info["id"]] + [info]
    runs.sort(key=lambda r: r["test_accuracy"])
    index_path.write_text(json.dumps({"classes": CLASSES, "runs": runs}, indent=2))
    print(f"\nWrote {index_path}")


if __name__ == "__main__":
    main()
