
import numpy as np
import torch

from src.engine.trainer import evaluate


def create_direction(model, generator):
    """Generate a filter-normalized random direction."""

    direction = {}

    for name, parameter in model.named_parameters():

        weight = parameter.detach()

        if weight.ndim <= 1:
            direction[name] = torch.zeros_like(weight)
            continue

        noise = torch.randn(
            weight.shape,
            generator=generator,
            dtype=weight.dtype
        ).to(weight.device)

        weight_flat = weight.reshape(weight.shape[0], -1)
        noise_flat = noise.reshape(noise.shape[0], -1)

        weight_norm = weight_flat.norm(dim=1, keepdim=True)
        noise_norm = noise_flat.norm(dim=1, keepdim=True)

        normalized = (
            noise_flat
            / noise_norm.clamp_min(1e-12)
            * weight_norm
        )

        direction[name] = normalized.reshape_as(weight)

    return direction


@torch.no_grad()
def set_position(model, base, d1, d2, alpha, beta):
    """Set the model at a position in parameter space."""

    for name, parameter in model.named_parameters():

        parameter.copy_(
            base[name]
            + alpha * d1[name]
            + beta * d2[name]
        )


@torch.no_grad()
def compute_landscape(
    model,
    loader,
    criterion,
    device,
    resolution=11,
    span=1.0,
    seed=42
):
    """Evaluate a two-dimensional loss landscape."""

    if resolution < 3 or resolution % 2 == 0:
        raise ValueError("Resolution must be odd and >= 3.")

    model.eval()

    base = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    d1 = create_direction(model, generator)
    d2 = create_direction(model, generator)

    alphas = np.linspace(-span, span, resolution)
    betas = np.linspace(-span, span, resolution)

    losses = np.zeros((resolution, resolution))
    accuracies = np.zeros_like(losses)

    total = resolution ** 2
    completed = 0

    try:

        for i, beta in enumerate(betas):

            for j, alpha in enumerate(alphas):

                set_position(
                    model, base, d1, d2,
                    float(alpha), float(beta)
                )

                metrics = evaluate(
                    model, loader, criterion, device
                )

                losses[i, j] = metrics["loss"]
                accuracies[i, j] = metrics["accuracy"]

                completed += 1

                print(
                    f"[{completed:03d}/{total}] "
                    f"alpha={alpha:+.2f} | "
                    f"beta={beta:+.2f} | "
                    f"loss={metrics['loss']:.4f} | "
                    f"accuracy={metrics['accuracy']:.2f}%"
                )

    finally:

        for name, parameter in model.named_parameters():
            parameter.copy_(base[name])

    return {
        "alphas": alphas,
        "betas": betas,
        "losses": losses,
        "accuracies": accuracies,
        "direction_1": d1,
        "direction_2": d2
    }
