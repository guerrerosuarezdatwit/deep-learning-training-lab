import torch
import torch.nn.functional as F


def compute_gradcam(
    logits,
    activations,
    target,
    retain_graph=False
):
    """Compute a class-specific Grad-CAM heatmap."""

    gradients = torch.autograd.grad(
        outputs=logits[0, target],
        inputs=activations,
        retain_graph=retain_graph
    )[0]

    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = torch.relu(
        (weights * activations).sum(
            dim=1,
            keepdim=True
        )
    )

    raw_cam = cam.detach().cpu().numpy()[0, 0]

    cam = cam.detach()

    maximum = cam.max()

    if maximum.item() > 1e-12:
        cam = cam / maximum
    else:
        cam = torch.zeros_like(cam)

    cam = F.interpolate(
        cam,
        size=(32, 32),
        mode="bilinear",
        align_corners=False
    )

    heatmap = cam.cpu().numpy()[0, 0]

    return raw_cam, heatmap