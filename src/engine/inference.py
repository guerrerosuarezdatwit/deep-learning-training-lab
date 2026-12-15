import json

import torch

from PIL import Image, ImageOps

from src.models.cnn import BaselineCNN
from src.data.cifar10 import build_dataloaders


def load_inference_model(run_dir):
    """Load a trained model and its preprocessing pipeline."""

    config = json.loads(
        (run_dir / "config.json").read_text()
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = BaselineCNN().to(device)

    model.load_state_dict(
        torch.load(
            run_dir / "checkpoints" / "best_model.pt",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    _, val_loader, _ = build_dataloaders(
        batch_size=64,
        seed=config["seed"],
        num_workers=0,
        augmentation=False
    )

    dataset = val_loader.dataset

    return {
        "model": model,
        "device": device,
        "dataset": dataset,
        "transform": dataset.dataset.transform,
        "classes": dataset.dataset.classes
    }


@torch.inference_mode()
def predict_image(image, engine):
    """Classify an RGB image using the trained CNN."""

    image = ImageOps.exif_transpose(image).convert("RGB")

    resized = image.resize(
        (32, 32),
        Image.Resampling.BILINEAR
    )

    tensor = engine["transform"](resized)

    tensor = tensor.unsqueeze(0).to(engine["device"])

    logits = engine["model"](tensor)

    probabilities = torch.softmax(logits, dim=1)[0]

    prediction = int(probabilities.argmax().item())

    return {
        "prediction": engine["classes"][prediction],
        "confidence": float(probabilities[prediction]),
        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(engine["classes"])
        },
        "logits": logits[0].cpu().tolist(),
        "model_input": resized
    }