"""Model registry."""

from src.models.cnn import BaselineCNN
from src.models.resnet import ResidualCNN


MODELS = {
    "BaselineCNN": BaselineCNN,
    "ResidualCNN": ResidualCNN
}


def build_model(name, **kwargs):
    """Instantiate a registered model by name."""

    if name not in MODELS:
        raise ValueError(
            f"Unsupported model: {name}. "
            f"Available: {', '.join(MODELS)}"
        )

    return MODELS[name](**kwargs)
