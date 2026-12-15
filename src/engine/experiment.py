
from pathlib import Path
import math
import re

import torch
import yaml


def load_config(config_path):
    """Load and validate an experiment configuration."""

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    validate_config(config)

    return config


def validate_config(config):
    """Validate required fields and hyperparameters."""

    if not isinstance(config, dict):
        raise ValueError("Invalid configuration format.")

    required_fields = [
        "run_name",
        "model",
        "dataset",
        "epochs",
        "batch_size",
        "learning_rate",
        "optimizer",
        "loss_function",
        "augmentation",
        "seed",
        "num_workers"
    ]

    for field in required_fields:
        if field not in config:
            raise ValueError(
                f"Missing configuration field: {field}"
            )

    if not isinstance(config["run_name"], str):
        raise ValueError("Run name must be a string.")

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", config["run_name"]):
        raise ValueError("Invalid run name.")

    if config["model"] != "BaselineCNN":
        raise ValueError("Unsupported model.")

    if config["dataset"] != "CIFAR-10":
        raise ValueError("Unsupported dataset.")

    if config["loss_function"] != "CrossEntropyLoss":
        raise ValueError("Unsupported loss function.")

    for field in ["epochs", "batch_size"]:
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(
                f"{field} must be a positive integer."
            )

    learning_rate = config["learning_rate"]

    if (
        type(learning_rate) not in (int, float)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Invalid learning rate.")

    if type(config["augmentation"]) is not bool:
        raise ValueError("Augmentation must be boolean.")

    for field in ["seed", "num_workers"]:
        if type(config[field]) is not int or config[field] < 0:
            raise ValueError(
                f"{field} must be a non-negative integer."
            )

    if config["optimizer"] not in ["Adam", "SGD"]:
        raise ValueError("Unsupported optimizer.")

    if config["optimizer"] == "SGD":

        momentum = config.get("momentum", 0.0)

        if (
            type(momentum) not in (int, float)
            or not 0 <= momentum < 1
        ):
            raise ValueError("Invalid momentum.")


def build_optimizer(model, config):
    """Construct the optimizer specified in the configuration."""

    name = config["optimizer"]
    learning_rate = config["learning_rate"]

    if name == "Adam":

        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    if name == "SGD":

        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=config.get("momentum", 0.0)
        )

    raise ValueError(f"Unsupported optimizer: {name}")
