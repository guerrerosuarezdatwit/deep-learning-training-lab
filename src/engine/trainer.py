
import torch


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scheduler=None,
    scaler=None
):
    """Train the model for one complete epoch.

    scheduler: optional per-step LR scheduler (e.g. OneCycleLR).
    scaler:    optional torch.amp.GradScaler to enable mixed precision.
    """

    use_amp = scaler is not None

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        # Transfer the mini-batch to the GPU
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation (optionally in FP16 autocast)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        # Backpropagation and parameter update
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        # Accumulate batch metrics
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate the model without updating its parameters."""

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward propagation only
        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    return {
        "loss": running_loss / total,
        "accuracy": 100.0 * correct / total
    }
