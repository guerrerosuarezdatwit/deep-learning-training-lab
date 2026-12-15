
import torch


@torch.inference_mode()
def collect_predictions(model, loader, device):
    """Collect predictions, probabilities and ground-truth labels."""

    model.eval()

    all_images = []
    all_labels = []
    all_predictions = []
    all_probabilities = []

    for images, labels in loader:

        outputs = model(
            images.to(device, non_blocking=True)
        )

        # Convert logits into class probabilities
        probabilities = torch.softmax(outputs, dim=1)

        predictions = probabilities.argmax(dim=1)

        # Store evaluation results on the CPU
        all_images.append(images.cpu())
        all_labels.append(labels.cpu())
        all_predictions.append(predictions.cpu())
        all_probabilities.append(probabilities.cpu())

    images = torch.cat(all_images)
    labels = torch.cat(all_labels)
    predictions = torch.cat(all_predictions)
    probabilities = torch.cat(all_probabilities)

    confidence = probabilities.max(dim=1).values
    correct = predictions == labels

    return {
        "images": images,
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
        "confidence": confidence,
        "correct": correct
    }
