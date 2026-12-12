"""Model definition plus checkpoint save/load.

Transfer learning: start from EfficientNet-B0 pretrained on ImageNet and
replace its final layer with one sized for our classes.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(num_classes: int, pretrained: bool = True,
                freeze_backbone: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    if freeze_backbone:
        # Train only the new head at first; small datasets overfit otherwise.
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_backbone(model: nn.Module) -> None:
    """Call after the head has trained a few epochs, to fine-tune everything."""
    for param in model.features.parameters():
        param.requires_grad = True


def save_checkpoint(model: nn.Module, classes: list[str], path: Path,
                    metrics: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": list(classes),
        "metrics": metrics or {},
    }, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, list[str]]:
    checkpoint = torch.load(path, map_location=device)
    classes = checkpoint["classes"]
    model = build_model(len(classes), pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, classes
