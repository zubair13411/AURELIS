"""AURELIS ResNet-18 transfer-learning architecture and foundation encoder loader."""
from __future__ import annotations

from pathlib import Path
import hashlib
import torch
from torch import nn
from torchvision import models


def build_model(num_classes: int = 2, pretrained: bool = True):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_foundation_encoder(model: nn.Module, checkpoint_path: str | Path) -> dict:
    """Load a validated self-supervised ResNet-18 encoder into a classifier."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Foundation checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != "aurelis-simclr-resnet18-v1":
        raise ValueError("Unsupported foundation checkpoint format.")
    if payload.get("architecture") != "ResNet-18":
        raise ValueError("Foundation checkpoint architecture must be ResNet-18.")
    encoder_state = payload.get("encoder_state_dict")
    if not isinstance(encoder_state, dict) or not encoder_state:
        raise ValueError("Foundation checkpoint has no encoder state dictionary.")
    incompatible = model.load_state_dict(encoder_state, strict=False)
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    if missing != {"fc.weight", "fc.bias"} or unexpected:
        raise ValueError(
            "Foundation encoder is incompatible with the classifier: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return {
        "foundation_checkpoint": str(path),
        "foundation_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "foundation_method": payload.get("method"),
        "foundation_dataset_fingerprint_sha256": payload.get("dataset_fingerprint_sha256"),
        "foundation_epochs": payload.get("epochs"),
    }
