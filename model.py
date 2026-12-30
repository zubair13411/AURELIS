"""AURELIS ResNet-18 transfer-learning architecture."""
from torch import nn
from torchvision import models

def build_model(num_classes: int = 2, pretrained: bool = True):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
