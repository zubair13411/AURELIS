"""Checkpoint, reproducibility, and model-loading utilities."""
from __future__ import annotations
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import torch
from config import CLASS_NAMES, IMAGE_SIZE
from model import build_model

def set_seed(seed: int = 42) -> None:
    """Set random seeds and deterministic backend flags for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass

def atomic_torch_save(payload: Any, destination: str | Path) -> Path:
    """Write a torch checkpoint to a temporary file and atomically replace destination."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination

def atomic_json_save(payload: Mapping[str, Any], destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination

def load_checkpoint(checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a trusted AURELIS checkpoint or legacy state_dict."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must contain a mapping or a state_dict mapping.")
    if "state_dict" in payload:
        state = payload["state_dict"]
        if not isinstance(state, Mapping):
            raise ValueError("Checkpoint state_dict is invalid.")
        result = dict(payload)
    else:
        result = {"state_dict": dict(payload), "architecture": "ResNet-18", "classes": CLASS_NAMES, "image_size": IMAGE_SIZE}
    return result

def load_torch_model(checkpoint_path: str | Path, device: str | torch.device = "cpu"):
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    classes = checkpoint.get("classes", CLASS_NAMES)
    if list(classes) != CLASS_NAMES:
        raise ValueError(f"Checkpoint classes must be {CLASS_NAMES}; found {classes}.")
    if checkpoint.get("architecture", "ResNet-18") != "ResNet-18":
        raise ValueError("This loader currently supports ResNet-18 checkpoints only.")
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint
