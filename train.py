"""Reproducible ResNet-18 training for the AURELIS research experiment."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from config import BATCH_SIZE, DATA_DIR, EPOCHS, LEARNING_RATE, MODEL_DIR, NUM_WORKERS, SEED, VAL_FRACTION, WEIGHT_DECAY
from data import make_loaders
from model import build_model, load_foundation_encoder
from foundation_model import dataset_fingerprint
from training_utils import atomic_json_save, atomic_torch_save, set_seed

def _epoch_pass(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * int(labels.size(0))
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += int(labels.size(0))
    if count == 0:
        raise ValueError("A training or validation data loader returned no images.")
    return {"loss": total_loss / count, "accuracy": correct / count, "images": count}

def _safe_run_id(run_id: str | None) -> str:
    value = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise ValueError("run_id may contain only letters, numbers, dots, underscores, and hyphens (max 64 chars).")
    return value

def run_training(
    *, data_dir: str | Path = DATA_DIR, output_dir: str | Path = MODEL_DIR,
    epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE, weight_decay: float = WEIGHT_DECAY,
    seed: int = SEED, val_fraction: float = VAL_FRACTION, num_workers: int = NUM_WORKERS,
    pretrained: bool = True, run_id: str | None = None,
    model_factory: Callable[[], nn.Module] | None = None,
    device_override: str | None = None, resume_from: str | Path | None = None,
    foundation_checkpoint: str | Path | None = None,
) -> dict:
    """Train, select best validation-loss checkpoint, and save reproducible metadata."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay cannot be negative.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    run_id = _safe_run_id(run_id)
    set_seed(seed)
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_dl, val_dl, test_dl, classes = make_loaders(
        data_dir=data_dir, batch_size=batch_size, val_fraction=val_fraction,
        seed=seed, num_workers=num_workers,
    )
    if resume_from is not None and foundation_checkpoint is not None:
        raise ValueError("Resume and foundation initialization are mutually exclusive.")
    if foundation_checkpoint is not None and model_factory is not None:
        raise ValueError("foundation_checkpoint cannot be combined with a custom model_factory.")
    model = (
        model_factory()
        if model_factory is not None
        else build_model(
            num_classes=len(classes),
            pretrained=(pretrained and foundation_checkpoint is None),
        )
    ).to(device)
    foundation_metadata = None
    if foundation_checkpoint is not None:
        foundation_metadata = load_foundation_encoder(model, foundation_checkpoint)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # Balance the training objective against the observed training-split class
    # frequencies. Validation and untouched test labels never contribute here.
    train_subset = train_dl.dataset
    train_targets = np.asarray(train_subset.dataset.targets, dtype=np.int64)[
        np.asarray(train_subset.indices, dtype=np.int64)
    ]
    class_counts = np.bincount(train_targets, minlength=len(classes))
    if np.any(class_counts == 0):
        raise ValueError("Every class must be represented in the training subset.")
    class_weights = len(train_targets) / (len(classes) * class_counts.astype(np.float64))
    class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
    train_root = Path(data_dir) / "train"
    training_paths = [Path(train_subset.dataset.samples[index][0]) for index in train_subset.indices]
    training_subset_fingerprint = dataset_fingerprint(training_paths, train_root)
    class_counts_by_name = {name: int(count) for name, count in zip(classes, class_counts)}
    resume_payload = None
    if resume_from is not None:
        from training_utils import load_checkpoint
        resume_payload = load_checkpoint(resume_from, map_location=device)
        if list(resume_payload.get("classes", classes)) != classes:
            raise ValueError("Resume checkpoint class order does not match this dataset.")
        model.load_state_dict(resume_payload["state_dict"], strict=True)
        if resume_payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])

    run_dir = Path(output_dir) / "runs" / run_id
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    # A resumed run has a fresh output directory. Seed it with the previous best
    # checkpoint so a non-improving continuation still produces a valid artifact.
    if resume_payload is not None:
        atomic_torch_save(resume_payload, checkpoint_dir / "best_model.pt")
    best_val_loss = float(resume_payload.get("best_validation_loss", float("inf"))) if resume_payload else float("inf")
    best_epoch = int(resume_payload.get("epoch", 0)) if resume_payload else 0
    history = (
        dict(resume_payload.get("history", {})) if resume_payload and resume_payload.get("history")
        else {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    )
    for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy"):
        history.setdefault(key, [])
    start_epoch = int(resume_payload.get("epoch", 0)) + 1 if resume_payload else 1
    started = time.perf_counter()
    total_target_epochs = start_epoch + epochs - 1

    for epoch in range(start_epoch, start_epoch + epochs):
        train_result = _epoch_pass(model, train_dl, criterion, device, optimizer=optimizer)
        val_result = _epoch_pass(model, val_dl, criterion, device)
        history["train_loss"].append(train_result["loss"])
        history["val_loss"].append(val_result["loss"])
        history["train_accuracy"].append(train_result["accuracy"])
        history["val_accuracy"].append(val_result["accuracy"])
        print(
            f"Epoch {epoch}/{total_target_epochs} | train_loss={train_result['loss']:.4f} "
            f"| val_loss={val_result['loss']:.4f} | val_accuracy={val_result['accuracy']:.4f}"
        )
        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_epoch = epoch
            checkpoint = {
                "state_dict": model.state_dict(), "architecture": "ResNet-18",
                "classes": classes, "image_size": 224, "epoch": epoch,
                "best_validation_loss": best_val_loss, "seed": seed,
                "pretrained": bool(pretrained), "foundation_metadata": foundation_metadata,
                "class_weighting": "inverse_frequency_balanced",
                "class_weights": class_weights.tolist(),
                "class_counts": class_counts.tolist(),
                "training_dataset_fingerprint_sha256": training_subset_fingerprint,
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
            }
            atomic_torch_save(checkpoint, checkpoint_dir / "best_model.pt")

    elapsed = time.perf_counter() - started
    checkpoint_path = checkpoint_dir / "best_model.pt"
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    config = {
        "run_id": run_id, "data_dir": str(Path(data_dir)), "epochs_requested": epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "weight_decay": weight_decay,
        "seed": seed, "validation_fraction": val_fraction, "num_workers": num_workers,
        "pretrained": bool(pretrained), "foundation_checkpoint": str(foundation_checkpoint) if foundation_checkpoint else None,
        "foundation_metadata": foundation_metadata, "device": str(device), "class_names": classes,
        "class_weighting": "inverse_frequency_balanced",
        "class_weights": {name: float(weight) for name, weight in zip(classes, class_weights)},
        "class_counts": class_counts_by_name,
        "training_dataset_fingerprint_sha256": training_subset_fingerprint,
        "resumed_from": str(resume_from) if resume_from is not None else None,
        "image_size": 224,
    }
    metadata = {
        "run_id": run_id, "architecture": "ResNet-18", "classes": classes,
        "image_size": 224, "best_epoch": best_epoch, "best_validation_loss": best_val_loss,
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": digest,
        "train_images": len(train_dl.dataset), "validation_images": len(val_dl.dataset),
        "test_images_available": len(test_dl.dataset), "elapsed_seconds": elapsed,
        "resumed_from": str(resume_from) if resume_from is not None else None,
        "foundation_metadata": foundation_metadata,
        "class_weighting": "inverse_frequency_balanced",
        "class_weights": {name: float(weight) for name, weight in zip(classes, class_weights)},
        "class_counts": class_counts_by_name,
        "training_dataset_fingerprint_sha256": training_subset_fingerprint,
        "seed": seed,
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_save(config, run_dir / "experiment_config.json")
    atomic_json_save(history, run_dir / "training_history.json")
    atomic_json_save(metadata, run_dir / "metadata.json")
    atomic_json_save({"latest_run_id": run_id, "metadata_path": str(run_dir / "metadata.json")}, Path(output_dir) / "latest_run.json")
    return {"run_dir": str(run_dir), "checkpoint_path": str(checkpoint_path), "metadata": metadata, "history": history}

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AURELIS ResNet-18 research model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--foundation-checkpoint", type=Path, default=None,
                        help="Initialize the ResNet-18 encoder from a self-supervised AURELIS foundation checkpoint.")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    result = run_training(**vars(args))
    print(json.dumps({"run_dir": result["run_dir"], "checkpoint_path": result["checkpoint_path"], "metadata": result["metadata"]}, indent=2))

if __name__ == "__main__":
    main()
