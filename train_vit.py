"""Supervised transfer learning from an AURELIS MAE or DINO-inspired ViT checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from config import CLASS_NAMES, DATA_DIR, IMAGE_SIZE, MODEL_DIR, SEED
from data import make_loaders
from foundation_variants import FoundationViTEncoder
from foundation_model import dataset_fingerprint
from training_utils import atomic_json_save, atomic_torch_save, set_seed


class ViTBinaryClassifier(nn.Module):
    """Fine-tunable ViT encoder with a task-specific classification head."""

    def __init__(self, encoder: FoundationViTEncoder, num_classes: int = 2):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two.")
        self.encoder = encoder
        self.classifier = nn.Linear(encoder.embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(images))


def _load_foundation_encoder(checkpoint_path: str | Path) -> tuple[FoundationViTEncoder, dict]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Foundation checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("Foundation checkpoint must contain a dictionary.")
    supported = {"aurelis-vit-mae-v1", "aurelis-vit-dino-v1"}
    checkpoint_format = payload.get("format")
    if checkpoint_format not in supported:
        raise ValueError(f"Unsupported ViT foundation checkpoint format: {checkpoint_format}")
    config = payload.get("encoder_config")
    state = payload.get("encoder_state_dict")
    if not isinstance(config, dict) or not isinstance(state, dict) or not state:
        raise ValueError("Foundation checkpoint is missing encoder configuration or weights.")
    encoder = FoundationViTEncoder(**config)
    try:
        encoder.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Foundation encoder weights do not match the recorded architecture: {exc}") from exc
    metadata = {
        "foundation_checkpoint": str(path),
        "foundation_format": checkpoint_format,
        "foundation_method": payload.get("method"),
        "foundation_architecture": payload.get("architecture"),
        "foundation_dataset_fingerprint_sha256": payload.get("dataset_fingerprint_sha256"),
        "foundation_epochs": len(payload.get("training_history", [])),
        "foundation_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return encoder, metadata


def _evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    logits_all, labels_all = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            if not torch.isfinite(logits).all():
                raise RuntimeError("ViT classifier produced non-finite logits.")
            logits_all.append(logits.detach().cpu())
            labels_all.append(labels.detach().cpu())
    if not logits_all:
        raise ValueError("Cannot evaluate a ViT classifier on an empty split.")
    logits = torch.cat(logits_all, dim=0)
    labels = torch.cat(labels_all, dim=0).numpy()
    probabilities = torch.softmax(logits, dim=1).numpy()[:, 1]
    predictions = logits.argmax(dim=1).numpy()
    try:
        auc = float(roc_auc_score(labels, probabilities))
    except ValueError:
        auc = None
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in matrix.ravel())
    return {
        "images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "normal_recall_specificity": float(recall_score(labels, predictions, pos_label=0, zero_division=0)),
        "pneumonia_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "pneumonia_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "pneumonia_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix_labels_normal_pneumonia": matrix.tolist(),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def _safe_run_id(run_id: str | None) -> str:
    value = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise ValueError("run_id may contain only letters, numbers, dots, underscores and hyphens (max 64 chars).")
    return value


def run_vit_finetuning(
    foundation_checkpoint: str | Path, *, data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = MODEL_DIR, epochs: int = 10, batch_size: int = 32,
    learning_rate: float = 1e-4, weight_decay: float = 0.05,
    val_fraction: float = 0.2, seed: int = SEED, num_workers: int = 0,
    run_id: str | None = None, device_override: str | None = None,
) -> dict:
    """Fine-tune on the internal training subset, select by validation loss, then test once."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay cannot be negative.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    run_id = _safe_run_id(run_id)
    set_seed(seed)
    train_dl, val_dl, test_dl, classes = make_loaders(
        data_dir=data_dir, batch_size=batch_size, val_fraction=val_fraction,
        seed=seed, num_workers=num_workers,
    )
    if classes != CLASS_NAMES:
        raise ValueError(f"Unexpected class order: {classes}")

    encoder, foundation_metadata = _load_foundation_encoder(foundation_checkpoint)
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = ViTBinaryClassifier(encoder, num_classes=len(classes)).to(device)

    train_base = train_dl.dataset.dataset
    train_targets = np.asarray(train_base.targets, dtype=np.int64)[
        np.asarray(train_dl.dataset.indices, dtype=np.int64)
    ]
    class_counts = np.bincount(train_targets, minlength=len(classes))
    if np.any(class_counts == 0):
        raise ValueError("Every class must be represented in the supervised training subset.")
    class_weights = len(train_targets) / (len(classes) * class_counts.astype(np.float64))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_root = Path(data_dir) / "train"
    training_paths = [
        Path(train_base.samples[index][0])
        for index in train_dl.dataset.indices
    ]
    fingerprint = dataset_fingerprint(training_paths, train_root)

    run_dir = Path(output_dir) / "runs" / run_id
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    best_validation_loss = float("inf")
    best_epoch = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, count, correct = 0.0, 0, 0
        for images, labels in train_dl:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite ViT fine-tuning loss at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(labels.size(0))
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += int(labels.size(0))
        if count == 0:
            raise RuntimeError("ViT fine-tuning produced no training batches.")

        validation = _evaluate(model, val_dl, device)
        validation_loss_total, validation_count = 0.0, 0
        model.eval()
        with torch.no_grad():
            for images, labels in val_dl:
                logits = model(images.to(device))
                loss = criterion(logits, labels.to(device))
                validation_loss_total += float(loss.detach().cpu()) * int(labels.size(0))
                validation_count += int(labels.size(0))
        if validation_count == 0:
            raise RuntimeError("The internal validation split is empty.")
        validation_loss = validation_loss_total / validation_count
        scheduler.step()
        record = {
            "epoch": epoch,
            "train_loss": total_loss / count,
            "train_accuracy": correct / count,
            "validation_loss": validation_loss,
            "validation_accuracy": validation["accuracy"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"ViT fine-tuning epoch {epoch}/{epochs} | "
            f"train_loss={record['train_loss']:.5f} | "
            f"validation_loss={validation_loss:.5f}",
            flush=True,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            payload = {
                "format": "aurelis-vit-classifier-v1",
                "architecture": "Vision Transformer",
                "classes": classes,
                "encoder_config": encoder.config(),
                "model_state_dict": model.state_dict(),
                "foundation_metadata": foundation_metadata,
                "epoch": epoch,
                "best_validation_loss": best_validation_loss,
                "class_weights": class_weights.tolist(),
                "class_counts": class_counts.tolist(),
                "training_dataset_fingerprint_sha256": fingerprint,
                "seed": seed,
                "image_size": encoder.image_size,
                "research_only": True,
            }
            atomic_torch_save(payload, checkpoint_dir / "best_model.pt")

    checkpoint_path = checkpoint_dir / "best_model.pt"
    best_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    test_metrics = _evaluate(model, test_dl, device)
    val_metrics = _evaluate(model, val_dl, device)
    metadata = {
        "experiment_type": "supervised_vit_foundation_finetuning",
        "run_id": run_id,
        "architecture": "Vision Transformer",
        "classes": classes,
        "seed": seed,
        "foundation": foundation_metadata,
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "training_images": int(len(train_targets)),
        "training_class_counts": class_counts.tolist(),
        "class_weights": class_weights.tolist(),
        "training_dataset_fingerprint_sha256": fingerprint,
        "validation_metrics": val_metrics,
        "test_split_metrics": test_metrics,
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "protocol": (
            "The entire ViT encoder and classifier head are fine-tuned using only the "
            "internal supervised training subset. Inverse-frequency class weights are "
            "derived only from that subset. The checkpoint is selected by internal "
            "validation loss. The test split is evaluated once after checkpoint selection. "
            "The public dataset test split was inspected in earlier AURELIS experiments, "
            "so it is not an untouched confirmatory holdout; these results are exploratory."
        ),
        "research_only": True,
        "test_split_is_untouched_confirmatory_holdout": False,
        "clinical_validation": False,
    }
    metadata["checkpoint_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    atomic_json_save(metadata, run_dir / "training_metadata.json")
    return {
        "checkpoint_path": str(checkpoint_path),
        "metadata_path": str(run_dir / "training_metadata.json"),
        "metadata": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune an AURELIS MAE/DINO ViT foundation encoder.")
    parser.add_argument("--foundation-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    result = run_vit_finetuning(
        args.foundation_checkpoint, data_dir=args.data_dir, output_dir=args.output_dir,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, val_fraction=args.val_fraction, seed=args.seed,
        num_workers=args.num_workers, run_id=args.run_id, device_override=args.device,
    )
    print(json.dumps(result["metadata"], indent=2))


if __name__ == "__main__":
    main()
