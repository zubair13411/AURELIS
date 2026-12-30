"""Frozen-encoder linear probing for AURELIS foundation representation evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from config import CLASS_NAMES, DATA_DIR
from data import make_loaders
from model import build_model, load_foundation_encoder
from foundation_variants import FoundationViTEncoder
from embedding_diagnostics import calculate_embedding_diagnostics
from training_utils import atomic_json_save


def _extract_features(model, loader, device):
    features, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            embeddings = model(images.to(device))
            if not torch.isfinite(embeddings).all():
                raise RuntimeError("Foundation encoder produced non-finite embeddings.")
            features.append(embeddings.cpu().numpy())
            labels.append(targets.numpy())
    if not features:
        raise ValueError("Cannot evaluate a linear probe on an empty split.")
    return np.concatenate(features), np.concatenate(labels)


def _metrics(classifier, features, labels):
    probabilities = classifier.predict_proba(features)[:, 1]
    predictions = classifier.predict(features)
    try:
        auc = float(roc_auc_score(labels, probabilities))
    except ValueError:
        auc = None
    return {
        "images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision_pneumonia": float(precision_score(labels, predictions, zero_division=0)),
        "recall_pneumonia": float(recall_score(labels, predictions, zero_division=0)),
        "f1_pneumonia": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix_labels_normal_pneumonia": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
    }


def evaluate_linear_probe(
    foundation_checkpoint: str | Path, *, data_dir: str | Path = DATA_DIR,
    batch_size: int = 32, seed: int = 42, max_iter: int = 1000,
    device_override: str | None = None, output_path: str | Path | None = None,
) -> dict:
    """Fit a logistic probe on train embeddings; validation/test are evaluation-only."""
    if max_iter < 1:
        raise ValueError("max_iter must be positive.")
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_dl, val_dl, test_dl, classes = make_loaders(
        data_dir=data_dir, batch_size=batch_size, seed=seed
    )
    if classes != CLASS_NAMES:
        raise ValueError(f"Unexpected class order: {classes}")
    payload = torch.load(foundation_checkpoint, map_location="cpu", weights_only=False)
    checkpoint_format = payload.get("format") if isinstance(payload, dict) else None
    if checkpoint_format in {"aurelis-vit-mae-v1", "aurelis-vit-dino-v1"}:
        encoder_config = payload.get("encoder_config")
        encoder_state = payload.get("encoder_state_dict")
        if not isinstance(encoder_config, dict) or not isinstance(encoder_state, dict):
            raise ValueError("ViT foundation checkpoint is missing encoder configuration or weights.")
        encoder = FoundationViTEncoder(**encoder_config)
        encoder.load_state_dict(encoder_state, strict=True)
        foundation_metadata = {
            "foundation_format": checkpoint_format,
            "foundation_method": payload.get("method", checkpoint_format),
            "foundation_architecture": payload.get("architecture", "Vision Transformer"),
            "dataset_fingerprint_sha256": payload.get("dataset_fingerprint_sha256"),
            "foundation_checkpoint_sha256": hashlib.sha256(Path(foundation_checkpoint).read_bytes()).hexdigest(),
            "foundation_epochs": len(payload.get("training_history", [])),
        }
        architecture = foundation_metadata["foundation_architecture"]
    else:
        encoder = build_model(num_classes=len(classes), pretrained=False)
        foundation_metadata = load_foundation_encoder(encoder, foundation_checkpoint)
        foundation_metadata["foundation_checkpoint_sha256"] = hashlib.sha256(Path(foundation_checkpoint).read_bytes()).hexdigest()
        foundation_metadata["foundation_format"] = checkpoint_format
        foundation_metadata["dataset_fingerprint_sha256"] = foundation_metadata.get("foundation_dataset_fingerprint_sha256")
        encoder.fc = torch.nn.Identity()
        architecture = "ResNet-18"
    encoder.to(device).eval()

    train_x, train_y = _extract_features(encoder, train_dl, device)
    val_x, val_y = _extract_features(encoder, val_dl, device)
    test_x, test_y = _extract_features(encoder, test_dl, device)
    if len(np.unique(train_y)) != 2:
        raise ValueError("Linear probe training split must contain both classes.")

    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=max_iter, class_weight="balanced", random_state=seed,
            solver="lbfgs",
        ),
    )
    probe.fit(train_x, train_y)
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=min(5, len(train_y)),
            weights="distance",
            metric="euclidean",
        ),
    )
    knn.fit(train_x, train_y)
    result = {
        "experiment_type": "frozen_encoder_linear_probe",
        "architecture": architecture,
        "class_order": classes,
        "feature_dimension": int(train_x.shape[1]),
        "training_images": int(len(train_y)),
        "seed": seed,
        "batch_size": batch_size,
        "foundation": foundation_metadata,
        "training_embedding_diagnostics": calculate_embedding_diagnostics(train_x, train_y),
        "validation_metrics": _metrics(probe, val_x, val_y),
        "test_split_metrics": _metrics(probe, test_x, test_y),
        "knn_validation_metrics": _metrics(knn, val_x, val_y),
        "knn_test_split_metrics": _metrics(knn, test_x, test_y),
        "protocol": (
            "The encoder is frozen. Both logistic and k-NN probes are fitted only on the "
            "internal training split. Validation and test splits are evaluation-only. The public "
            "test split was inspected in earlier AURELIS experiments, so it is not an "
            "untouched confirmatory holdout; these metrics are exploratory only. "
            "Test results must not be used for model or hyperparameter selection."
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "test_split_is_untouched_confirmatory_holdout": False,
        "research_only": True,
    }
    if output_path is None:
        output_path = Path("outputs/foundation-linear-probe.json")
    atomic_json_save(result, output_path)
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate frozen AURELIS foundation features with a linear probe.")
    parser.add_argument("--foundation-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=Path("outputs/foundation-linear-probe.json"))
    args = parser.parse_args()
    result = evaluate_linear_probe(
        args.foundation_checkpoint, data_dir=args.data_dir,
        batch_size=args.batch_size, seed=args.seed, max_iter=args.max_iter,
        device_override=args.device, output_path=args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
