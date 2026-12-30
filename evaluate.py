"""Evaluate a trained AURELIS checkpoint on the previously inspected public test split."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from config import CLASS_NAMES, DATA_DIR
from data import make_loaders
from metrics import calculate_metrics
from training_utils import atomic_json_save, load_torch_model

def evaluate_checkpoint(
    checkpoint_path: str | Path, *, data_dir: str | Path = DATA_DIR,
    batch_size: int = 32, seed: int = 42,
    output_path: str | Path | None = None, device_override: str | None = None,
) -> dict:
    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    _, _, test_dl, classes = make_loaders(data_dir=data_dir, batch_size=batch_size, seed=seed)
    if classes != CLASS_NAMES:
        raise ValueError(f"Unexpected class order: {classes}")
    model, checkpoint = load_torch_model(checkpoint_path, device=device)
    truth, predictions, probabilities = [], [], []
    model.eval()
    with torch.no_grad():
        for images, labels in test_dl:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1]
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
            probabilities.extend(probs.cpu().tolist())
    results = calculate_metrics(truth, predictions)
    try:
        results["roc_auc"] = float(roc_auc_score(truth, probabilities))
        results["average_precision"] = float(average_precision_score(truth, probabilities))
    except ValueError:
        results["roc_auc"] = None
        results["average_precision"] = None
    results["balanced_accuracy"] = float((results["recall_pneumonia"] + results["specificity"]) / 2)
    output = {
        "experiment_type": "exploratory_test_split_evaluation",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest() if Path(checkpoint_path).is_file() else None,
        "source_foundation_checkpoint_sha256": (checkpoint.get("foundation_metadata") or {}).get("foundation_checkpoint_sha256"),
        "class_order": classes,
        "test_images": len(truth),
        "metrics": {key: value for key, value in results.items() if key != "classification_report"},
        "classification_report": results["classification_report"],
        "test_split_is_untouched_confirmatory_holdout": False,
        "research_only": True,
        "clinical_validation": False,
        "protocol": (
            "The public test split was inspected in earlier AURELIS experiments and is not an "
            "untouched confirmatory holdout. This evaluation is exploratory only; test metrics "
            "must not be used for model or hyperparameter selection."
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "warning": "Research benchmark only; exploratory test metrics are not clinical validation.",
    }
    if output_path is None:
        output_path = Path("outputs") / f"evaluation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    atomic_json_save(output, output_path)
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an AURELIS checkpoint on the previously inspected public test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, data_dir=args.data_dir, batch_size=args.batch_size, seed=args.seed, output_path=args.output)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
