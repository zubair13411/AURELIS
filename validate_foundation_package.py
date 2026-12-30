"""Validate an AURELIS MAE/DINO experiment package before publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from foundation_model import UnlabelledImageFolder, dataset_fingerprint
from training_utils import atomic_json_save


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment metadata is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def validate_foundation_package(
    package_dir: str | Path, method: str, *, data_dir: str | Path | None = None
) -> dict:
    root = Path(package_dir)
    method = str(method).lower()
    if method not in {"mae", "dino"}:
        raise ValueError("method must be mae or dino.")

    foundation_path = root / f"aurelis_vit_{method}.pt"
    foundation_metadata_path = root / f"aurelis_vit_{method}_metadata.json"
    probe_path = root / f"aurelis_vit_{method}_linear_probe.json"
    finetune_metadata_path = root / "finetuning-run" / "training_metadata.json"
    classifier_path = root / "finetuning-run" / "checkpoints" / "best_model.pt"
    onnx_path = root / f"aurelis_vit_{method}_finetuned.onnx"
    onnx_metadata_path = root / f"aurelis_vit_{method}_finetuned.metadata.json"
    dataset_metadata_path = root / "dataset_metadata.json"

    for required in (
        foundation_path, foundation_metadata_path, probe_path,
        finetune_metadata_path, classifier_path, onnx_path,
        onnx_metadata_path, dataset_metadata_path,
    ):
        if not required.is_file() or required.stat().st_size == 0:
            raise FileNotFoundError(f"Required non-empty artifact is missing: {required}")

    foundation_metadata = _load_json(foundation_metadata_path)
    probe = _load_json(probe_path)
    finetune = _load_json(finetune_metadata_path)
    onnx_metadata = _load_json(onnx_metadata_path)
    dataset_metadata = _load_json(dataset_metadata_path)

    foundation_digest = hashlib.sha256(foundation_path.read_bytes()).hexdigest()
    if foundation_metadata.get("checkpoint_sha256") != foundation_digest:
        raise ValueError("Foundation checkpoint SHA-256 does not match its metadata.")

    try:
        checkpoint = torch.load(foundation_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(foundation_path, map_location="cpu")
    expected_format = "aurelis-vit-mae-v1" if method == "mae" else "aurelis-vit-dino-v1"
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != expected_format:
        raise ValueError(f"Foundation checkpoint format is not {expected_format}.")
    if not isinstance(checkpoint.get("encoder_state_dict"), dict):
        raise ValueError("Foundation checkpoint has no encoder state dictionary.")
    fingerprint = checkpoint.get("dataset_fingerprint_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError("Foundation checkpoint has invalid training-data fingerprint.")
    training_dataset_verified = False
    training_image_count = int(foundation_metadata.get("images_available", 0))
    if data_dir is not None:
        train_root = Path(data_dir) / "train"
        training_dataset = UnlabelledImageFolder(train_root)
        current_fingerprint = dataset_fingerprint(training_dataset.paths, train_root)
        if current_fingerprint != fingerprint:
            raise ValueError("Foundation checkpoint training-data fingerprint does not match the prepared dataset.")
        dataset_counts = dataset_metadata.get("counts", {}).get("train", {})
        metadata_count = sum(int(value) for value in dataset_counts.values())
        if metadata_count != len(training_dataset):
            raise ValueError("Dataset metadata class counts do not match the prepared training image folder.")
        if training_image_count != len(training_dataset):
            raise ValueError("Foundation pretraining image count does not match the prepared training split.")
        training_dataset_verified = True
    history = checkpoint.get("training_history")
    if not isinstance(history, list) or not history:
        raise ValueError("Foundation checkpoint has no pretraining history.")
    if not all(
        isinstance(item, dict)
        and math.isfinite(float(item.get(
            "masked_reconstruction_loss" if method == "mae" else "cross_view_distillation_loss",
            float("nan"),
        )))
        for item in history
    ):
        raise ValueError("Foundation pretraining history contains missing or non-finite losses.")

    if probe.get("foundation", {}).get("foundation_format") != expected_format:
        raise ValueError("Linear/k-NN probe provenance does not match the foundation checkpoint.")
    if "test_split_metrics" not in probe or "knn_test_split_metrics" not in probe:
        raise ValueError("Probe metrics must use explicit test_split_metrics field names.")
    if probe.get("test_split_is_untouched_confirmatory_holdout") is not False:
        raise ValueError("Probe report must not claim the public test split is untouched.")
    if "exploratory" not in probe.get("protocol", "").lower():
        raise ValueError("Probe report must identify reused test-split metrics as exploratory.")
    diagnostics = probe.get("training_embedding_diagnostics")
    if not isinstance(diagnostics, dict) or diagnostics.get("images", 0) < 2:
        raise ValueError("Training-only embedding diagnostics are missing.")

    if finetune.get("foundation", {}).get("foundation_format") != expected_format:
        raise ValueError("Fine-tuning provenance does not match the foundation checkpoint.")
    if "test_split_metrics" not in finetune:
        raise ValueError("Fine-tuning report lacks test_split_metrics.")
    if finetune.get("test_split_is_untouched_confirmatory_holdout") is not False:
        raise ValueError("Fine-tuning report must identify the public test split as non-confirmatory.")
    if "exploratory" not in finetune.get("protocol", "").lower():
        raise ValueError("Fine-tuning report must identify test-split metrics as exploratory.")
    if finetune.get("research_only") is not True or finetune.get("clinical_validation") is not False:
        raise ValueError("Fine-tuning report must explicitly identify research-only, non-clinical status.")

    classifier_digest = hashlib.sha256(classifier_path.read_bytes()).hexdigest()
    if finetune.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("Fine-tuned checkpoint SHA-256 does not match its metadata.")

    if onnx_metadata.get("format") != "aurelis-vit-onnx-v1":
        raise ValueError("ONNX export metadata has an unsupported format.")
    if onnx_metadata.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("ONNX export checkpoint SHA-256 does not match the fine-tuned classifier.")
    if onnx_metadata.get("dynamic_batch") is not True or onnx_metadata.get("onnx_graph_valid") is not True:
        raise ValueError("ONNX export must have a valid graph and dynamic-batch input.")
    if onnx_metadata.get("runtime") != "ONNX Runtime CPUExecutionProvider":
        raise ValueError("ONNX Runtime CPU validation metadata is missing.")
    if onnx_metadata.get("onnx_sha256") != hashlib.sha256(onnx_path.read_bytes()).hexdigest():
        raise ValueError("ONNX file SHA-256 does not match metadata.")
    parity = onnx_metadata.get("parity")
    if not isinstance(parity, dict) or not all(
        isinstance(parity.get(size), dict) and parity[size].get("passed") is True
        for size in ("1", "3")
    ):
        raise ValueError("ONNX batch-1 and batch-3 runtime parity checks have not both passed.")

    report = {
        "format": "aurelis-foundation-package-validation-v1",
        "method": method,
        "validated": True,
        "foundation_checkpoint_sha256": foundation_digest,
        "training_dataset_fingerprint_sha256": fingerprint,
        "training_dataset_verified_against_prepared_images": training_dataset_verified,
        "training_images_available": training_image_count,
        "pretraining_epochs": len(history),
        "probe_protocol_valid": True,
        "training_embedding_diagnostics_present": True,
        "finetuning_protocol_valid": True,
        "finetuning_checkpoint_sha256": classifier_digest,
        "onnx_sha256": onnx_metadata["onnx_sha256"],
        "onnx_source_classifier_sha256_verified": True,
        "onnx_graph_and_dynamic_batch_verified": True,
        "onnx_batch_1_and_3_parity_passed": True,
        "dataset_metadata_present": bool(dataset_metadata),
        "research_only": True,
        "clinical_validation": False,
        "limitations": [
            "The public dataset test split was previously inspected in earlier AURELIS experiments.",
            "Reported test-split metrics are exploratory, not confirmatory.",
            "This package is not clinical validation or medical-device evidence.",
        ],
    }
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Validate AURELIS MAE/DINO reproducibility package provenance and checksums."
    )
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("mae", "dino"), required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("package-validation.json"))
    args = parser.parse_args()
    report = validate_foundation_package(args.package_dir, args.method, data_dir=args.data_dir)
    atomic_json_save(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
