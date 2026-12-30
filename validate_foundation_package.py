"""Strictly validate an AURELIS MAE/DINO experiment package before publication."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from config import CLASS_NAMES
from foundation_model import UnlabelledImageFolder, dataset_fingerprint
from training_utils import atomic_json_save


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment metadata is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _fingerprint(value, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
        raise ValueError(f"{label} must be a SHA-256 hex digest.")
    return value.lower()


def _metrics(value: dict, label: str, *, require_accuracy: bool = True) -> int:
    if not isinstance(value, dict):
        raise ValueError(f"{label} metrics are missing.")
    images = value.get("images")
    if not isinstance(images, int) or images < 1:
        raise ValueError(f"{label} metrics have an invalid image count.")
    keys = ("balanced_accuracy", "accuracy") if require_accuracy else ("balanced_accuracy",)
    for key in keys:
        try:
            number = float(value[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} metrics are missing {key}.") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{label} metric {key} must be finite and between zero and one.")
    return images


def validate_foundation_package(
    package_dir: str | Path, method: str, *, data_dir: str | Path | None = None
) -> dict:
    """Verify dataset, checkpoint, probe, fine-tuning and ONNX provenance as one chain."""
    root = Path(package_dir)
    method = str(method).lower()
    if method not in {"mae", "dino"}:
        raise ValueError("method must be mae or dino.")
    if data_dir is None:
        raise ValueError("Strict validation requires --data-dir to verify the prepared training images.")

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
    if not isinstance(checkpoint.get("encoder_state_dict"), dict) or not checkpoint["encoder_state_dict"]:
        raise ValueError("Foundation checkpoint has no encoder state dictionary.")
    fingerprint = _fingerprint(checkpoint.get("dataset_fingerprint_sha256"), "Foundation training-data fingerprint")
    if foundation_metadata.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("Foundation metadata training-data fingerprint does not match the checkpoint.")
    if foundation_metadata.get("method") != checkpoint.get("method"):
        raise ValueError("Foundation metadata method does not match the checkpoint.")
    history = checkpoint.get("training_history")
    if not isinstance(history, list) or not history:
        raise ValueError("Foundation checkpoint has no pretraining history.")
    loss_key = "masked_reconstruction_loss" if method == "mae" else "cross_view_distillation_loss"
    for index, item in enumerate(history, start=1):
        if not isinstance(item, dict) or item.get("epoch") != index:
            raise ValueError("Foundation pretraining history must contain consecutive epoch records.")
        try:
            loss = float(item[loss_key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Foundation pretraining history is missing {loss_key}.") from exc
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("Foundation pretraining history contains a non-finite or negative loss.")
    if foundation_metadata.get("epochs") != len(history):
        raise ValueError("Foundation metadata epoch count does not match its checkpoint history.")

    train_root = Path(data_dir) / "train"
    training_dataset = UnlabelledImageFolder(train_root)
    current_fingerprint = dataset_fingerprint(training_dataset.paths, train_root)
    if current_fingerprint != fingerprint:
        raise ValueError("Foundation checkpoint training-data fingerprint does not match the prepared dataset.")
    dataset_counts = dataset_metadata.get("counts", {}).get("train", {})
    if not isinstance(dataset_counts, dict) or not dataset_counts:
        raise ValueError("Dataset metadata is missing training class counts.")
    metadata_count = sum(int(value) for value in dataset_counts.values())
    if metadata_count != len(training_dataset):
        raise ValueError("Dataset metadata class counts do not match the prepared training image folder.")
    training_image_count = len(training_dataset)
    if foundation_metadata.get("images_available") != training_image_count:
        raise ValueError("Foundation pretraining image count does not match the prepared training split.")

    probe_foundation = probe.get("foundation")
    if not isinstance(probe_foundation, dict):
        raise ValueError("Linear-probe foundation provenance is missing.")
    if probe_foundation.get("foundation_format") != expected_format:
        raise ValueError("Linear/k-NN probe provenance does not match the foundation checkpoint format.")
    if probe_foundation.get("foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("Linear/k-NN probe was not produced from this exact foundation checkpoint.")
    if probe_foundation.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("Linear/k-NN probe training-data fingerprint does not match the foundation checkpoint.")
    if probe.get("seed") != checkpoint.get("seed"):
        raise ValueError("Linear-probe seed does not match the foundation pretraining seed.")
    if probe.get("class_order") != CLASS_NAMES:
        raise ValueError("Linear-probe class order does not match AURELIS class configuration.")
    if probe.get("training_images") != training_image_count:
        raise ValueError("Linear-probe training image count does not match the foundation dataset.")
    if "test_split_metrics" not in probe or "knn_test_split_metrics" not in probe:
        raise ValueError("Probe metrics must use explicit test_split_metrics field names.")
    if probe.get("test_split_is_untouched_confirmatory_holdout") is not False:
        raise ValueError("Probe report must not claim the public test split is untouched.")
    probe_protocol = str(probe.get("protocol", "")).lower()
    if "exploratory" not in probe_protocol or "test results must not be used for model or hyperparameter selection" not in probe_protocol:
        raise ValueError("Probe protocol must mark test metrics exploratory and forbid test-based selection.")
    train_embedding = probe.get("training_embedding_diagnostics")
    if not isinstance(train_embedding, dict) or train_embedding.get("images") != training_image_count:
        raise ValueError("Training-only embedding diagnostics are missing or have the wrong image count.")
    val_count = _metrics(probe.get("validation_metrics"), "Probe linear validation")
    if _metrics(probe.get("knn_validation_metrics"), "Probe k-NN validation", require_accuracy=False) != val_count:
        raise ValueError("Linear and k-NN validation image counts differ.")
    _metrics(probe.get("test_split_metrics"), "Probe linear exploratory test")
    _metrics(probe.get("knn_test_split_metrics"), "Probe k-NN exploratory test", require_accuracy=False)

    finetune_foundation = finetune.get("foundation")
    if not isinstance(finetune_foundation, dict):
        raise ValueError("Fine-tuning foundation provenance is missing.")
    if finetune_foundation.get("foundation_format") != expected_format:
        raise ValueError("Fine-tuning provenance does not match the foundation checkpoint format.")
    if finetune_foundation.get("foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("Fine-tuned classifier was not initialized from this exact foundation checkpoint.")
    if finetune_foundation.get("foundation_dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("Fine-tuning foundation dataset fingerprint does not match the checkpoint.")
    if finetune.get("seed") != checkpoint.get("seed"):
        raise ValueError("Fine-tuning seed does not match the foundation pretraining seed.")
    if finetune.get("classes") != CLASS_NAMES:
        raise ValueError("Fine-tuning class order does not match AURELIS class configuration.")
    finetune_train_fingerprint = _fingerprint(
        finetune.get("training_dataset_fingerprint_sha256"), "Fine-tuning training-subset fingerprint"
    )
    if "test_split_metrics" not in finetune:
        raise ValueError("Fine-tuning report lacks test_split_metrics.")
    if finetune.get("test_split_is_untouched_confirmatory_holdout") is not False:
        raise ValueError("Fine-tuning report must identify the public test split as non-confirmatory.")
    finetune_protocol = str(finetune.get("protocol", "")).lower()
    if "exploratory" not in finetune_protocol or "validation loss" not in finetune_protocol:
        raise ValueError("Fine-tuning report must document validation-based selection and exploratory test metrics.")
    if finetune.get("research_only") is not True or finetune.get("clinical_validation") is not False:
        raise ValueError("Fine-tuning report must explicitly identify research-only, non-clinical status.")
    requested_epochs = finetune.get("epochs_requested")
    finetune_history = finetune.get("history")
    best_epoch = finetune.get("best_epoch")
    if not isinstance(requested_epochs, int) or requested_epochs < 1:
        raise ValueError("Fine-tuning requested epoch count is invalid.")
    if not isinstance(finetune_history, list) or len(finetune_history) != requested_epochs:
        raise ValueError("Fine-tuning history does not contain every requested epoch.")
    if not isinstance(best_epoch, int) or not 1 <= best_epoch <= requested_epochs:
        raise ValueError("Fine-tuning best epoch is outside the executed training history.")
    for index, item in enumerate(finetune_history, start=1):
        if not isinstance(item, dict) or item.get("epoch") != index:
            raise ValueError("Fine-tuning history must contain consecutive epoch records.")
        for key in ("train_loss", "validation_loss", "validation_balanced_accuracy"):
            try:
                value = float(item[key])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Fine-tuning history is missing {key}.") from exc
            if not math.isfinite(value) or (key != "validation_balanced_accuracy" and value < 0):
                raise ValueError(f"Fine-tuning history contains invalid {key}.")
            if key == "validation_balanced_accuracy" and not 0 <= value <= 1:
                raise ValueError("Fine-tuning validation balanced accuracy is outside [0, 1].")
    if not math.isfinite(float(finetune.get("best_validation_loss", float("nan")))):
        raise ValueError("Fine-tuning best validation loss is not finite.")
    if _metrics(finetune.get("validation_metrics"), "Fine-tuning validation") != val_count:
        raise ValueError("Fine-tuning and probe validation split sizes do not match.")
    _metrics(finetune.get("test_split_metrics"), "Fine-tuning exploratory test")

    classifier_digest = hashlib.sha256(classifier_path.read_bytes()).hexdigest()
    if finetune.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("Fine-tuned checkpoint SHA-256 does not match its metadata.")
    try:
        classifier = torch.load(classifier_path, map_location="cpu", weights_only=False)
    except TypeError:
        classifier = torch.load(classifier_path, map_location="cpu")
    if not isinstance(classifier, dict) or classifier.get("format") != "aurelis-vit-classifier-v1":
        raise ValueError("Fine-tuned classifier checkpoint has an unsupported format.")
    if classifier.get("foundation_metadata", {}).get("foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("Classifier checkpoint foundation provenance does not match the foundation encoder.")
    if classifier.get("training_dataset_fingerprint_sha256") != finetune_train_fingerprint:
        raise ValueError("Classifier checkpoint training-subset fingerprint does not match its report.")
    if classifier.get("classes") != CLASS_NAMES or classifier.get("seed") != finetune.get("seed"):
        raise ValueError("Classifier checkpoint class order or seed does not match its report.")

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

    return {
        "format": "aurelis-foundation-package-validation-v2",
        "method": method,
        "validated": True,
        "foundation_checkpoint_sha256": foundation_digest,
        "training_dataset_fingerprint_sha256": fingerprint,
        "training_dataset_verified_against_prepared_images": True,
        "training_images_available": training_image_count,
        "pretraining_epochs": len(history),
        "probe_checkpoint_provenance_verified": True,
        "probe_protocol_valid": True,
        "training_embedding_diagnostics_present": True,
        "finetuning_foundation_provenance_verified": True,
        "finetuning_protocol_valid": True,
        "finetuning_checkpoint_sha256": classifier_digest,
        "finetuning_training_subset_fingerprint_sha256": finetune_train_fingerprint,
        "onnx_sha256": onnx_metadata["onnx_sha256"],
        "onnx_source_classifier_sha256_verified": True,
        "onnx_graph_and_dynamic_batch_verified": True,
        "onnx_batch_1_and_3_parity_passed": True,
        "dataset_metadata_present": True,
        "research_only": True,
        "clinical_validation": False,
        "limitations": [
            "The public dataset test split was previously inspected in earlier AURELIS experiments.",
            "Reported test-split metrics are exploratory, not confirmatory.",
            "This package is not clinical validation or medical-device evidence.",
            "Validation applies to this exact checkpoint, dataset fingerprint, probe, fine-tuning run and ONNX export.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Strictly validate AURELIS MAE/DINO experiment provenance, data and ONNX parity."
    )
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("mae", "dino"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("package-validation.json"))
    args = parser.parse_args()
    report = validate_foundation_package(args.package_dir, args.method, data_dir=args.data_dir)
    atomic_json_save(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
