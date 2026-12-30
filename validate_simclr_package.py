"""Strictly validate an AURELIS SimCLR + class-balanced transfer package."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from config import CLASS_NAMES
from data import make_loaders
from foundation_model import UnlabelledImageFolder, dataset_fingerprint
from training_utils import atomic_json_save


def _json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required package file is missing or empty: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_metrics(metrics: dict, label: str, expected_images: int) -> None:
    if not isinstance(metrics, dict) or metrics.get("images") != expected_images:
        raise ValueError(f"{label} metrics have a missing or mismatched image count.")
    for key in ("accuracy", "balanced_accuracy"):
        try:
            value = float(metrics[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} metrics are missing {key}.") from exc
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{label} metric {key} must be finite and in [0, 1].")


def validate_simclr_package(package_dir: str | Path, data_dir: str | Path) -> dict:
    root = Path(package_dir)
    data_root = Path(data_dir)
    foundation_path = root / "foundation" / "aurelis_resnet18_simclr.pt"
    foundation_meta_path = root / "foundation" / "foundation_metadata.json"
    probe_path = root / "foundation-linear-probe.json"
    fine_tune_root = root / "fine-tuning-run"
    classifier_path = fine_tune_root / "checkpoints" / "best_model.pt"
    config_path = fine_tune_root / "experiment_config.json"
    training_meta_path = fine_tune_root / "metadata.json"
    history_path = fine_tune_root / "training_history.json"
    evaluation_path = root / "foundation-test-evaluation.json"
    onnx_path = root / "aurelis_simclr_finetuned.onnx"
    onnx_meta_path = root / "aurelis_simclr_finetuned.metadata.json"
    dataset_meta_path = root / "dataset_metadata.json"

    required = (
        foundation_path, foundation_meta_path, probe_path, classifier_path,
        config_path, training_meta_path, history_path, evaluation_path,
        onnx_path, onnx_meta_path, dataset_meta_path,
    )
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required non-empty SimCLR package artifact missing: {path}")

    foundation_meta = _json(foundation_meta_path)
    probe = _json(probe_path)
    config = _json(config_path)
    train_meta = _json(training_meta_path)
    history = _json(history_path)
    evaluation = _json(evaluation_path)
    onnx_meta = _json(onnx_meta_path)
    dataset_meta = _json(dataset_meta_path)

    foundation_digest = _sha(foundation_path)
    if foundation_meta.get("checkpoint_sha256") != foundation_digest:
        raise ValueError("SimCLR checkpoint SHA-256 does not match its metadata.")
    try:
        foundation = torch.load(foundation_path, map_location="cpu", weights_only=False)
    except TypeError:
        foundation = torch.load(foundation_path, map_location="cpu")
    if not isinstance(foundation, dict) or foundation.get("format") != "aurelis-simclr-resnet18-v1":
        raise ValueError("SimCLR checkpoint has an unsupported format.")
    if foundation.get("architecture") != "ResNet-18" or not isinstance(foundation.get("encoder_state_dict"), dict):
        raise ValueError("SimCLR checkpoint has missing or unsupported encoder weights.")
    if foundation.get("research_only") is not True:
        raise ValueError("SimCLR checkpoint must be marked research-only.")
    if foundation_meta.get("dataset_fingerprint_sha256") != foundation.get("dataset_fingerprint_sha256"):
        raise ValueError("SimCLR metadata and checkpoint dataset fingerprints differ.")
    train_root = data_root / "train"
    unlabeled = UnlabelledImageFolder(train_root)
    fingerprint = dataset_fingerprint(unlabeled.paths, train_root)
    if fingerprint != foundation.get("dataset_fingerprint_sha256"):
        raise ValueError("SimCLR pretraining data fingerprint does not match prepared training images.")
    if len(unlabeled) != foundation_meta.get("images_available"):
        raise ValueError("SimCLR pretraining image count does not match prepared training images.")
    pretrain_history = foundation.get("training_history")
    epochs = foundation.get("epochs")
    if not isinstance(pretrain_history, list) or not isinstance(epochs, int) or len(pretrain_history) != epochs or epochs < 1:
        raise ValueError("SimCLR checkpoint history and epoch count are inconsistent.")
    for number, item in enumerate(pretrain_history, start=1):
        if not isinstance(item, dict) or item.get("epoch") != number:
            raise ValueError("SimCLR history must contain consecutive epoch records.")
        loss = float(item.get("nt_xent_loss", float("nan")))
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("SimCLR history has an invalid NT-Xent loss.")
    if foundation_meta.get("epochs") != epochs:
        raise ValueError("SimCLR metadata epoch count does not match its checkpoint.")

    seed = config.get("seed")
    batch_size = config.get("batch_size")
    val_fraction = config.get("validation_fraction")
    if not isinstance(seed, int) or seed != foundation.get("seed"):
        raise ValueError("Downstream training seed must match the SimCLR seed.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Downstream training batch size is invalid.")
    if not isinstance(val_fraction, (int, float)) or not 0 < float(val_fraction) < 1:
        raise ValueError("Downstream validation fraction is invalid.")

    train_dl, val_dl, test_dl, classes = make_loaders(
        data_dir=data_root, batch_size=batch_size, val_fraction=float(val_fraction), seed=seed
    )
    if classes != CLASS_NAMES or config.get("class_names") != CLASS_NAMES:
        raise ValueError("Downstream class order differs from AURELIS configuration.")
    subset = train_dl.dataset
    train_base = subset.dataset
    indices = np.asarray(subset.indices, dtype=np.int64)
    targets = np.asarray(train_base.targets, dtype=np.int64)[indices]
    counts = np.bincount(targets, minlength=len(classes))
    if np.any(counts == 0):
        raise ValueError("Both classes must be represented in the supervised training subset.")
    expected_weights = len(targets) / (len(classes) * counts.astype(np.float64))
    train_paths = [Path(train_base.samples[index][0]) for index in indices]
    subset_fingerprint = dataset_fingerprint(train_paths, train_root)
    expected_counts = {name: int(count) for name, count in zip(classes, counts)}
    expected_weight_map = {name: float(weight) for name, weight in zip(classes, expected_weights)}

    if config.get("class_weighting") != "inverse_frequency_balanced":
        raise ValueError("Training config does not declare inverse-frequency class balancing.")
    if config.get("class_counts") != expected_counts or train_meta.get("class_counts") != expected_counts:
        raise ValueError("Recorded class counts do not match the actual supervised training subset.")
    for label, expected in expected_weight_map.items():
        if not math.isclose(float(config.get("class_weights", {}).get(label, float("nan"))), expected, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Configured class weight for {label} does not match inverse-frequency weighting.")
        if not math.isclose(float(train_meta.get("class_weights", {}).get(label, float("nan"))), expected, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Recorded class weight for {label} does not match inverse-frequency weighting.")
    if config.get("training_dataset_fingerprint_sha256") != subset_fingerprint:
        raise ValueError("Training config subset fingerprint does not match the deterministic training subset.")
    if train_meta.get("training_dataset_fingerprint_sha256") != subset_fingerprint:
        raise ValueError("Training metadata subset fingerprint does not match the deterministic training subset.")
    if train_meta.get("class_weighting") != "inverse_frequency_balanced" or train_meta.get("seed") != seed:
        raise ValueError("Training metadata is missing balanced-objective or seed provenance.")
    if train_meta.get("train_images") != len(train_dl.dataset) or train_meta.get("validation_images") != len(val_dl.dataset):
        raise ValueError("Training metadata split sizes do not match reconstructed loaders.")
    if train_meta.get("test_images_available") != len(test_dl.dataset):
        raise ValueError("Training metadata test split size does not match the prepared dataset.")

    classifier_digest = _sha(classifier_path)
    if train_meta.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("Fine-tuned checkpoint SHA-256 does not match training metadata.")
    try:
        classifier = torch.load(classifier_path, map_location="cpu", weights_only=False)
    except TypeError:
        classifier = torch.load(classifier_path, map_location="cpu")
    if not isinstance(classifier, dict) or classifier.get("architecture") != "ResNet-18":
        raise ValueError("Fine-tuned checkpoint has an unsupported architecture.")
    if classifier.get("classes") != CLASS_NAMES or classifier.get("seed") != seed:
        raise ValueError("Fine-tuned checkpoint class order or seed is invalid.")
    if classifier.get("class_weighting") != "inverse_frequency_balanced":
        raise ValueError("Fine-tuned checkpoint did not use the balanced training objective.")
    if classifier.get("class_counts") != counts.tolist():
        raise ValueError("Fine-tuned checkpoint class counts do not match reconstructed training data.")
    checkpoint_weights = np.asarray(classifier.get("class_weights", []), dtype=np.float64)
    if checkpoint_weights.shape != expected_weights.shape or not np.allclose(
        checkpoint_weights, expected_weights, rtol=1e-8, atol=1e-8
    ):
        raise ValueError("Fine-tuned checkpoint class weights do not match inverse-frequency weighting.")
    if classifier.get("training_dataset_fingerprint_sha256") != subset_fingerprint:
        raise ValueError("Fine-tuned checkpoint training subset fingerprint is invalid.")
    foundation_provenance = classifier.get("foundation_metadata")
    if not isinstance(foundation_provenance, dict):
        raise ValueError("Fine-tuned checkpoint does not record its foundation origin.")
    if foundation_provenance.get("foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("Fine-tuned checkpoint was not initialized from the packaged SimCLR checkpoint.")
    if foundation_provenance.get("foundation_dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("Fine-tuned checkpoint foundation dataset provenance is invalid.")
    if train_meta.get("foundation_metadata") != foundation_provenance:
        raise ValueError("Fine-tuning metadata and checkpoint foundation provenance differ.")

    probe_foundation = probe.get("foundation", {})
    if probe.get("experiment_type") != "frozen_encoder_linear_probe":
        raise ValueError("SimCLR probe report has an unsupported experiment type.")
    if probe.get("class_order") != CLASS_NAMES or probe.get("seed") != seed:
        raise ValueError("SimCLR probe class order or seed differs from the reproducible run.")
    if probe.get("training_images") != len(train_dl.dataset):
        raise ValueError("SimCLR probe training image count differs from the reconstructed split.")
    if probe_foundation.get("foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("SimCLR probe was not produced from the packaged foundation checkpoint.")
    if probe_foundation.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("SimCLR probe foundation dataset fingerprint is invalid.")
    if probe.get("test_split_is_untouched_confirmatory_holdout") is not False or probe.get("research_only") is not True:
        raise ValueError("SimCLR probe report must explicitly mark the test split exploratory and research-only.")
    if "exploratory" not in str(probe.get("protocol", "")).lower():
        raise ValueError("SimCLR probe protocol must identify its test metrics as exploratory.")
    _require_metrics(probe.get("validation_metrics"), "SimCLR probe validation", len(val_dl.dataset))
    _require_metrics(probe.get("test_split_metrics"), "SimCLR probe exploratory test", len(test_dl.dataset))

    requested_epochs = config.get("epochs_requested")
    best_epoch = train_meta.get("best_epoch")
    history_values = history.get("train_loss")
    validation_values = history.get("val_loss")
    if not isinstance(requested_epochs, int) or requested_epochs < 1:
        raise ValueError("Fine-tuning requested epoch count is invalid.")
    if not isinstance(history_values, list) or len(history_values) != requested_epochs:
        raise ValueError("Fine-tuning training history does not include every requested epoch.")
    if not isinstance(validation_values, list) or len(validation_values) != requested_epochs:
        raise ValueError("Fine-tuning validation history does not include every requested epoch.")
    if not isinstance(best_epoch, int) or not 1 <= best_epoch <= requested_epochs:
        raise ValueError("Fine-tuning best epoch is outside the executed history.")
    val_losses = np.asarray(validation_values, dtype=np.float64)
    if not np.all(np.isfinite(val_losses)) or np.any(val_losses < 0):
        raise ValueError("Fine-tuning validation-loss history contains invalid values.")
    best_history_epoch = int(np.argmin(val_losses)) + 1
    if best_epoch != best_history_epoch:
        raise ValueError("Fine-tuning checkpoint epoch is not the minimum-validation-loss epoch.")
    if not math.isfinite(float(train_meta.get("best_validation_loss", float("nan")))):
        raise ValueError("Fine-tuning best validation loss is invalid.")
    if not math.isclose(float(train_meta["best_validation_loss"]), float(val_losses.min()), rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError("Fine-tuning best validation loss does not match training history.")
    if classifier.get("epoch") != best_epoch:
        raise ValueError("Fine-tuned checkpoint epoch does not match selected validation epoch.")
    if train_meta.get("architecture") != "ResNet-18" or train_meta.get("classes") != CLASS_NAMES:
        raise ValueError("Fine-tuning metadata architecture or class order is invalid.")

    if evaluation.get("experiment_type") != "exploratory_test_split_evaluation":
        raise ValueError("Evaluation report must be marked as exploratory test-split evaluation.")
    if evaluation.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("Exploratory evaluation was not produced from the packaged classifier.")
    if evaluation.get("source_foundation_checkpoint_sha256") != foundation_digest:
        raise ValueError("Exploratory evaluation foundation provenance is invalid.")
    if evaluation.get("checkpoint_epoch") != best_epoch or evaluation.get("class_order") != CLASS_NAMES:
        raise ValueError("Exploratory evaluation epoch or class order differs from the selected checkpoint.")
    if evaluation.get("test_split_is_untouched_confirmatory_holdout") is not False:
        raise ValueError("Exploratory evaluation must not claim an untouched confirmatory holdout.")
    if evaluation.get("research_only") is not True or evaluation.get("clinical_validation") is not False:
        raise ValueError("Evaluation report must explicitly identify non-clinical research status.")
    if "exploratory" not in str(evaluation.get("protocol", "")).lower():
        raise ValueError("Evaluation protocol must describe the test metrics as exploratory.")
    metrics = evaluation.get("metrics", {})
    _require_metrics({"images": evaluation.get("test_images"), **metrics}, "SimCLR exploratory test", len(test_dl.dataset))

    if onnx_meta.get("checkpoint_sha256") != classifier_digest:
        raise ValueError("ONNX export does not identify the packaged classifier checkpoint.")
    if onnx_meta.get("onnx_sha256") != _sha(onnx_path):
        raise ValueError("ONNX SHA-256 does not match export metadata.")
    if onnx_meta.get("dynamic_batch") is not True or onnx_meta.get("onnx_graph_valid") is not True:
        raise ValueError("ONNX graph validation and dynamic-batch status must be true.")
    if onnx_meta.get("runtime") != "ONNX Runtime CPUExecutionProvider":
        raise ValueError("ONNX export must record CPUExecutionProvider validation.")
    parity = onnx_meta.get("parity_checks")
    if not isinstance(parity, list):
        raise ValueError("ONNX parity checks are missing.")
    by_batch = {item.get("batch_size"): item for item in parity if isinstance(item, dict)}
    if any(by_batch.get(size, {}).get("passed") is not True for size in (1, 3)):
        raise ValueError("ONNX runtime parity must pass batch sizes 1 and 3.")

    dataset_counts = dataset_meta.get("counts", {})
    expected_test_map = {name: sum(1 for p in (data_root / "test").rglob("*") if p.is_file() and p.suffix.lower() in UnlabelledImageFolder.extensions and p.relative_to(data_root / "test").parts[0] == name) for name in CLASS_NAMES}
    expected_train_map = {name: sum(1 for p in unlabeled.paths if p.relative_to(train_root).parts[0] == name) for name in CLASS_NAMES}
    if dataset_counts.get("train") != expected_train_map or dataset_counts.get("test") != expected_test_map:
        raise ValueError("Pinned dataset per-class counts do not match prepared image folders.")
    expected_test_count = sum(expected_test_map.values())
    expected_train_count = sum(expected_train_map.values())
    if expected_train_count != len(unlabeled) or expected_test_count != len(test_dl.dataset):
        raise ValueError("Pinned dataset metadata counts do not match prepared image splits.")

    return {
        "format": "aurelis-simclr-package-validation-v1",
        "validated": True,
        "method": "SimCLR with NT-Xent",
        "foundation_checkpoint_sha256": foundation_digest,
        "pretraining_dataset_fingerprint_sha256": fingerprint,
        "pretraining_images": len(unlabeled),
        "pretraining_epochs": epochs,
        "training_subset_fingerprint_sha256": subset_fingerprint,
        "class_counts": expected_counts,
        "class_weights": expected_weight_map,
        "inverse_frequency_balancing_verified_from_training_subset": True,
        "fine_tuned_checkpoint_sha256": classifier_digest,
        "probe_checkpoint_provenance_verified": True,
        "fine_tuning_foundation_provenance_verified": True,
        "exploratory_test_split_labeling_verified": True,
        "onnx_sha256": _sha(onnx_path),
        "onnx_source_checkpoint_sha256_verified": True,
        "onnx_graph_dynamic_batch_and_cpu_runtime_verified": True,
        "onnx_batch_1_and_3_parity_passed": True,
        "research_only": True,
        "clinical_validation": False,
        "limitations": [
            "The public test split was inspected during earlier AURELIS experiments.",
            "These test-split metrics are exploratory, not confirmatory.",
            "This research package is not clinical validation or medical-device evidence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly validate a SimCLR and class-balanced AURELIS research package.")
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("package-validation.json"))
    args = parser.parse_args()
    report = validate_simclr_package(args.package_dir, args.data_dir)
    atomic_json_save(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
