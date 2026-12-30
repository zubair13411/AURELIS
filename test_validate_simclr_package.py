import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image

from config import CLASS_NAMES
from data import make_loaders
from foundation_model import UnlabelledImageFolder, dataset_fingerprint
from validate_simclr_package import validate_simclr_package


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _make_package(root):
    data_root = root / "dataset"
    for split, count in (("train", 8), ("test", 2)):
        for class_index, label in enumerate(CLASS_NAMES):
            folder = data_root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                color = (30, 70, 120) if class_index == 0 else (190, 80, 50)
                Image.new("RGB", (48, 48), tuple(min(255, n + index) for n in color)).save(folder / f"{index}.jpg")

    train_root = data_root / "train"
    unlabeled = UnlabelledImageFolder(train_root)
    foundation_fp = dataset_fingerprint(unlabeled.paths, train_root)
    foundation = root / "package" / "foundation" / "aurelis_resnet18_simclr.pt"
    foundation.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "aurelis-simclr-resnet18-v1",
        "architecture": "ResNet-18",
        "method": "SimCLR with NT-Xent",
        "encoder_state_dict": {"weight": torch.ones(1)},
        "dataset_fingerprint_sha256": foundation_fp,
        "seed": 42,
        "epochs": 1,
        "training_history": [{"epoch": 1, "nt_xent_loss": 0.5}],
        "research_only": True,
    }, foundation)
    foundation_sha = hashlib.sha256(foundation.read_bytes()).hexdigest()
    foundation_meta = {
        "checkpoint_sha256": foundation_sha,
        "dataset_fingerprint_sha256": foundation_fp,
        "images_available": len(unlabeled),
        "epochs": 1,
    }
    _write_json(root / "package" / "foundation" / "foundation_metadata.json", foundation_meta)

    train_dl, val_dl, test_dl, classes = make_loaders(data_dir=data_root, batch_size=2, val_fraction=0.25, seed=42)
    subset = train_dl.dataset
    targets = np.asarray(subset.dataset.targets, dtype=np.int64)[np.asarray(subset.indices, dtype=np.int64)]
    counts = np.bincount(targets, minlength=len(classes))
    weights = len(targets) / (len(classes) * counts.astype(np.float64))
    count_map = {label: int(value) for label, value in zip(classes, counts)}
    weight_map = {label: float(value) for label, value in zip(classes, weights)}
    paths = [subset.dataset.samples[index][0] for index in subset.indices]
    subset_fp = dataset_fingerprint([__import__("pathlib").Path(p) for p in paths], train_root)
    foundation_provenance = {
        "foundation_checkpoint": "foundation/aurelis_resnet18_simclr.pt",
        "foundation_checkpoint_sha256": foundation_sha,
        "foundation_method": "SimCLR with NT-Xent",
        "foundation_dataset_fingerprint_sha256": foundation_fp,
        "foundation_epochs": 1,
    }

    package = root / "package"
    classifier_path = package / "fine-tuning-run" / "checkpoints" / "best_model.pt"
    classifier_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": "ResNet-18",
        "classes": list(CLASS_NAMES),
        "epoch": 1,
        "seed": 42,
        "class_weighting": "inverse_frequency_balanced",
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
        "training_dataset_fingerprint_sha256": subset_fp,
        "foundation_metadata": foundation_provenance,
    }, classifier_path)
    classifier_sha = hashlib.sha256(classifier_path.read_bytes()).hexdigest()

    _write_json(package / "fine-tuning-run" / "experiment_config.json", {
        "seed": 42,
        "batch_size": 2,
        "validation_fraction": 0.25,
        "class_names": list(CLASS_NAMES),
        "epochs_requested": 1,
        "class_weighting": "inverse_frequency_balanced",
        "class_counts": count_map,
        "class_weights": weight_map,
        "training_dataset_fingerprint_sha256": subset_fp,
    })
    _write_json(package / "fine-tuning-run" / "metadata.json", {
        "seed": 42,
        "architecture": "ResNet-18",
        "classes": list(CLASS_NAMES),
        "best_epoch": 1,
        "best_validation_loss": 0.4,
        "checkpoint_sha256": classifier_sha,
        "train_images": len(train_dl.dataset),
        "validation_images": len(val_dl.dataset),
        "test_images_available": len(test_dl.dataset),
        "foundation_metadata": foundation_provenance,
        "class_weighting": "inverse_frequency_balanced",
        "class_counts": count_map,
        "class_weights": weight_map,
        "training_dataset_fingerprint_sha256": subset_fp,
    })
    _write_json(package / "fine-tuning-run" / "training_history.json", {
        "train_loss": [0.5],
        "val_loss": [0.4],
        "train_accuracy": [0.5],
        "val_accuracy": [0.5],
    })
    _write_json(package / "foundation-linear-probe.json", {
        "experiment_type": "frozen_encoder_linear_probe",
        "architecture": "ResNet-18",
        "class_order": list(CLASS_NAMES),
        "training_images": len(train_dl.dataset),
        "seed": 42,
        "foundation": {
            "foundation_checkpoint_sha256": foundation_sha,
            "dataset_fingerprint_sha256": foundation_fp,
        },
        "validation_metrics": {"images": len(val_dl.dataset), "accuracy": 0.5, "balanced_accuracy": 0.5},
        "test_split_metrics": {"images": len(test_dl.dataset), "accuracy": 0.5, "balanced_accuracy": 0.5},
        "test_split_is_untouched_confirmatory_holdout": False,
        "protocol": "Public test split is exploratory and must not be used for selection.",
        "research_only": True,
    })
    _write_json(package / "foundation-test-evaluation.json", {
        "experiment_type": "exploratory_test_split_evaluation",
        "checkpoint_epoch": 1,
        "checkpoint_sha256": classifier_sha,
        "source_foundation_checkpoint_sha256": foundation_sha,
        "class_order": list(CLASS_NAMES),
        "test_images": len(test_dl.dataset),
        "metrics": {"accuracy": 0.5, "balanced_accuracy": 0.5},
        "test_split_is_untouched_confirmatory_holdout": False,
        "research_only": True,
        "clinical_validation": False,
        "protocol": "Exploratory test metrics only; not confirmatory.",
    })
    onnx = package / "aurelis_simclr_finetuned.onnx"
    onnx.write_bytes(b"synthetic-onnx")
    _write_json(package / "aurelis_simclr_finetuned.metadata.json", {
        "checkpoint_sha256": classifier_sha,
        "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "dynamic_batch": True,
        "onnx_graph_valid": True,
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "parity_checks": [
            {"batch_size": 1, "passed": True},
            {"batch_size": 3, "passed": True},
        ],
    })
    _write_json(package / "dataset_metadata.json", {
        "counts": {
            "train": {"NORMAL": 8, "PNEUMONIA": 8},
            "test": {"NORMAL": 2, "PNEUMONIA": 2},
        }
    })
    return package, data_root


def test_strict_simclr_package_validates_matching_balanced_training_and_onnx(tmp_path):
    package, data_root = _make_package(tmp_path)
    result = validate_simclr_package(package, data_root)
    assert result["validated"] is True
    assert result["inverse_frequency_balancing_verified_from_training_subset"] is True
    assert result["probe_checkpoint_provenance_verified"] is True
    assert result["fine_tuning_foundation_provenance_verified"] is True
    assert result["onnx_batch_1_and_3_parity_passed"] is True
    assert result["clinical_validation"] is False


def test_strict_simclr_package_rejects_incorrect_class_weight(tmp_path):
    package, data_root = _make_package(tmp_path)
    config_path = package / "fine-tuning-run" / "experiment_config.json"
    config = json.loads(config_path.read_text())
    config["class_weights"]["NORMAL"] *= 1.2
    _write_json(config_path, config)
    with pytest.raises(ValueError, match="inverse-frequency weighting"):
        validate_simclr_package(package, data_root)


def test_strict_simclr_package_rejects_classifier_from_different_foundation(tmp_path):
    package, data_root = _make_package(tmp_path)
    classifier_path = package / "fine-tuning-run" / "checkpoints" / "best_model.pt"
    payload = torch.load(classifier_path, map_location="cpu", weights_only=False)
    payload["foundation_metadata"]["foundation_checkpoint_sha256"] = "f" * 64
    torch.save(payload, classifier_path)
    metadata_path = package / "fine-tuning-run" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["checkpoint_sha256"] = hashlib.sha256(classifier_path.read_bytes()).hexdigest()
    metadata["foundation_metadata"] = payload["foundation_metadata"]
    _write_json(metadata_path, metadata)
    with pytest.raises(ValueError, match="not initialized from"):
        validate_simclr_package(package, data_root)


def test_strict_simclr_package_rejects_exploratory_evaluation_mislabeled_as_untouched(tmp_path):
    package, data_root = _make_package(tmp_path)
    path = package / "foundation-test-evaluation.json"
    evaluation = json.loads(path.read_text())
    evaluation["test_split_is_untouched_confirmatory_holdout"] = True
    _write_json(path, evaluation)
    with pytest.raises(ValueError, match="must not claim"):
        validate_simclr_package(package, data_root)


def test_strict_simclr_package_rejects_onnx_from_another_classifier(tmp_path):
    package, data_root = _make_package(tmp_path)
    path = package / "aurelis_simclr_finetuned.metadata.json"
    metadata = json.loads(path.read_text())
    metadata["checkpoint_sha256"] = "f" * 64
    _write_json(path, metadata)
    with pytest.raises(ValueError, match="does not identify"):
        validate_simclr_package(package, data_root)
