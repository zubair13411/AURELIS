import hashlib
import json

import pytest
import torch

from foundation_model import UnlabelledImageFolder, dataset_fingerprint
from validate_foundation_package import validate_foundation_package


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_package(root, data_dir):
    for label in ("NORMAL", "PNEUMONIA"):
        folder = data_dir / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(2):
            (folder / f"{index}.jpg").write_bytes(f"{label}-{index}".encode())
    dataset = UnlabelledImageFolder(data_dir / "train")
    fingerprint = dataset_fingerprint(dataset.paths, dataset.root)

    foundation = root / "aurelis_vit_mae.pt"
    torch.save(
        {
            "format": "aurelis-vit-mae-v1",
            "method": "Masked Autoencoder (MAE-style)",
            "encoder_state_dict": {"weight": torch.ones(1)},
            "dataset_fingerprint_sha256": fingerprint,
            "training_history": [{"epoch": 1, "masked_reconstruction_loss": 0.25}],
            "seed": 42,
        },
        foundation,
    )
    foundation_digest = hashlib.sha256(foundation.read_bytes()).hexdigest()
    _write_json(
        root / "aurelis_vit_mae_metadata.json",
        {
            "checkpoint_sha256": foundation_digest,
            "dataset_fingerprint_sha256": fingerprint,
            "method": "Masked Autoencoder (MAE-style)",
            "images_available": 4,
            "epochs": 1,
        },
    )

    _write_json(
        root / "aurelis_vit_mae_linear_probe.json",
        {
            "foundation": {
                "foundation_format": "aurelis-vit-mae-v1",
                "foundation_checkpoint_sha256": foundation_digest,
                "dataset_fingerprint_sha256": fingerprint,
            },
            "class_order": ["NORMAL", "PNEUMONIA"],
            "seed": 42,
            "training_images": 4,
            "validation_metrics": {"images": 2, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "knn_validation_metrics": {"images": 2, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "test_split_metrics": {"images": 10, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "knn_test_split_metrics": {"images": 10, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "test_split_is_untouched_confirmatory_holdout": False,
            "protocol": "The test split is exploratory. Test results must not be used for model or hyperparameter selection.",
            "training_embedding_diagnostics": {"images": 4, "effective_rank": 1.0},
            "research_only": True,
        },
    )

    subset_fingerprint = "b" * 64
    classifier = root / "finetuning-run" / "checkpoints" / "best_model.pt"
    classifier.parent.mkdir(parents=True)
    classifier_payload = {
        "format": "aurelis-vit-classifier-v1",
        "classes": ["NORMAL", "PNEUMONIA"],
        "foundation_metadata": {
            "foundation_checkpoint_sha256": foundation_digest,
            "foundation_dataset_fingerprint_sha256": fingerprint,
            "foundation_format": "aurelis-vit-mae-v1",
        },
        "training_dataset_fingerprint_sha256": subset_fingerprint,
        "seed": 42,
    }
    torch.save(classifier_payload, classifier)
    classifier_digest = hashlib.sha256(classifier.read_bytes()).hexdigest()
    _write_json(
        root / "finetuning-run" / "training_metadata.json",
        {
            "foundation": classifier_payload["foundation_metadata"],
            "classes": ["NORMAL", "PNEUMONIA"],
            "seed": 42,
            "training_dataset_fingerprint_sha256": subset_fingerprint,
            "test_split_metrics": {"images": 10, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "validation_metrics": {"images": 2, "accuracy": 0.5, "balanced_accuracy": 0.5},
            "test_split_is_untouched_confirmatory_holdout": False,
            "protocol": "Checkpoint selected by validation loss. Test-split results are exploratory.",
            "checkpoint_sha256": classifier_digest,
            "research_only": True,
            "clinical_validation": False,
            "epochs_requested": 1,
            "best_epoch": 1,
            "best_validation_loss": 0.5,
            "history": [{
                "epoch": 1, "train_loss": 0.5, "validation_loss": 0.5,
                "validation_balanced_accuracy": 0.5,
            }],
        },
    )

    onnx = root / "aurelis_vit_mae_finetuned.onnx"
    onnx.write_bytes(b"onnx-file")
    _write_json(
        root / "aurelis_vit_mae_finetuned.metadata.json",
        {
            "format": "aurelis-vit-onnx-v1",
            "checkpoint_sha256": classifier_digest,
            "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
            "dynamic_batch": True,
            "onnx_graph_valid": True,
            "runtime": "ONNX Runtime CPUExecutionProvider",
            "parity": {"1": {"passed": True}, "3": {"passed": True}},
        },
    )
    _write_json(
        root / "dataset_metadata.json",
        {"dataset": "public pinned set", "counts": {"train": {"NORMAL": 2, "PNEUMONIA": 2}}},
    )
    return data_dir


def test_validate_foundation_package_accepts_matching_provenance_and_parity(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    result = validate_foundation_package(tmp_path, "mae", data_dir=data_dir)
    assert result["validated"] is True
    assert result["probe_protocol_valid"] is True
    assert result["finetuning_protocol_valid"] is True
    assert result["onnx_batch_1_and_3_parity_passed"] is True
    assert result["clinical_validation"] is False
    assert result["training_dataset_verified_against_prepared_images"] is True
    assert result["probe_checkpoint_provenance_verified"] is True
    assert result["finetuning_foundation_provenance_verified"] is True
    assert result["training_images_available"] == 4


def test_strict_validation_requires_prepared_data(tmp_path):
    _make_package(tmp_path, tmp_path / "dataset")
    with pytest.raises(ValueError, match="requires --data-dir"):
        validate_foundation_package(tmp_path, "mae")


def test_validate_foundation_package_rejects_hash_mismatch(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    _write_json(tmp_path / "aurelis_vit_mae_metadata.json", {"checkpoint_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_untouched_test_claim(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "aurelis_vit_mae_linear_probe.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["test_split_is_untouched_confirmatory_holdout"] = True
    _write_json(path, data)
    with pytest.raises(ValueError, match="must not claim"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_missing_onnx_batch_parity(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "aurelis_vit_mae_finetuned.metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parity"]["3"]["passed"] = False
    _write_json(path, data)
    with pytest.raises(ValueError, match="batch-1 and batch-3"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_training_data_fingerprint_mismatch(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    image_path = data_dir / "train" / "NORMAL" / "0.jpg"
    image_path.write_bytes(b"modified-after-pretraining")
    with pytest.raises(ValueError, match="fingerprint does not match"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_onnx_from_different_classifier(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "aurelis_vit_mae_finetuned.metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["checkpoint_sha256"] = "f" * 64
    _write_json(path, data)
    with pytest.raises(ValueError, match="does not match the fine-tuned classifier"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_probe_from_different_checkpoint(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "aurelis_vit_mae_linear_probe.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["foundation"]["foundation_checkpoint_sha256"] = "f" * 64
    _write_json(path, report)
    with pytest.raises(ValueError, match="exact foundation checkpoint"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_finetune_from_different_checkpoint(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "finetuning-run" / "training_metadata.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["foundation"]["foundation_checkpoint_sha256"] = "f" * 64
    _write_json(path, report)
    with pytest.raises(ValueError, match="exact foundation checkpoint"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)


def test_validate_foundation_package_rejects_epoch_history_mismatch(tmp_path):
    data_dir = _make_package(tmp_path, tmp_path / "dataset")
    path = tmp_path / "aurelis_vit_mae_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["epochs"] = 5
    _write_json(path, metadata)
    with pytest.raises(ValueError, match="epoch count"):
        validate_foundation_package(tmp_path, "mae", data_dir=data_dir)
