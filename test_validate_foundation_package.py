import hashlib
import json

import pytest
import torch

from validate_foundation_package import validate_foundation_package


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_package(root):
    method = "mae"
    foundation = root / "aurelis_vit_mae.pt"
    torch.save(
        {
            "format": "aurelis-vit-mae-v1",
            "encoder_state_dict": {"weight": torch.ones(1)},
            "dataset_fingerprint_sha256": "a" * 64,
            "training_history": [{"epoch": 1, "masked_reconstruction_loss": 0.25}],
        },
        foundation,
    )
    foundation_digest = hashlib.sha256(foundation.read_bytes()).hexdigest()
    _write_json(root / "aurelis_vit_mae_metadata.json", {"checkpoint_sha256": foundation_digest})

    _write_json(
        root / "aurelis_vit_mae_linear_probe.json",
        {
            "foundation": {"foundation_format": "aurelis-vit-mae-v1"},
            "test_split_metrics": {"images": 10},
            "knn_test_split_metrics": {"images": 10},
            "test_split_is_untouched_confirmatory_holdout": False,
            "protocol": "This test split is exploratory and not an untouched confirmatory holdout.",
            "training_embedding_diagnostics": {"images": 100},
        },
    )
    classifier = root / "finetuning-run" / "checkpoints" / "best_model.pt"
    classifier.parent.mkdir(parents=True)
    classifier.write_bytes(b"classifier-checkpoint")
    classifier_digest = hashlib.sha256(classifier.read_bytes()).hexdigest()
    _write_json(
        root / "finetuning-run" / "training_metadata.json",
        {
            "foundation": {"foundation_format": "aurelis-vit-mae-v1"},
            "test_split_metrics": {"images": 10},
            "test_split_is_untouched_confirmatory_holdout": False,
            "protocol": "Test-split results are exploratory.",
            "checkpoint_sha256": classifier_digest,
        },
    )

    onnx = root / "aurelis_vit_mae_finetuned.onnx"
    onnx.write_bytes(b"onnx-file")
    _write_json(
        root / "aurelis_vit_mae_finetuned.metadata.json",
        {
            "format": "aurelis-vit-onnx-v1",
            "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
            "parity": {"1": {"passed": True}, "3": {"passed": True}},
        },
    )
    _write_json(root / "dataset_metadata.json", {"dataset": "public pinned set"})


def test_validate_foundation_package_accepts_matching_provenance_and_parity(tmp_path):
    _make_package(tmp_path)
    result = validate_foundation_package(tmp_path, "mae")
    assert result["validated"] is True
    assert result["probe_protocol_valid"] is True
    assert result["finetuning_protocol_valid"] is True
    assert result["onnx_batch_1_and_3_parity_passed"] is True
    assert result["clinical_validation"] is False


def test_validate_foundation_package_rejects_hash_mismatch(tmp_path):
    _make_package(tmp_path)
    _write_json(tmp_path / "aurelis_vit_mae_metadata.json", {"checkpoint_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256"):
        validate_foundation_package(tmp_path, "mae")


def test_validate_foundation_package_rejects_untouched_test_claim(tmp_path):
    _make_package(tmp_path)
    path = tmp_path / "aurelis_vit_mae_linear_probe.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["test_split_is_untouched_confirmatory_holdout"] = True
    _write_json(path, data)
    with pytest.raises(ValueError, match="must not claim"):
        validate_foundation_package(tmp_path, "mae")


def test_validate_foundation_package_rejects_missing_onnx_batch_parity(tmp_path):
    _make_package(tmp_path)
    path = tmp_path / "aurelis_vit_mae_finetuned.metadata.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parity"]["3"]["passed"] = False
    _write_json(path, data)
    with pytest.raises(ValueError, match="batch-1 and batch-3"):
        validate_foundation_package(tmp_path, "mae")
