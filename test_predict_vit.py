import hashlib
import json

import pytest
import torch
from PIL import Image

from config import CLASS_NAMES
from foundation_variants import FoundationViTEncoder
from train_vit import ViTBinaryClassifier
from predict_vit import predict_vit, load_vit_model


def make_vit_checkpoint(tmp_path):
    run_dir = tmp_path / "run-001"
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    encoder = FoundationViTEncoder(
        image_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=4
    )
    model = ViTBinaryClassifier(encoder, num_classes=2)
    checkpoint_path = checkpoints / "best_model.pt"
    torch.save(
        {
            "format": "aurelis-vit-classifier-v1",
            "architecture": "Vision Transformer",
            "classes": CLASS_NAMES,
            "encoder_config": encoder.config(),
            "model_state_dict": model.state_dict(),
            "foundation_metadata": {
                "foundation_format": "aurelis-vit-mae-v1",
                "foundation_method": "Masked Autoencoder (MAE-style)",
            },
            "research_only": True,
        },
        checkpoint_path,
    )
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    metadata_path = run_dir / "training_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "experiment_type": "supervised_vit_foundation_finetuning",
                "run_id": "run-001",
                "architecture": "Vision Transformer",
                "foundation": {
                    "foundation_format": "aurelis-vit-mae-v1",
                    "foundation_method": "Masked Autoencoder (MAE-style)",
                },
                "checkpoint_sha256": digest,
                "research_only": True,
                "clinical_validation": False,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_path, metadata_path


def test_vit_prediction_verifies_provenance_and_returns_probabilities(tmp_path):
    checkpoint_path, _ = make_vit_checkpoint(tmp_path)
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (40, 40), (120, 90, 70)).save(image_path)

    result = predict_vit(image_path, checkpoint_path)

    assert result["predicted_class"] in CLASS_NAMES
    assert set(result["class_probabilities"]) == set(CLASS_NAMES)
    assert sum(result["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0 <= result["confidence"] <= 1
    assert result["research_only"] is True
    assert result["clinical_validation"] is False
    assert len(result["checkpoint_sha256"]) == 64
    assert "not validated" in result["warning"].lower()


def test_vit_prediction_rejects_checkpoint_hash_mismatch(tmp_path):
    checkpoint_path, metadata_path = make_vit_checkpoint(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["checkpoint_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_vit_model(checkpoint_path)


def test_vit_prediction_rejects_corrupt_image(tmp_path):
    checkpoint_path, _ = make_vit_checkpoint(tmp_path)
    corrupt_image = tmp_path / "corrupt.png"
    corrupt_image.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Could not read input image"):
        predict_vit(corrupt_image, checkpoint_path)


def test_vit_prediction_rejects_metadata_claiming_clinical_validation(tmp_path):
    checkpoint_path, metadata_path = make_vit_checkpoint(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["clinical_validation"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="research-only, non-clinical"):
        load_vit_model(checkpoint_path)
