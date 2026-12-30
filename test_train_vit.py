import hashlib
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from foundation_variants import FoundationViTEncoder
from train_vit import _load_foundation_encoder, run_vit_finetuning


def make_dataset(root):
    for split in ("train", "test"):
        for label, color in (
            ("NORMAL", (35, 85, 125)),
            ("PNEUMONIA", (185, 85, 45)),
        ):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            count = 4 if split == "train" else 2
            for index in range(count):
                adjusted = tuple(min(255, value + index) for value in color)
                Image.new("RGB", (48, 48), adjusted).save(folder / f"{index}.jpg")


@pytest.mark.parametrize(
    "checkpoint_format,method",
    [
        ("aurelis-vit-mae-v1", "Masked Autoencoder (MAE-style)"),
        ("aurelis-vit-dino-v1", "DINO-inspired EMA teacher-student self-distillation"),
    ],
)
def test_vit_finetuning_initializes_from_foundation_encoder(
    tmp_path, checkpoint_format, method
):
    data_dir = tmp_path / "dataset"
    make_dataset(data_dir)
    encoder = FoundationViTEncoder(
        image_size=224, patch_size=32, embed_dim=24, depth=1, num_heads=4
    )
    foundation_path = tmp_path / f"{checkpoint_format}.pt"
    torch.save(
        {
            "format": checkpoint_format,
            "method": method,
            "architecture": "Configurable Vision Transformer",
            "encoder_config": encoder.config(),
            "encoder_state_dict": encoder.state_dict(),
            "dataset_fingerprint_sha256": "e" * 64,
            "training_history": [{"epoch": 1}],
        },
        foundation_path,
    )

    loaded, provenance = _load_foundation_encoder(foundation_path)
    assert loaded.config() == encoder.config()
    assert provenance["foundation_format"] == checkpoint_format

    result = run_vit_finetuning(
        foundation_path,
        data_dir=data_dir,
        output_dir=tmp_path / "outputs",
        epochs=1,
        batch_size=2,
        learning_rate=1e-4,
        val_fraction=0.25,
        seed=19,
        run_id=f"vit-transfer-{checkpoint_format.split('-')[-1]}",
        device_override="cpu",
    )
    metadata = result["metadata"]
    assert metadata["experiment_type"] == "supervised_vit_foundation_finetuning"
    assert metadata["foundation"]["foundation_format"] == checkpoint_format
    assert metadata["training_images"] == 6
    assert metadata["test_split_metrics"]["images"] == 4
    assert metadata["best_epoch"] == 1
    assert metadata["test_split_is_untouched_confirmatory_holdout"] is False
    assert "exploratory" in metadata["protocol"]
    checkpoint = torch.load(
        result["checkpoint_path"], map_location="cpu", weights_only=False
    )
    assert checkpoint["format"] == "aurelis-vit-classifier-v1"
    assert checkpoint["foundation_metadata"]["foundation_format"] == checkpoint_format
    assert hashlib.sha256(Path(result["checkpoint_path"]).read_bytes()).hexdigest() == metadata["checkpoint_sha256"]


def test_vit_finetuning_rejects_unsupported_foundation_format(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"format": "unknown"}, checkpoint)
    with pytest.raises(ValueError, match="Unsupported ViT foundation checkpoint"):
        _load_foundation_encoder(checkpoint)
