import hashlib
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from foundation_variants import (
    DINOVisionTransformer,
    FoundationViTEncoder,
    MaskedAutoencoderViT,
    dino_cross_view_loss,
    pretrain_dino,
    pretrain_mae,
)
from linear_probe import evaluate_linear_probe


def make_training_images(root, *, count=2):
    for label, color in (
        ("NORMAL", (35, 85, 125)),
        ("PNEUMONIA", (185, 85, 45)),
    ):
        folder = root / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            adjusted = tuple(min(255, value + index) for value in color)
            Image.new("RGB", (48, 48), adjusted).save(folder / f"{index}.jpg")


def test_mae_masks_patches_and_returns_finite_reconstruction_loss():
    model = MaskedAutoencoderViT(
        image_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=4,
        decoder_dim=32, decoder_depth=1, decoder_heads=4,
    )
    images = torch.randn(2, 3, 32, 32)
    loss, prediction, mask = model(images, mask_ratio=0.75)
    assert torch.isfinite(loss)
    assert prediction.shape == (2, 16, 8 * 8 * 3)
    assert mask.shape == (2, 16)
    assert torch.all(mask.sum(dim=1) == 12)
    loss.backward()


def test_mae_pretraining_saves_encoder_and_dataset_provenance(tmp_path):
    make_training_images(tmp_path)
    result = pretrain_mae(
        data_dir=tmp_path, output_dir=tmp_path / "mae-artifacts",
        epochs=1, batch_size=2, learning_rate=1e-4, mask_ratio=0.75,
        seed=11, device_override="cpu", image_size=32, patch_size=8,
        embed_dim=32, depth=1, num_heads=4, decoder_dim=32,
        decoder_depth=1, decoder_heads=4,
    )
    checkpoint_path = result["checkpoint"]
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert payload["format"] == "aurelis-vit-mae-v1"
    assert len(payload["dataset_fingerprint_sha256"]) == 64
    assert result["history"][0]["masked_reconstruction_loss"] > 0
    encoder = FoundationViTEncoder(**payload["encoder_config"])
    encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    digest = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    assert digest == result["checkpoint_sha256"]


def test_dino_cross_view_loss_is_finite_and_differentiable():
    model = DINOVisionTransformer(
        image_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=4,
        hidden_dim=32, bottleneck_dim=16, output_dim=24,
    )
    views = (torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32))
    student = model.student_forward(views)
    teacher = model.teacher_forward(views)
    loss = dino_cross_view_loss(student, teacher, model.center)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.student_encoder.parameters())
    assert all(p.grad is None for p in model.teacher_encoder.parameters())


def test_dino_pretraining_saves_ema_teacher_and_student(tmp_path):
    make_training_images(tmp_path)
    result = pretrain_dino(
        data_dir=tmp_path, output_dir=tmp_path / "dino-artifacts",
        epochs=1, batch_size=2, learning_rate=1e-4, seed=13,
        device_override="cpu", image_size=32, patch_size=8,
        embed_dim=32, depth=1, num_heads=4, hidden_dim=32,
        bottleneck_dim=16, output_dim=24,
    )
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    assert payload["format"] == "aurelis-vit-dino-v1"
    assert "encoder_state_dict" in payload
    assert "teacher_encoder_state_dict" in payload
    assert "student_head_state_dict" in payload
    assert "teacher_head_state_dict" in payload
    assert payload["center"].shape == (1, 24)
    assert result["history"][0]["cross_view_distillation_loss"] > 0


@pytest.mark.parametrize(
    "checkpoint_format, method",
    [
        ("aurelis-vit-mae-v1", "Masked Autoencoder (MAE-style)"),
        ("aurelis-vit-dino-v1", "DINO-inspired EMA teacher-student self-distillation"),
    ],
)
def test_linear_probe_loads_vit_foundation_checkpoint(tmp_path, checkpoint_format, method):
    data_dir = tmp_path / "dataset"
    make_training_images(data_dir, count=4)
    for label, color in (
        ("NORMAL", (40, 90, 130)),
        ("PNEUMONIA", (190, 90, 50)),
    ):
        folder = data_dir / "test" / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(2):
            adjusted = tuple(min(255, value + index) for value in color)
            Image.new("RGB", (48, 48), adjusted).save(folder / f"{index}.jpg")

    encoder = FoundationViTEncoder(
        image_size=224, patch_size=32, embed_dim=24, depth=1, num_heads=4,
    )
    checkpoint = tmp_path / "vit-foundation.pt"
    torch.save({
        "format": checkpoint_format,
        "method": method,
        "architecture": "Configurable Vision Transformer",
        "encoder_config": encoder.config(),
        "encoder_state_dict": encoder.state_dict(),
        "dataset_fingerprint_sha256": "d" * 64,
        "training_history": [{"epoch": 1}],
    }, checkpoint)
    result = evaluate_linear_probe(
        checkpoint, data_dir=data_dir, batch_size=2, seed=17,
        device_override="cpu", output_path=tmp_path / "probe.json",
    )
    assert result["architecture"] == "Configurable Vision Transformer"
    assert result["feature_dimension"] == 24
    assert result["foundation"]["foundation_format"] == checkpoint_format
    assert result["test_split_metrics"]["images"] == 4
