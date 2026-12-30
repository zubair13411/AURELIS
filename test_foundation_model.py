import pytest
from PIL import Image

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from foundation_model import (
    SimCLRResNet18,
    TwoViewTransform,
    UnlabelledImageFolder,
    nt_xent_loss,
    pretrain_foundation,
)
from model import build_model, load_foundation_encoder


def make_train_images(root):
    for label, color in [("NORMAL", (40, 80, 120)), ("PNEUMONIA", (180, 90, 50))]:
        folder = root / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            Image.new("RGB", (64, 64), tuple(min(255, c + i) for c in color)).save(folder / f"{i}.jpg")


def test_nt_xent_is_finite_and_differentiable():
    z1 = F.normalize(torch.randn(4, 16, requires_grad=True), dim=1)
    z2 = F.normalize(torch.randn(4, 16, requires_grad=True), dim=1)
    loss = nt_xent_loss(z1, z2, temperature=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    assert z1.grad_fn is not None


@pytest.mark.parametrize("temperature", [0, -0.1, 1.1])
def test_nt_xent_rejects_invalid_temperature(temperature):
    z = torch.randn(2, 8)
    with pytest.raises(ValueError, match="temperature"):
        nt_xent_loss(z, z, temperature)


def test_nt_xent_rejects_single_sample_batch():
    z = torch.randn(1, 8)
    with pytest.raises(ValueError, match="at least two"):
        nt_xent_loss(z, z)


def test_unlabelled_dataset_discards_labels_and_builds_two_views(tmp_path):
    make_train_images(tmp_path)
    dataset = UnlabelledImageFolder(tmp_path / "train", transform=TwoViewTransform())
    first, second = dataset[0]
    assert len(dataset) == 4
    assert first.shape == second.shape == (3, 224, 224)
    assert not torch.equal(first, second)


def test_simclr_pretraining_writes_encoder_and_provenance(tmp_path):
    make_train_images(tmp_path)
    result = pretrain_foundation(
        data_dir=tmp_path,
        output_dir=tmp_path / "artifacts",
        epochs=1,
        batch_size=2,
        learning_rate=1e-4,
        seed=7,
        device_override="cpu",
    )
    checkpoint = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    assert checkpoint["format"] == "aurelis-simclr-resnet18-v1"
    assert checkpoint["method"] == "SimCLR with NT-Xent"
    assert len(checkpoint["dataset_fingerprint_sha256"]) == 64
    assert result["history"][0]["nt_xent_loss"] > 0
    assert (tmp_path / "artifacts" / "foundation_metadata.json").is_file()


def test_foundation_encoder_loads_into_classifier_and_rejects_bad_format(tmp_path):
    source = SimCLRResNet18()
    checkpoint_path = tmp_path / "foundation.pt"
    torch.save({
        "format": "aurelis-simclr-resnet18-v1",
        "architecture": "ResNet-18",
        "method": "SimCLR with NT-Xent",
        "encoder_state_dict": source.encoder.state_dict(),
        "dataset_fingerprint_sha256": "a" * 64,
        "epochs": 1,
    }, checkpoint_path)
    target = build_model(pretrained=False)
    metadata = load_foundation_encoder(target, checkpoint_path)
    assert metadata["foundation_method"] == "SimCLR with NT-Xent"
    assert torch.equal(target.conv1.weight, source.encoder.conv1.weight)

    invalid = tmp_path / "invalid.pt"
    torch.save({"format": "unknown"}, invalid)
    with pytest.raises(ValueError, match="Unsupported"):
        load_foundation_encoder(target, invalid)
