import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from foundation_model import SimCLRResNet18
from linear_probe import evaluate_linear_probe


def make_dataset(root):
    for split in ("train", "test"):
        for label, color in (("NORMAL", (35, 85, 125)), ("PNEUMONIA", (185, 85, 45))):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            count = 4 if split == "train" else 2
            for index in range(count):
                Image.new("RGB", (48, 48), tuple(min(255, c + index) for c in color)).save(folder / f"{index}.jpg")


def test_linear_probe_fits_only_training_embeddings_and_reports_test_metrics(tmp_path):
    make_dataset(tmp_path / "dataset")
    model = SimCLRResNet18()
    checkpoint = tmp_path / "foundation.pt"
    torch.save({
        "format": "aurelis-simclr-resnet18-v1",
        "architecture": "ResNet-18",
        "method": "SimCLR with NT-Xent",
        "encoder_state_dict": model.encoder.state_dict(),
        "dataset_fingerprint_sha256": "b" * 64,
        "epochs": 1,
    }, checkpoint)
    output = tmp_path / "linear-probe.json"
    result = evaluate_linear_probe(
        checkpoint,
        data_dir=tmp_path / "dataset",
        batch_size=2,
        seed=13,
        device_override="cpu",
        output_path=output,
    )
    assert result["feature_dimension"] == 512
    assert result["training_images"] == 6
    assert result["training_embedding_diagnostics"]["images"] == 6
    assert result["training_embedding_diagnostics"]["feature_dimension"] == 512
    assert result["training_embedding_diagnostics"]["effective_rank"] > 0
    assert "training embeddings" in result["training_embedding_diagnostics"]["protocol"]
    assert result["validation_metrics"]["images"] == 2
    assert result["test_split_metrics"]["images"] == 4
    assert result["knn_validation_metrics"]["images"] == 2
    assert result["knn_test_split_metrics"]["images"] == 4
    assert "fitted only on the internal training split" in result["protocol"]
    assert result["test_split_is_untouched_confirmatory_holdout"] is False
    assert "not an" in result["protocol"] and "untouched confirmatory holdout" in result["protocol"]
    assert output.is_file()
