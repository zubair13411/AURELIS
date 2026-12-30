import json
import pytest
from PIL import Image

try:
    import torch
    import torch.nn as nn
except Exception as exc:
    pytest.skip(f"PyTorch training dependencies are not installed: {exc}", allow_module_level=True)

from data import make_loaders
from export_onnx import compare_logits
from prepare_dataset import export_dataset_to_imagefolder
from train import run_training
from training_utils import load_checkpoint, set_seed

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)
    def forward(self, values):
        return self.fc(values.mean(dim=(2, 3)))

def create_imagefolder(root):
    for split in ["train", "test"]:
        for class_name, color in [("NORMAL", (30, 80, 120)), ("PNEUMONIA", (190, 80, 50))]:
            folder = root / split / class_name
            folder.mkdir(parents=True, exist_ok=True)
            count = 4 if split == "train" else 2
            for index in range(count):
                Image.new("RGB", (48, 48), tuple(min(255, value + index) for value in color)).save(folder / f"{index}.jpg")

def test_seed_makes_torch_random_values_repeatable():
    set_seed(123)
    first = torch.rand(5)
    set_seed(123)
    second = torch.rand(5)
    assert torch.equal(first, second)

def test_data_loader_creates_stratified_train_validation_and_test(tmp_path):
    create_imagefolder(tmp_path / "chest_xray")
    train_dl, val_dl, test_dl, classes = make_loaders(
        data_dir=tmp_path / "chest_xray", batch_size=2, val_fraction=0.25, seed=7
    )
    assert classes == ["NORMAL", "PNEUMONIA"]
    assert len(train_dl.dataset) == 6 and len(val_dl.dataset) == 2 and len(test_dl.dataset) == 4
    batch, labels = next(iter(train_dl))
    assert tuple(batch.shape[1:]) == (3, 224, 224)
    assert labels.dtype == torch.int64

def test_data_loader_fails_when_dataset_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Expected ImageFolder"):
        make_loaders(data_dir=tmp_path / "missing")

def test_training_smoke_creates_checkpoint_and_metadata(tmp_path):
    data_dir = tmp_path / "dataset"
    create_imagefolder(data_dir)
    result = run_training(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1,
        batch_size=2, learning_rate=1e-3, val_fraction=0.25, seed=11,
        pretrained=False, run_id="smoke-run", model_factory=TinyNet, device_override="cpu",
    )
    run_dir = tmp_path / "artifacts" / "runs" / "smoke-run"
    checkpoint = load_checkpoint(result["checkpoint_path"])
    for path in ["checkpoints/best_model.pt", "experiment_config.json", "training_history.json", "metadata.json"]:
        assert (run_dir / path).is_file()
    assert (tmp_path / "artifacts" / "latest_run.json").is_file()
    assert checkpoint["architecture"] == "ResNet-18"
    assert checkpoint["classes"] == ["NORMAL", "PNEUMONIA"]
    meta = json.loads((run_dir / "metadata.json").read_text())
    assert meta["best_epoch"] == 1 and len(meta["checkpoint_sha256"]) == 64
    assert meta["class_weighting"] == "inverse_frequency_balanced"
    assert sum(meta["class_counts"].values()) == meta["train_images"]
    assert len(meta["training_dataset_fingerprint_sha256"]) == 64
    assert meta["seed"] == 11
    assert checkpoint["class_weighting"] == "inverse_frequency_balanced"
    assert checkpoint["class_counts"] == list(meta["class_counts"].values())
    assert len(checkpoint["training_dataset_fingerprint_sha256"]) == 64
    history = json.loads((run_dir / "training_history.json").read_text())
    assert len(history["train_loss"]) == 1 and len(history["val_loss"]) == 1

def test_training_can_resume_and_continue_history(tmp_path):
    data_dir = tmp_path / "dataset"
    create_imagefolder(data_dir)
    first = run_training(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1,
        batch_size=2, val_fraction=0.25, seed=19, pretrained=False,
        run_id="first-run", model_factory=TinyNet, device_override="cpu",
    )
    resumed = run_training(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1,
        batch_size=2, val_fraction=0.25, seed=19, pretrained=False,
        run_id="resumed-run", resume_from=first["checkpoint_path"],
        model_factory=TinyNet, device_override="cpu",
    )
    history = json.loads((tmp_path / "artifacts" / "runs" / "resumed-run" / "training_history.json").read_text())
    assert len(history["train_loss"]) == 2
    assert resumed["metadata"]["resumed_from"] == first["checkpoint_path"]

def test_training_refuses_to_overwrite_an_existing_run_id(tmp_path):
    data_dir = tmp_path / "dataset"
    create_imagefolder(data_dir)
    kwargs = dict(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1, batch_size=2,
        val_fraction=0.25, pretrained=False, run_id="same-run",
        model_factory=TinyNet, device_override="cpu",
    )
    run_training(**kwargs)
    with pytest.raises(FileExistsError):
        run_training(**kwargs)

def test_onnx_parity_comparison_accepts_close_logits():
    import numpy as np
    result = compare_logits(np.array([[1.0, 2.0]]), np.array([[1.00001, 2.00001]]))
    assert result["passed"] is True and result["max_absolute_error"] == pytest.approx(1e-5)

def test_onnx_parity_comparison_rejects_mismatch():
    import numpy as np
    with pytest.raises(RuntimeError, match="parity check failed"):
        compare_logits(np.array([[0.0, 1.0]]), np.array([[0.0, 1.2]]))

def test_dataset_export_materializes_splits_and_citation(tmp_path):
    class LabelFeature:
        names = ["NORMAL", "PNEUMONIA"]
    class Split(list):
        features = {"label": LabelFeature()}
    dataset = {
        "train": Split([
            {"image": Image.new("RGB", (32, 32), (30, 50, 70)), "label": 0},
            {"image": Image.new("RGB", (32, 32), (200, 80, 60)), "label": 1},
        ]),
        "test": Split([
            {"image": Image.new("RGB", (32, 32), (40, 60, 80)), "label": 0},
            {"image": Image.new("RGB", (32, 32), (210, 70, 50)), "label": 1},
        ]),
        "validation": Split([{"image": Image.new("RGB", (32, 32), (60, 80, 100)), "label": 0}]),
    }
    output = tmp_path / "data" / "chest_xray"
    metadata = export_dataset_to_imagefolder(dataset, output)
    assert (output / "train" / "NORMAL").is_dir()
    assert (output / "test" / "PNEUMONIA").is_dir()
    assert metadata["license"] == "cc-by-4.0"
    assert metadata["counts"]["train"]["PNEUMONIA"] == 1
    assert (output / "dataset_metadata.json").is_file()

def test_dataset_export_refuses_overwrite_by_default(tmp_path):
    class LabelFeature:
        names = ["NORMAL", "PNEUMONIA"]
    class Split(list):
        features = {"label": LabelFeature()}
    dataset = {"train": Split([]), "test": Split([])}
    output = tmp_path / "data"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        export_dataset_to_imagefolder(dataset, output)
    assert (output / "keep.txt").read_text() == "keep"


def test_resume_preserves_previous_best_checkpoint_when_new_epoch_does_not_improve(tmp_path):
    data_dir = tmp_path / "dataset"
    create_imagefolder(data_dir)
    first = run_training(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1,
        batch_size=2, val_fraction=0.25, seed=29, pretrained=False,
        run_id="resume-source", model_factory=TinyNet, device_override="cpu",
    )
    payload = load_checkpoint(first["checkpoint_path"])
    payload["best_validation_loss"] = -1.0
    forced_checkpoint = tmp_path / "forced-best.pt"
    torch.save(payload, forced_checkpoint)
    resumed = run_training(
        data_dir=data_dir, output_dir=tmp_path / "artifacts", epochs=1,
        batch_size=2, val_fraction=0.25, seed=29, pretrained=False,
        run_id="resume-no-improvement", resume_from=forced_checkpoint,
        model_factory=TinyNet, device_override="cpu",
    )
    checkpoint_path = tmp_path / "artifacts" / "runs" / "resume-no-improvement" / "checkpoints" / "best_model.pt"
    assert checkpoint_path.is_file()
    preserved = load_checkpoint(checkpoint_path)
    assert preserved["best_validation_loss"] == -1.0
    assert resumed["metadata"]["checkpoint_sha256"]


def test_real_resnet18_onnx_export_checks_dynamic_batch_parity(tmp_path):
    import onnx
    import onnxruntime as ort
    from model import build_model
    from export_onnx import export_checkpoint_to_onnx

    set_seed(101)
    model = build_model(num_classes=2, pretrained=False).cpu().eval()
    checkpoint_path = tmp_path / "synthetic-resnet18.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "architecture": "ResNet-18",
        "classes": ["NORMAL", "PNEUMONIA"],
        "image_size": 224,
        "epoch": 1,
    }, checkpoint_path)
    output_path = tmp_path / "synthetic-resnet18.onnx"
    metadata = export_checkpoint_to_onnx(checkpoint_path, output_path)

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    assert output_path.is_file() and output_path.stat().st_size > 1_000_000
    assert session.get_inputs()[0].shape[0] == "batch_size"
    assert [item["batch_size"] for item in metadata["parity_checks"]] == [1, 3]
    assert all(item["passed"] for item in metadata["parity_checks"])
