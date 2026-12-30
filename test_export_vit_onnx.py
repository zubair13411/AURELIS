import pytest
from pathlib import Path

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from foundation_variants import FoundationViTEncoder
from train_vit import ViTBinaryClassifier
from export_onnx_vit import export_vit_onnx


def test_vit_onnx_export_validates_dynamic_batch_parity(tmp_path):
    encoder = FoundationViTEncoder(
        image_size=32, patch_size=8, embed_dim=32, depth=1, num_heads=4
    )
    model = ViTBinaryClassifier(encoder, num_classes=2)
    checkpoint = tmp_path / "vit-classifier.pt"
    torch.save(
        {
            "format": "aurelis-vit-classifier-v1",
            "architecture": "Vision Transformer",
            "classes": ["NORMAL", "PNEUMONIA"],
            "encoder_config": encoder.config(),
            "model_state_dict": model.state_dict(),
            "foundation_metadata": {
                "foundation_format": "aurelis-vit-mae-v1",
                "foundation_method": "Masked Autoencoder (MAE-style)",
            },
        },
        checkpoint,
    )
    output = tmp_path / "vit-classifier.onnx"
    metadata_path = tmp_path / "vit-classifier.metadata.json"

    result = export_vit_onnx(
        checkpoint, output, metadata_path=metadata_path, tolerance=1e-4
    )

    assert onnx.load(str(output)).graph
    assert result["dynamic_batch"] is True
    assert result["onnx_graph_valid"] is True
    assert result["parity"]["1"]["passed"] is True
    assert result["parity"]["3"]["passed"] is True
    assert result["maximum_absolute_error"] <= 1e-4
    assert Path(metadata_path).is_file()
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[0] == "batch"
