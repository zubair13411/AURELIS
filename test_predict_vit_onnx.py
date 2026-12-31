import hashlib
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from predict_vit_onnx import predict_vit_onnx, load_vit_onnx_session


def make_model(tmp_path):
    image_size = 32
    input_info = helper.make_tensor_value_info(
        "images", TensorProto.FLOAT, ["batch", 3, image_size, image_size]
    )
    output_info = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", 2]
    )
    weights = numpy_helper.from_array(
        np.asarray([[0.3, -0.2], [0.1, 0.4], [-0.15, 0.2]], dtype=np.float32),
        name="weights",
    )
    bias = numpy_helper.from_array(
        np.asarray([0.05, -0.05], dtype=np.float32), name="bias"
    )
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["features"], axis=1),
        helper.make_node("Gemm", ["features", "weights", "bias"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "aurelis-vit-test", [input_info], [output_info], [weights, bias]
    )
    model = helper.make_model(
        graph,
        producer_name="AURELIS test fixture",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    model_path = tmp_path / "tiny-vit.onnx"
    onnx.save(model, model_path)

    metadata = {
        "format": "aurelis-vit-onnx-v1",
        "onnx_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "architecture": "Vision Transformer",
        "encoder_config": {"image_size": image_size},
        "classes": ["NORMAL", "PNEUMONIA"],
        "foundation_metadata": {
            "foundation_format": "aurelis-vit-mae-v1",
            "foundation_method": "Masked Autoencoder (MAE-style)",
        },
        "input": {
            "name": "images",
            "shape": ["batch", 3, image_size, image_size],
            "dtype": "float32",
        },
        "output": {"name": "logits", "shape": ["batch", 2], "dtype": "float32"},
        "dynamic_batch": True,
        "onnx_graph_valid": True,
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "parity": {"1": {"passed": True}, "3": {"passed": True}},
        "research_only": True,
        "clinical_validation": False,
    }
    metadata_path = tmp_path / "tiny-vit.metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, metadata_path


def test_onnx_vit_prediction_checks_provenance_and_returns_probabilities(tmp_path):
    model_path, metadata_path = make_model(tmp_path)
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (40, 30), (120, 90, 70)).save(image_path)

    result = predict_vit_onnx(image_path, model_path, metadata_path)

    assert result["predicted_class"] in {"NORMAL", "PNEUMONIA"}
    assert set(result["class_probabilities"]) == {"NORMAL", "PNEUMONIA"}
    assert sum(result["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0 <= result["confidence"] <= 1
    assert result["research_only"] is True
    assert result["clinical_validation"] is False
    assert "probability table" in result["summary"].lower()


def test_onnx_vit_prediction_rejects_hash_mismatch(tmp_path):
    model_path, metadata_path = make_model(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["onnx_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_vit_onnx_session(model_path, metadata_path)


def test_onnx_vit_prediction_rejects_non_clinical_designation_mismatch(tmp_path):
    model_path, metadata_path = make_model(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["clinical_validation"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="research-only, non-clinical"):
        load_vit_onnx_session(model_path, metadata_path)


def test_onnx_vit_prediction_rejects_missing_batch_parity(tmp_path):
    model_path, metadata_path = make_model(tmp_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["parity"]["3"]["passed"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="batch-1 and batch-3"):
        load_vit_onnx_session(model_path, metadata_path)


def test_onnx_vit_prediction_rejects_corrupt_image(tmp_path):
    model_path, metadata_path = make_model(tmp_path)
    image_path = tmp_path / "corrupt.png"
    image_path.write_bytes(b"not an image")

    with pytest.raises(ValueError, match="Could not read input image"):
        predict_vit_onnx(image_path, model_path, metadata_path)
