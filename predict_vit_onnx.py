"""Research-only inference from a provenance-verified AURELIS ViT ONNX artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError


CLASS_NAMES = ("NORMAL", "PNEUMONIA")
SUPPORTED_FOUNDATIONS = {"aurelis-vit-mae-v1", "aurelis-vit-dino-v1"}


def _read_metadata(path: str | Path) -> dict:
    metadata_path = Path(path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read ViT ONNX metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("ViT ONNX metadata must be a JSON object.")
    return metadata


def load_vit_onnx_session(
    model_path: str | Path,
    metadata_path: str | Path,
) -> tuple[ort.InferenceSession, dict]:
    path = Path(model_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"ViT ONNX model not found or empty: {path}")
    metadata = _read_metadata(metadata_path)

    if metadata.get("format") != "aurelis-vit-onnx-v1":
        raise ValueError("Unsupported AURELIS ViT ONNX metadata format.")
    if metadata.get("research_only") is not True or metadata.get("clinical_validation") is not False:
        raise ValueError("ViT ONNX metadata must explicitly identify research-only, non-clinical status.")
    if metadata.get("onnx_graph_valid") is not True or metadata.get("dynamic_batch") is not True:
        raise ValueError("ONNX metadata does not confirm a valid dynamic-batch model.")
    if metadata.get("runtime") != "ONNX Runtime CPUExecutionProvider":
        raise ValueError("ONNX Runtime CPU validation metadata is missing.")

    classes = metadata.get("classes")
    if classes != list(CLASS_NAMES):
        raise ValueError(f"ONNX class order must be {list(CLASS_NAMES)}, got {classes}.")
    foundation = metadata.get("foundation_metadata")
    if not isinstance(foundation, dict) or foundation.get("foundation_format") not in SUPPORTED_FOUNDATIONS:
        raise ValueError("ONNX export has no supported MAE/DINO foundation provenance.")

    parity = metadata.get("parity")
    if not isinstance(parity, dict) or not all(
        isinstance(parity.get(size), dict) and parity[size].get("passed") is True
        for size in ("1", "3")
    ):
        raise ValueError("ONNX batch-1 and batch-3 parity checks must both be recorded as passed.")

    actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("onnx_sha256") != actual_digest:
        raise ValueError("ViT ONNX SHA-256 does not match its export metadata.")

    input_meta = metadata.get("input")
    output_meta = metadata.get("output")
    encoder_config = metadata.get("encoder_config")
    if not isinstance(input_meta, dict) or not isinstance(output_meta, dict):
        raise ValueError("ONNX input/output metadata is missing.")
    if not isinstance(encoder_config, dict):
        raise ValueError("ONNX encoder configuration is missing.")
    image_size = encoder_config.get("image_size")
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError("ONNX metadata contains an invalid image size.")
    if input_meta.get("shape") != ["batch", 3, image_size, image_size]:
        raise ValueError("ONNX input shape is inconsistent with encoder configuration.")
    if input_meta.get("dtype") != "float32" or output_meta.get("dtype") != "float32":
        raise ValueError("ONNX input and output must use float32 tensors.")
    if output_meta.get("shape") != ["batch", len(CLASS_NAMES)]:
        raise ValueError("ONNX output shape is inconsistent with the class metadata.")

    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"ONNX Runtime could not load the ViT model: {exc}") from exc
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("ViT ONNX model must expose exactly one input and one output.")
    if inputs[0].name != input_meta.get("name") or outputs[0].name != output_meta.get("name"):
        raise ValueError("ONNX runtime tensor names do not match export metadata.")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise ValueError("ONNX runtime tensors must be float32.")
    if inputs[0].shape[0] != "batch":
        raise ValueError("ONNX runtime model does not expose a dynamic batch dimension.")

    provenance = {
        "onnx_model": str(path),
        "onnx_sha256": actual_digest,
        "architecture": metadata.get("architecture", "Vision Transformer"),
        "foundation_method": foundation.get("foundation_method"),
        "foundation_format": foundation.get("foundation_format"),
        "classes": classes,
        "image_size": image_size,
        "research_only": True,
        "clinical_validation": False,
    }
    return session, provenance


def predict_vit_onnx_image(
    image_path: str | Path,
    session: ort.InferenceSession,
    provenance: dict,
) -> dict:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    try:
        with Image.open(path) as opened:
            opened.verify()
        with Image.open(path) as opened:
            image = opened.convert("RGB").resize(
                (provenance["image_size"], provenance["image_size"]),
                resample=Image.Resampling.BILINEAR,
            )
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not read input image {path}: {exc}") from exc

    array = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
    array = (array - mean) / std
    tensor = np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32, copy=False)
    try:
        logits = session.run(None, {"images": tensor})[0]
    except Exception as exc:
        raise RuntimeError(f"ONNX Runtime inference failed: {exc}") from exc
    if logits.shape != (1, len(provenance["classes"])) or not np.isfinite(logits).all():
        raise RuntimeError("ViT ONNX model produced invalid logits.")

    shifted = logits[0].astype(np.float64) - float(np.max(logits[0]))
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum()
    scores = {
        name: float(probability)
        for name, probability in zip(provenance["classes"], probabilities)
    }
    predicted_class = max(scores, key=scores.get)
    return {
        "image": path.name,
        "predicted_class": predicted_class,
        "confidence": scores[predicted_class],
        "class_probabilities": scores,
        "model": provenance["architecture"],
        "foundation_method": provenance["foundation_method"],
        "image_size": int(provenance["image_size"]),
        "onnx_sha256": provenance["onnx_sha256"],
        "research_only": True,
        "clinical_validation": False,
        "summary": (
            "The probability table shows the model's assigned scores for NORMAL and "
            "PNEUMONIA; the model and checkpoint details are recorded with this result."
        ),
    }


def predict_vit_onnx(
    image_path: str | Path,
    model_path: str | Path,
    metadata_path: str | Path,
) -> dict:
    session, provenance = load_vit_onnx_session(model_path, metadata_path)
    return predict_vit_onnx_image(image_path, session, provenance)


def main():
    parser = argparse.ArgumentParser(
        description="Run research-only inference with a provenance-verified AURELIS ViT ONNX model."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = predict_vit_onnx(args.image, args.model, args.metadata)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
