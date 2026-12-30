"""Export a fine-tuned AURELIS ViT classifier to ONNX and verify CPU parity."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from train_vit import ViTBinaryClassifier
from train_vit import _load_foundation_encoder
from training_utils import atomic_json_save


def export_vit_onnx(
    checkpoint_path: str | Path, output_path: str | Path, *,
    metadata_path: str | Path | None = None, tolerance: float = 1e-4,
    device_override: str = "cpu",
) -> dict:
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ViT classifier checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != "aurelis-vit-classifier-v1":
        raise ValueError("Unsupported ViT classifier checkpoint format.")
    classes = payload.get("classes")
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError("ViT classifier checkpoint has invalid class metadata.")
    from foundation_variants import FoundationViTEncoder
    encoder_config = payload.get("encoder_config")
    state = payload.get("model_state_dict")
    if not isinstance(encoder_config, dict) or not isinstance(state, dict):
        raise ValueError("ViT classifier checkpoint is missing encoder config or model weights.")
    encoder = FoundationViTEncoder(**encoder_config)
    model = ViTBinaryClassifier(encoder, num_classes=len(classes))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"ViT classifier checkpoint is incompatible: {exc}") from exc
    device = torch.device(device_override)
    if device.type != "cpu" and not torch.cuda.is_available():
        raise ValueError(f"Requested device {device} is unavailable.")
    model.to(device).eval()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.randn(1, 3, encoder.image_size, encoder.image_size, device=device)
    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    parity = {}
    maximum_error = 0.0
    for batch_size in (1, 3):
        inputs = torch.randn(
            batch_size, 3, encoder.image_size, encoder.image_size, device=device
        )
        with torch.no_grad():
            expected = model(inputs).detach().cpu().numpy()
        actual = session.run(
            ["logits"], {"images": inputs.detach().cpu().numpy()}
        )[0]
        error = float(np.max(np.abs(expected - actual)))
        maximum_error = max(maximum_error, error)
        parity[str(batch_size)] = {
            "batch_size": batch_size,
            "max_absolute_error": error,
            "passed": bool(np.allclose(expected, actual, atol=tolerance, rtol=tolerance)),
        }
    if not all(item["passed"] for item in parity.values()):
        raise RuntimeError(
            f"ViT PyTorch/ONNX parity failed: max_error={maximum_error}, tolerance={tolerance}"
        )

    result = {
        "format": "aurelis-vit-onnx-v1",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "onnx_model": str(output_path),
        "onnx_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "architecture": "Vision Transformer",
        "encoder_config": encoder_config,
        "classes": classes,
        "foundation_metadata": payload.get("foundation_metadata"),
        "input": {
            "name": "images",
            "shape": ["batch", 3, encoder.image_size, encoder.image_size],
            "dtype": "float32",
        },
        "output": {"name": "logits", "shape": ["batch", len(classes)], "dtype": "float32"},
        "dynamic_batch": True,
        "onnx_graph_valid": True,
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "parity_tolerance": tolerance,
        "parity": parity,
        "maximum_absolute_error": maximum_error,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "clinical_validation": False,
    }
    if metadata_path is None:
        metadata_path = output_path.with_suffix(".metadata.json")
    atomic_json_save(result, metadata_path)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Export a fine-tuned AURELIS ViT classifier and verify ONNX parity."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(export_vit_onnx(
        args.checkpoint, args.output, metadata_path=args.metadata,
        tolerance=args.tolerance, device_override=args.device,
    ), indent=2))


if __name__ == "__main__":
    main()
