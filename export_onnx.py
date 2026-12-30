"""Export a trained PyTorch checkpoint to dynamic-batch ONNX and verify parity."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from config import CLASS_NAMES, IMAGE_SIZE
from training_utils import atomic_json_save, load_checkpoint, load_torch_model

def compare_logits(torch_logits, onnx_logits, *, atol: float = 1e-4, rtol: float = 1e-4) -> dict:
    """Compare logits numerically and raise if parity is outside configured tolerances."""
    expected = np.asarray(torch_logits, dtype=np.float64)
    actual = np.asarray(onnx_logits, dtype=np.float64)
    if expected.shape != actual.shape:
        raise ValueError(f"Logit shapes differ: PyTorch {expected.shape}, ONNX {actual.shape}.")
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
        raise ValueError("Logits contain NaN or infinite values.")
    difference = np.abs(expected - actual)
    max_abs = float(np.max(difference)) if difference.size else 0.0
    max_rel = float(np.max(difference / np.maximum(np.abs(expected), 1e-12))) if difference.size else 0.0
    passed = bool(np.allclose(expected, actual, atol=atol, rtol=rtol))
    result = {"passed": passed, "atol": float(atol), "rtol": float(rtol),
        "max_absolute_error": max_abs, "max_relative_error": max_rel, "shape": list(expected.shape)}
    if not passed:
        raise RuntimeError(f"PyTorch/ONNX parity check failed: max absolute error={max_abs:.8g}.")
    return result

def export_checkpoint_to_onnx(
    checkpoint_path: str | Path, output_path: str | Path,
    *, metadata_path: str | Path | None = None, seed: int = 42,
    atol: float = 1e-4, rtol: float = 1e-4,
) -> dict:
    """Export ResNet-18 with dynamic batch dimension; verify batch sizes 1 and 3."""
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX export requires onnx and onnxruntime from requirements-training.txt.") from exc
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(metadata_path) if metadata_path else output_path.with_suffix(".metadata.json")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    classes = list(checkpoint.get("classes", CLASS_NAMES))
    if classes != CLASS_NAMES:
        raise ValueError(f"Checkpoint class order must be {CLASS_NAMES}; found {classes}.")
    model, checkpoint = load_torch_model(checkpoint_path, device="cpu")
    model.eval()
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output_path.stem}.", suffix=".tmp.onnx", dir=output_path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        generator = torch.Generator().manual_seed(seed)
        dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator, dtype=torch.float32)
        torch.onnx.export(
            model, dummy, str(temporary_path), export_params=True, opset_version=17,
            do_constant_folding=True, input_names=["image"], output_names=["logits"],
            dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
            dynamo=False,
        )
        onnx_model = onnx.load(str(temporary_path))
        onnx.checker.check_model(onnx_model)
        session = ort.InferenceSession(str(temporary_path), providers=["CPUExecutionProvider"])
        parity_results = []
        for batch_count in (1, 3):
            values = torch.randn(batch_count, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator, dtype=torch.float32)
            with torch.no_grad():
                torch_output = model(values).cpu().numpy()
            onnx_output = session.run(["logits"], {"image": values.cpu().numpy()})[0]
            parity_results.append({"batch_size": batch_count, **compare_logits(torch_output, onnx_output, atol=atol, rtol=rtol)})
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    metadata = {
        "architecture": "ResNet-18", "classes": classes, "image_size": IMAGE_SIZE,
        "input_name": "image", "output_name": "logits", "input_layout": "NCHW", "input_dtype": "float32",
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE], "color_mode": "RGB", "scale": "divide_by_255",
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
        },
        "dynamic_batch": True, "onnx_graph_valid": True, "runtime": "ONNX Runtime CPUExecutionProvider", "opset_version": 17, "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint.get("epoch"), "onnx_sha256": digest,
        "parity_checks": parity_results, "exported_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
    }
    atomic_json_save(metadata, metadata_path)
    return metadata

def main() -> None:
    parser = argparse.ArgumentParser(description="Export and parity-check a trained AURELIS model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/aurelis_resnet18.onnx"))
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = export_checkpoint_to_onnx(args.checkpoint, args.output, metadata_path=args.metadata, seed=args.seed)
    print(json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()
