"""Research-only inference from a fine-tuned AURELIS Vision Transformer checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from config import CLASS_NAMES
from foundation_variants import FoundationViTEncoder
from train_vit import ViTBinaryClassifier

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def load_vit_model(
    checkpoint_path: str | Path, *, metadata_path: str | Path | None = None,
    device_override: str = "cpu",
) -> tuple[ViTBinaryClassifier, torch.device, dict]:
    path = Path(checkpoint_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"ViT classifier checkpoint not found or empty: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ValueError(f"Could not safely load the ViT checkpoint: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != "aurelis-vit-classifier-v1":
        raise ValueError("Unsupported AURELIS ViT classifier checkpoint format.")
    if payload.get("research_only") is not True:
        raise ValueError("Checkpoint is missing its research-only designation.")
    classes = payload.get("classes")
    if classes != CLASS_NAMES:
        raise ValueError(f"Checkpoint classes must be exactly {CLASS_NAMES}, got {classes}.")
    encoder_config = payload.get("encoder_config")
    state = payload.get("model_state_dict")
    if not isinstance(encoder_config, dict) or not isinstance(state, dict) or not state:
        raise ValueError("ViT checkpoint is missing encoder configuration or model weights.")

    if metadata_path is None:
        metadata_path = path.parent.parent / "training_metadata.json"
    metadata_file = Path(metadata_path)
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Required ViT training provenance file not found: {metadata_file}")
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read ViT training metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("ViT training metadata must be a JSON object.")

    checkpoint_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("checkpoint_sha256") != checkpoint_digest:
        raise ValueError("ViT checkpoint SHA-256 does not match its training metadata.")
    if metadata.get("experiment_type") != "supervised_vit_foundation_finetuning":
        raise ValueError("Training metadata does not describe supervised ViT foundation fine-tuning.")
    if metadata.get("research_only") is not True or metadata.get("clinical_validation") is not False:
        raise ValueError("ViT training metadata must explicitly identify research-only, non-clinical status.")
    foundation = metadata.get("foundation")
    if not isinstance(foundation, dict) or foundation.get("foundation_format") not in {
        "aurelis-vit-mae-v1", "aurelis-vit-dino-v1"
    }:
        raise ValueError("Fine-tuned model has no supported MAE/DINO foundation provenance.")
    checkpoint_foundation = payload.get("foundation_metadata")
    if not isinstance(checkpoint_foundation, dict) or checkpoint_foundation.get("foundation_format") != foundation.get("foundation_format"):
        raise ValueError("Classifier checkpoint and training metadata foundation provenance do not match.")

    encoder = FoundationViTEncoder(**encoder_config)
    model = ViTBinaryClassifier(encoder, num_classes=len(classes))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"ViT model weights do not match the checkpoint architecture: {exc}") from exc

    device = torch.device(device_override)
    if device.type != "cpu" and not torch.cuda.is_available():
        raise ValueError(f"Requested device {device} is unavailable.")
    model.to(device).eval()
    provenance = {
        "checkpoint": str(path),
        "checkpoint_sha256": checkpoint_digest,
        "run_id": metadata.get("run_id"),
        "foundation_method": foundation.get("foundation_method"),
        "foundation_format": foundation.get("foundation_format"),
        "architecture": metadata.get("architecture", "Vision Transformer"),
        "classes": classes,
        "image_size": encoder.image_size,
        "research_only": True,
        "clinical_validation": False,
    }
    return model, device, provenance


def predict_vit_image(
    image_path: str | Path, model: ViTBinaryClassifier, device: torch.device,
    provenance: dict,
) -> dict:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    try:
        with Image.open(path) as opened:
            opened.verify()
        with Image.open(path) as opened:
            opened.load()
            image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not read input image {path}: {exc}") from exc

    transform = transforms.Compose([
        transforms.Resize((int(provenance["image_size"]), int(provenance["image_size"]))),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        if logits.shape != (1, len(provenance["classes"])) or not torch.isfinite(logits).all():
            raise RuntimeError("ViT classifier produced invalid logits.")
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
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
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "research_only": True,
        "clinical_validation": False,
        "warning": (
            "Experimental research output only. Not validated for diagnosis, treatment, "
            "triage, or clinical decision-making."
        ),
    }


def predict_vit(
    image_path: str | Path, checkpoint_path: str | Path, *,
    metadata_path: str | Path | None = None, device_override: str = "cpu",
) -> dict:
    model, device, provenance = load_vit_model(
        checkpoint_path, metadata_path=metadata_path, device_override=device_override
    )
    return predict_vit_image(image_path, model, device, provenance)


def main():
    parser = argparse.ArgumentParser(
        description="Run a research-only prediction using a fine-tuned AURELIS MAE/DINO ViT checkpoint."
    )
    parser.add_argument("image", type=Path, help="Path to a JPG, JPEG, PNG, or BMP image.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Fine-tuned best_model.pt checkpoint.")
    parser.add_argument("--metadata", type=Path, default=None, help="Training metadata JSON; defaults beside the run directory.")
    parser.add_argument("--device", default="cpu", help="Use cpu or an available CUDA device.")
    args = parser.parse_args()
    try:
        result = predict_vit(
            args.image, args.checkpoint,
            metadata_path=args.metadata, device_override=args.device,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
