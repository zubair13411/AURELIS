"""Occlusion-sensitivity explanations for AURELIS model research."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from inference import (
    CLASS_NAMES,
    IMAGE_SIZE,
    predict_probabilities_batch,
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_OCCLUSION_PATCHES = 400


def _preprocess_rgb_batch(rgb_batch: np.ndarray) -> np.ndarray:
    values = np.asarray(rgb_batch, dtype=np.float32) / 255.0
    values = (values - _MEAN[None, None, None, :]) / _STD[None, None, None, :]
    return np.transpose(values, (0, 3, 1, 2)).astype(np.float32)


def _patch_positions(size: int, patch_size: int, stride: int) -> list[int]:
    positions = list(range(0, max(1, size - patch_size + 1), stride))
    final_position = size - patch_size
    if not positions or positions[-1] != final_position:
        positions.append(final_position)
    return sorted(set(positions))


def _resolve_target(target_class: str | int | None, predicted_index: int) -> int:
    if target_class is None:
        return predicted_index
    if isinstance(target_class, str):
        normalized = target_class.strip().upper()
        if normalized not in CLASS_NAMES:
            raise ValueError(f"target_class must be one of: {', '.join(CLASS_NAMES)}.")
        return CLASS_NAMES.index(normalized)
    if isinstance(target_class, bool) or not isinstance(target_class, int):
        raise TypeError("target_class must be a class name, integer index, or None.")
    if target_class not in range(len(CLASS_NAMES)):
        raise ValueError("target_class index is outside the configured class range.")
    return target_class


def build_occlusion_visuals(
    image: Image.Image,
    impact_map: np.ndarray,
) -> tuple[Image.Image, Image.Image]:
    """Return a diverging heatmap and a translucent overlay on the resized image."""
    base = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    impact = np.asarray(impact_map, dtype=np.float32)
    if impact.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("impact_map must be a 224 × 224 array.")
    maximum = float(np.max(np.abs(impact))) if impact.size else 0.0
    normalized = impact / maximum if maximum > 0 else np.zeros_like(impact)

    positive = np.clip(normalized, 0.0, 1.0)
    negative = np.clip(-normalized, 0.0, 1.0)
    strength = np.abs(normalized)
    color = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 4), dtype=np.uint8)
    color[..., 0] = np.round(255 * positive).astype(np.uint8)
    color[..., 1] = np.round(35 * (1.0 - strength)).astype(np.uint8)
    color[..., 2] = np.round(255 * negative).astype(np.uint8)
    color[..., 3] = np.round(190 * strength).astype(np.uint8)

    heatmap = Image.fromarray(color, mode="RGBA")
    overlay = Image.alpha_composite(base.convert("RGBA"), heatmap).convert("RGB")
    return heatmap, overlay


def compute_occlusion_explanation(
    session: Any,
    image: Image.Image,
    *,
    target_class: str | int | None = None,
    patch_size: int = 32,
    stride: int = 16,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Calculate a patch-occlusion sensitivity map for the selected class.

    Positive impact means replacing that patch with the image-channel mean
    reduced the target-class score. The map shows which image regions most
    influenced the selected class score in this model run.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL Image.")
    if not isinstance(patch_size, int) or isinstance(patch_size, bool) or not 8 <= patch_size <= IMAGE_SIZE:
        raise ValueError("patch_size must be an integer between 8 and 224.")
    if not isinstance(stride, int) or isinstance(stride, bool) or not 1 <= stride <= patch_size:
        raise ValueError("stride must be an integer between 1 and patch_size.")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 64:
        raise ValueError("batch_size must be an integer between 1 and 64.")

    original = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb = np.asarray(original, dtype=np.uint8)
    baseline_tensor = _preprocess_rgb_batch(rgb[None, ...])
    baseline_probabilities = predict_probabilities_batch(session, baseline_tensor)[0]
    predicted_index = int(np.argmax(baseline_probabilities))
    target_index = _resolve_target(target_class, predicted_index)
    baseline_score = float(baseline_probabilities[target_index])

    fill_color = np.mean(rgb.astype(np.float32), axis=(0, 1)).astype(np.uint8)
    ys = _patch_positions(IMAGE_SIZE, patch_size, stride)
    xs = _patch_positions(IMAGE_SIZE, patch_size, stride)
    if len(ys) * len(xs) > MAX_OCCLUSION_PATCHES:
        raise ValueError(
            f"This setting would require more than {MAX_OCCLUSION_PATCHES} occlusion evaluations; "
            "increase stride or patch size."
        )
    coordinates = [(y, x) for y in ys for x in xs]
    impact_sum = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    impact_count = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    for start in range(0, len(coordinates), batch_size):
        chunk = coordinates[start:start + batch_size]
        masked_images = np.repeat(rgb[None, ...], len(chunk), axis=0)
        for i, (y, x) in enumerate(chunk):
            masked_images[i, y:y + patch_size, x:x + patch_size, :] = fill_color
        scores = predict_probabilities_batch(session, _preprocess_rgb_batch(masked_images))[:, target_index]
        impacts = baseline_score - scores
        for (y, x), impact in zip(chunk, impacts):
            impact_sum[y:y + patch_size, x:x + patch_size] += float(impact)
            impact_count[y:y + patch_size, x:x + patch_size] += 1.0

    impact_map = np.divide(
        impact_sum,
        impact_count,
        out=np.zeros_like(impact_sum),
        where=impact_count > 0,
    )
    heatmap_image, overlay_image = build_occlusion_visuals(original, impact_map)
    return {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": float(baseline_probabilities[predicted_index]),
        "target_class": CLASS_NAMES[target_index],
        "target_probability": baseline_score,
        "class_probabilities": {
            name: float(baseline_probabilities[i]) for i, name in enumerate(CLASS_NAMES)
        },
        "patches_evaluated": len(coordinates),
        "patch_size": patch_size,
        "stride": stride,
        "impact_map": impact_map,
        "heatmap_image": heatmap_image,
        "overlay_image": overlay_image,
        "explanation_note": (
            "Highlighted positive regions mark patches whose removal lowered the selected class score. "
            "Stronger highlights indicate greater score sensitivity in this model run; the overlay "
            "places those regions back onto the original image."
        ),
    }
