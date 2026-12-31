import numpy as np
import pytest
from PIL import Image, ImageDraw

from explainability import compute_occlusion_explanation
from inference import predict_image, predict_probabilities, predict_probabilities_batch, preprocess_image


class FakeInput:
    name = "image"


class MeanScoreSession:
    def get_inputs(self):
        return [FakeInput()]

    def run(self, _outputs, input_feed):
        batch = input_feed["image"]
        mean_value = batch.mean(axis=(1, 2, 3))
        logits = np.stack([mean_value, -mean_value], axis=1)
        return [logits.astype(np.float32)]


class CenterSensitiveSession:
    def get_inputs(self):
        return [FakeInput()]

    def run(self, _outputs, input_feed):
        batch = input_feed["image"]
        center_mean = batch[:, :, 80:144, 80:144].mean(axis=(1, 2, 3))
        logits = np.stack([center_mean, -center_mean], axis=1)
        return [logits.astype(np.float32)]


def sample_image(color=(130, 130, 130)):
    return Image.new("RGB", (256, 256), color)


def test_preprocess_image_shape_and_dtype():
    tensor = preprocess_image(sample_image())
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_predict_image_returns_class_scores():
    result = predict_image(MeanScoreSession(), sample_image())
    assert result["label"] in {"NORMAL", "PNEUMONIA", "UNCERTAIN"}
    assert set(result["probabilities"]) == {"NORMAL", "PNEUMONIA"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert predict_probabilities(MeanScoreSession(), sample_image()).shape == (2,)


def test_occlusion_explanation_returns_heatmap_and_overlay():
    result = compute_occlusion_explanation(
        MeanScoreSession(), sample_image(), patch_size=64, stride=32, batch_size=8
    )
    assert result["patches_evaluated"] == 36
    assert result["impact_map"].shape == (224, 224)
    assert result["heatmap_image"].size == (224, 224)
    assert result["overlay_image"].size == (224, 224)
    assert result["target_class"] in {"NORMAL", "PNEUMONIA"}
    assert "patches whose removal lowered" in result["explanation_note"].lower()
    assert "clinical evidence" not in result["explanation_note"].lower()


def test_target_class_can_be_selected_by_name():
    result = compute_occlusion_explanation(
        MeanScoreSession(), sample_image(), target_class="PNEUMONIA", patch_size=112, stride=112
    )
    assert result["target_class"] == "PNEUMONIA"
    assert result["patches_evaluated"] == 4


@pytest.mark.parametrize("kwargs", [
    {"patch_size": 7},
    {"patch_size": 225},
    {"patch_size": 32, "stride": 0},
    {"patch_size": 32, "stride": 33},
    {"patch_size": 8, "stride": 1},
    {"batch_size": 0},
    {"target_class": "OTHER"},
])
def test_invalid_explanation_parameters_are_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        compute_occlusion_explanation(MeanScoreSession(), sample_image(), **kwargs)


def test_occlusion_map_changes_for_a_synthetic_center_sensitive_model():
    image = Image.new("RGB", (224, 224), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 80, 143, 143), fill=(240, 240, 240))
    result = compute_occlusion_explanation(
        CenterSensitiveSession(), image, patch_size=64, stride=32, batch_size=8
    )
    assert float(np.max(result["impact_map"])) > 0.0
    assert float(np.min(result["impact_map"])) <= float(np.max(result["impact_map"]))


class SingleOnlySession(MeanScoreSession):
    def run(self, outputs, input_feed):
        if input_feed["image"].shape[0] != 1:
            raise ValueError("this model artifact only accepts batch size 1")
        return super().run(outputs, input_feed)


def test_probability_batch_falls_back_for_single_image_onnx_models():
    batch = np.repeat(preprocess_image(sample_image()), 3, axis=0)
    probabilities = predict_probabilities_batch(SingleOnlySession(), batch)
    assert probabilities.shape == (3, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
