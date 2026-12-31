import pytest

from result_explanations import (
    explain_batch_results,
    explain_calibration,
    explain_foundation_comparison,
    explain_occlusion,
    explain_probabilities,
)


def test_probability_explanation_uses_real_class_scores_and_threshold_rule():
    result = explain_probabilities(
        {"NORMAL": 0.38, "PNEUMONIA": 0.62},
        reported_label="UNCERTAIN",
    )
    assert result["top_class"] == "PNEUMONIA"
    assert result["margin"] == pytest.approx(0.24)
    assert "65%" in result["paragraphs"][1]
    assert "224 × 224" in result["paragraphs"][2]
    assert "not a guarantee" in result["paragraphs"][3]


def test_probability_explanation_rejects_invalid_or_unbalanced_scores():
    with pytest.raises(ValueError, match="sum to 1"):
        explain_probabilities({"NORMAL": 0.7, "PNEUMONIA": 0.4})
    with pytest.raises(ValueError, match="finite"):
        explain_probabilities({"NORMAL": float("nan"), "PNEUMONIA": 0.0})


def test_batch_explanation_only_reports_observed_result_counts():
    result = explain_batch_results([
        {
            "status": "SUCCESS", "prediction": "PNEUMONIA", "confidence": 0.81,
            "probabilities": {"NORMAL": 0.19, "PNEUMONIA": 0.81},
        },
        {"status": "ERROR", "error": "bad image"},
    ])
    assert result["total"] == 2
    assert result["successful"] == 1
    assert result["failed"] == 1
    assert result["class_counts"]["PNEUMONIA"] == 1
    assert "not a batch accuracy" in " ".join(result["paragraphs"])


def test_occlusion_explanation_matches_measured_impact_map():
    import numpy as np

    impact = np.zeros((4, 4), dtype=np.float32)
    impact[0, 0] = 0.20
    impact[0, 1] = 0.10
    impact[3, 3] = -0.05
    result = explain_occlusion({
        "impact_map": impact,
        "patches_evaluated": 20,
        "patch_size": 32,
        "stride": 16,
    })
    assert result["positive_pixels"] == 2
    assert result["negative_pixels"] == 1
    assert result["near_zero_pixels"] == 13
    assert result["max_positive_impact"] == pytest.approx(0.20)
    assert result["min_negative_impact"] == pytest.approx(-0.05)
    assert result["peak_coordinate"] == {"x_percent": 0.0, "y_percent": 0.0}


def test_calibration_explanation_uses_confusion_counts_and_bin_observations():
    from calibration import calculate_calibration

    report = calculate_calibration(
        [0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9], n_bins=4, threshold=0.7
    )
    result = explain_calibration(report)
    joined = " ".join(result["paragraphs"])
    assert "TP=1, FP=1, TN=1, and FN=1" in joined
    assert "Brier score" in joined
    assert result["populated_bins"] == 3


def test_foundation_explanation_uses_reported_rank_values():
    comparison = {
        "results": [
            {
                "foundation_method": "DINO",
                "validation_images": 100,
                "linear_validation_balanced_accuracy": 0.85,
                "linear_validation_accuracy": 0.86,
                "knn_validation_balanced_accuracy": 0.82,
            },
            {
                "foundation_method": "MAE",
                "validation_images": 100,
                "linear_validation_balanced_accuracy": 0.81,
                "linear_validation_accuracy": 0.82,
                "knn_validation_balanced_accuracy": 0.79,
            },
        ]
    }
    result = explain_foundation_comparison(comparison)
    joined = " ".join(result["paragraphs"])
    assert "DINO" in joined
    assert "85.0%" in joined
    assert "4.00 percentage points" in joined



def test_occlusion_explanation_handles_a_zero_impact_map():
    import numpy as np

    result = explain_occlusion({
        "impact_map": np.zeros((3, 3), dtype=np.float32),
        "patches_evaluated": 4,
        "patch_size": 32,
        "stride": 16,
    })
    assert result["positive_pixels"] == 0
    assert result["negative_pixels"] == 0
    assert result["peak_coordinate"] is None
    assert "No positive-impact pixels" in result["paragraphs"][-1]
