import json

import pytest

from compare_foundation_reports import compare_foundation_reports


def _report(path, method, balanced_accuracy, *, seed=42, validation_images=120):
    path.write_text(
        json.dumps(
            {
                "experiment_type": "frozen_encoder_linear_probe",
                "architecture": "Vision Transformer",
                "class_order": ["NORMAL", "PNEUMONIA"],
                "feature_dimension": 192,
                "training_images": 4400,
                "seed": seed,
                "foundation": {"foundation_method": method, "dataset_fingerprint_sha256": "a" * 64},
                "validation_metrics": {
                    "images": validation_images,
                    "balanced_accuracy": balanced_accuracy,
                    "accuracy": balanced_accuracy,
                    "roc_auc": 0.90,
                },
                "knn_validation_metrics": {
                    "images": validation_images,
                    "balanced_accuracy": balanced_accuracy - 0.02,
                },
                "training_embedding_diagnostics": {
                    "effective_rank": 80.0,
                    "class_separation_ratio": 3.5,
                },
                "test_split_is_untouched_confirmatory_holdout": False,
                "protocol": (
                    "The public test split was previously inspected; test results must not be "
                    "used for model or hyperparameter selection."
                ),
                "research_only": True,
            }
        ),
        encoding="utf-8",
    )


def test_compare_foundation_reports_ranks_on_validation_not_test(tmp_path):
    mae = tmp_path / "mae.json"
    dino = tmp_path / "dino.json"
    _report(mae, "MAE", 0.78)
    _report(dino, "DINO-inspired", 0.82)

    result = compare_foundation_reports([mae, dino])

    assert result["ranking_metric"] == "linear_validation_balanced_accuracy"
    assert result["test_metrics_used_for_selection"] is False
    assert result["results"][0]["foundation_method"] == "DINO-inspired"
    assert result["results"][0]["validation_rank"] == 1
    assert result["results"][1]["foundation_method"] == "MAE"
    assert result["clinical_validation"] is False


def test_compare_foundation_reports_rejects_mismatched_splits(tmp_path):
    mae = tmp_path / "mae.json"
    dino = tmp_path / "dino.json"
    _report(mae, "MAE", 0.78)
    _report(dino, "DINO-inspired", 0.82, seed=13)

    with pytest.raises(ValueError, match="not directly comparable"):
        compare_foundation_reports([mae, dino])


def test_compare_foundation_reports_rejects_test_metric_selection_claim(tmp_path):
    mae = tmp_path / "mae.json"
    dino = tmp_path / "dino.json"
    _report(mae, "MAE", 0.78)
    _report(dino, "DINO-inspired", 0.82)
    report = json.loads(mae.read_text(encoding="utf-8"))
    report["protocol"] = "Test results selected the best model."
    mae.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="exclude test metrics"):
        compare_foundation_reports([mae, dino])


def test_compare_foundation_reports_requires_two_methods(tmp_path):
    mae = tmp_path / "mae.json"
    _report(mae, "MAE", 0.78)
    with pytest.raises(ValueError, match="At least two"):
        compare_foundation_reports([mae])


def test_compare_foundation_reports_rejects_different_training_dataset_fingerprints(tmp_path):
    mae = tmp_path / "mae.json"
    dino = tmp_path / "dino.json"
    _report(mae, "MAE", 0.78)
    _report(dino, "DINO-inspired", 0.82)
    report = json.loads(dino.read_text(encoding="utf-8"))
    report["foundation"]["dataset_fingerprint_sha256"] = "b" * 64
    dino.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="not directly comparable"):
        compare_foundation_reports([mae, dino])
