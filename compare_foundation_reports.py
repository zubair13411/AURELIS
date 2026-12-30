"""Compare frozen foundation representations using internal validation metrics only."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence



def _read_report(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Foundation probe report not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read foundation probe report {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Foundation probe report must be a JSON object: {path}")
    return value


def compare_foundation_reports(report_paths: Sequence[str | Path]) -> dict:
    """Rank at least two encoders by validation balanced accuracy, never by test metrics."""
    paths = [Path(item) for item in report_paths]
    if len(paths) < 2:
        raise ValueError("At least two foundation probe reports are required.")

    rows = []
    reference = None
    seen_methods = set()
    for path in paths:
        report = _read_report(path)
        if report.get("experiment_type") != "frozen_encoder_linear_probe":
            raise ValueError(f"Unsupported report type in {path}.")
        if report.get("research_only") is not True:
            raise ValueError(f"Report is not marked research-only: {path}.")
        if report.get("test_split_is_untouched_confirmatory_holdout") is not False:
            raise ValueError(f"Report must not claim an untouched confirmatory test split: {path}.")
        protocol = str(report.get("protocol", "")).lower()
        if "test results must not be used for model or hyperparameter selection" not in protocol:
            raise ValueError(f"Report does not explicitly exclude test metrics from selection: {path}.")

        foundation = report.get("foundation")
        if not isinstance(foundation, dict):
            raise ValueError(f"Foundation provenance is missing in {path}.")
        method = str(foundation.get("foundation_method") or foundation.get("foundation_format") or "").strip()
        if not method:
            raise ValueError(f"Foundation method is missing in {path}.")
        dataset_fingerprint = (
            foundation.get("dataset_fingerprint_sha256")
            or foundation.get("foundation_dataset_fingerprint_sha256")
        )
        if not isinstance(dataset_fingerprint, str) or len(dataset_fingerprint) != 64:
            raise ValueError(f"Training-dataset SHA-256 fingerprint is missing in {path}.")
        if method in seen_methods:
            raise ValueError(f"Duplicate foundation method in comparison: {method}.")
        seen_methods.add(method)

        validation = report.get("validation_metrics")
        knn_validation = report.get("knn_validation_metrics")
        if not isinstance(validation, dict) or not isinstance(knn_validation, dict):
            raise ValueError(f"Both linear and k-NN validation metrics are required in {path}.")
        required = ("balanced_accuracy", "accuracy", "images")
        if any(key not in validation for key in required):
            raise ValueError(f"Linear validation metrics are incomplete in {path}.")
        if "balanced_accuracy" not in knn_validation or "images" not in knn_validation:
            raise ValueError(f"k-NN validation metrics are incomplete in {path}.")

        seed = report.get("seed")
        training_images = report.get("training_images")
        validation_images = validation.get("images")
        class_order = report.get("class_order")
        if not isinstance(seed, int) or not isinstance(training_images, int):
            raise ValueError(f"Report is missing seed or training-image count: {path}.")
        if not isinstance(class_order, list) or len(class_order) != 2:
            raise ValueError(f"Report has invalid class order: {path}.")
        if not isinstance(validation_images, int) or validation_images < 1:
            raise ValueError(f"Report has invalid validation split size: {path}.")
        if knn_validation.get("images") != validation_images:
            raise ValueError(f"Linear and k-NN validation split sizes differ in {path}.")

        comparison_key = (dataset_fingerprint, seed, training_images, validation_images, tuple(class_order))
        if reference is None:
            reference = comparison_key
        elif comparison_key != reference:
            raise ValueError(
                "Foundation reports are not directly comparable: seed, class order, "
                "training-image count, and validation-image count must match."
            )

        balanced = float(validation["balanced_accuracy"])
        accuracy = float(validation["accuracy"])
        knn_balanced = float(knn_validation["balanced_accuracy"])
        auc_raw = validation.get("roc_auc")
        auc = None if auc_raw is None else float(auc_raw)
        numeric = [balanced, accuracy, knn_balanced] + ([] if auc is None else [auc])
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError(f"Validation metrics contain non-finite values in {path}.")
        if any(value < 0 or value > 1 for value in numeric):
            raise ValueError(f"Validation metrics must be between zero and one in {path}.")

        diagnostics = report.get("training_embedding_diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError(f"Training-only embedding diagnostics are missing in {path}.")

        rows.append({
            "foundation_method": method,
            "architecture": report.get("architecture"),
            "feature_dimension": report.get("feature_dimension"),
            "training_images": training_images,
            "validation_images": validation_images,
            "training_dataset_fingerprint_sha256": dataset_fingerprint,
            "linear_validation_balanced_accuracy": balanced,
            "linear_validation_accuracy": accuracy,
            "linear_validation_roc_auc": auc,
            "knn_validation_balanced_accuracy": knn_balanced,
            "training_embedding_effective_rank": diagnostics.get("effective_rank"),
            "training_embedding_class_separation_ratio": diagnostics.get("class_separation_ratio"),
            "source_report": str(path),
        })

    rows.sort(
        key=lambda item: (
            item["linear_validation_balanced_accuracy"],
            -1.0 if item["linear_validation_roc_auc"] is None else item["linear_validation_roc_auc"],
            item["linear_validation_accuracy"],
        ),
        reverse=True,
    )
    for rank, item in enumerate(rows, start=1):
        item["validation_rank"] = rank

    return {
        "format": "aurelis-foundation-comparison-v1",
        "ranking_metric": "linear_validation_balanced_accuracy",
        "secondary_metrics": [
            "linear_validation_roc_auc",
            "linear_validation_accuracy",
            "knn_validation_balanced_accuracy",
        ],
        "test_metrics_used_for_selection": False,
        "comparison_protocol": {
            "training_dataset_fingerprint_sha256": reference[0],
            "seed": reference[1],
            "training_images": reference[2],
            "validation_images": reference[3],
            "class_order": list(reference[4]),
        },
        "results": rows,
        "research_only": True,
        "clinical_validation": False,
        "limitations": [
            "Ranking uses internal validation metrics only.",
            "The public test split was previously inspected in earlier AURELIS experiments.",
            "These comparisons are exploratory and do not establish external-site generalization or clinical validity.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare frozen AURELIS encoders using internal validation metrics only."
    )
    parser.add_argument("reports", nargs="+", type=Path, help="Two or more linear-probe JSON reports.")
    parser.add_argument("--output", type=Path, default=Path("outputs/foundation-comparison.json"))
    args = parser.parse_args()
    result = compare_foundation_reports(args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
