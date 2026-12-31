import csv
import io
import pytest
from calibration import (
    calculate_calibration, confusion_metrics, normalize_labels, parse_probability_csv,
    reliability_bins, threshold_results_to_csv, threshold_sweep, validate_probabilities,
)

def test_normalize_labels_accepts_names_and_numeric_values():
    assert normalize_labels(["NORMAL", "PNEUMONIA", 0, 1]).tolist() == [0, 1, 0, 1]

def test_brier_and_ece_for_known_probabilities():
    report = calculate_calibration([0, 0, 1, 1], [0.0, 0.1, 0.9, 1.0], n_bins=5, threshold=0.5)
    assert report["brier_score"] == pytest.approx(0.005)
    assert report["ece"] == pytest.approx(0.05)
    assert report["positive_count"] == 2 and report["negative_count"] == 2
    assert "reliability diagram compares" in report["interpretation"].lower()

def test_reliability_bins_keep_empty_bins_and_include_probability_one():
    bins = reliability_bins([0, 1], [0.0, 1.0], n_bins=4)
    assert len(bins) == 4 and bins[0]["count"] == 1 and bins[3]["count"] == 1
    assert bins[1]["count"] == 0 and bins[3]["mean_probability"] == 1.0

def test_threshold_confusion_counts_and_metrics():
    row = confusion_metrics([0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9], threshold=0.7)
    assert (row["tn"], row["fp"], row["fn"], row["tp"]) == (1, 1, 1, 1)
    assert row["accuracy"] == pytest.approx(0.5)
    assert row["specificity"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(0.5) and row["f1"] == pytest.approx(0.5)

def test_threshold_sweep_has_101_points_and_correct_endpoints():
    rows = threshold_sweep([0, 1, 0, 1], [0.2, 0.9, 0.7, 0.6])
    assert len(rows) == 101 and rows[0]["threshold"] == 0.0 and rows[-1]["threshold"] == 1.0
    assert rows[0]["tp"] + rows[0]["fp"] == 4 and rows[-1]["tp"] + rows[-1]["fp"] == 0

def test_custom_thresholds_are_respected():
    rows = threshold_sweep([0, 1], [0.4, 0.6], thresholds=[0.5, 0.7])
    assert [row["threshold"] for row in rows] == [0.5, 0.7]
    assert rows[0]["tp"] == 1 and rows[1]["tp"] == 0

def test_parse_probability_csv_supports_bom_and_string_labels():
    content = b"\xef\xbb\xbflabel,probability_pneumonia\nNORMAL,0.1\nPNEUMONIA,0.9\n"
    labels, probabilities = parse_probability_csv(content)
    assert labels.tolist() == [0, 1] and probabilities.tolist() == [0.1, 0.9]

@pytest.mark.parametrize("content", [
    "", "label,score\nNORMAL,0.1\n", "label,probability_pneumonia\nNORMAL,\n",
    "label,probability_pneumonia\nOTHER,0.2\n", "label,probability_pneumonia\nNORMAL,nan\n",
    "label,probability_pneumonia\nNORMAL,1.1\n",
])
def test_csv_parser_rejects_invalid_or_incomplete_inputs(content):
    with pytest.raises(ValueError):
        parse_probability_csv(content)

@pytest.mark.parametrize("values", [[float("nan")], [float("inf")], [-0.1], [1.1], []])
def test_probability_validation_rejects_invalid_scores(values):
    with pytest.raises(ValueError):
        validate_probabilities(values)

def test_threshold_outside_range_is_rejected():
    with pytest.raises(ValueError):
        confusion_metrics([0, 1], [0.2, 0.8], threshold=1.1)

def test_csv_export_is_valid_and_contains_threshold_rows():
    rows = threshold_sweep([0, 1], [0.2, 0.8], thresholds=[0.5])
    output = threshold_results_to_csv(rows).decode("utf-8-sig")
    records = list(csv.DictReader(io.StringIO(output)))
    assert len(records) == 1 and float(records[0]["threshold"]) == 0.5
    assert int(records[0]["tp"]) == 1
