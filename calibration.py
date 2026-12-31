"""Calibration and decision-threshold metrics for labelled AURELIS outputs."""
from __future__ import annotations
import csv
import io
import math
from typing import Any, Iterable, Mapping, Sequence
import numpy as np

LABEL_ALIASES = {"0": 0, "NORMAL": 0, "NEGATIVE": 0, "FALSE": 0, "1": 1, "PNEUMONIA": 1, "POSITIVE": 1, "TRUE": 1}

def normalize_labels(labels: Sequence[Any]) -> np.ndarray:
    normalized: list[int] = []
    for index, label in enumerate(labels):
        if isinstance(label, (int, np.integer)) and not isinstance(label, bool):
            value = int(label)
        elif isinstance(label, (float, np.floating)) and math.isfinite(float(label)) and float(label).is_integer():
            value = int(label)
        else:
            key = str(label).strip().upper()
            if key not in LABEL_ALIASES:
                raise ValueError(f"Unsupported label at row {index + 1}: {label!r}. Use 0/1 or NORMAL/PNEUMONIA.")
            value = LABEL_ALIASES[key]
        if value not in (0, 1):
            raise ValueError(f"Label at row {index + 1} must be 0 or 1.")
        normalized.append(value)
    if not normalized:
        raise ValueError("At least one labelled observation is required.")
    return np.asarray(normalized, dtype=np.int64)

def validate_probabilities(probabilities: Sequence[Any], expected_length: int | None = None) -> np.ndarray:
    try:
        values = np.asarray(probabilities, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Probabilities must be numeric values between 0 and 1.") from exc
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Probabilities must be a non-empty one-dimensional sequence.")
    if expected_length is not None and values.size != expected_length:
        raise ValueError("Labels and probabilities must have the same number of rows.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Probabilities must not contain NaN or infinite values.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Probabilities must be within the inclusive range [0, 1].")
    return values

def confusion_metrics(labels: Sequence[Any], probabilities: Sequence[Any], threshold: float = 0.5) -> dict[str, Any]:
    y_true = normalize_labels(labels)
    y_prob = validate_probabilities(probabilities, len(y_true))
    if not isinstance(threshold, (int, float, np.integer, np.floating)) or not math.isfinite(float(threshold)):
        raise ValueError("Threshold must be a finite number between 0 and 1.")
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    f1 = ratio(2 * precision * recall, precision + recall)
    accuracy = ratio(tp + tn, len(y_true))
    return {
        "threshold": threshold, "n": int(len(y_true)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "specificity": specificity, "f1": f1,
        "balanced_accuracy": float((recall + specificity) / 2.0),
    }

def reliability_bins(labels: Sequence[Any], probabilities: Sequence[Any], n_bins: int = 10) -> list[dict[str, Any]]:
    y_true = normalize_labels(labels)
    y_prob = validate_probabilities(probabilities, len(y_true))
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or not 2 <= n_bins <= 100:
        raise ValueError("n_bins must be an integer between 2 and 100.")
    bins: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    for index in range(n_bins):
        mask = bin_ids == index
        count = int(np.sum(mask))
        bins.append({
            "bin": index + 1, "lower": float(edges[index]), "upper": float(edges[index + 1]),
            "count": count,
            "mean_probability": float(np.mean(y_prob[mask])) if count else None,
            "observed_frequency": float(np.mean(y_true[mask])) if count else None,
        })
    return bins

def calculate_calibration(labels: Sequence[Any], probabilities: Sequence[Any], *, n_bins: int = 10, threshold: float = 0.5) -> dict[str, Any]:
    y_true = normalize_labels(labels)
    y_prob = validate_probabilities(probabilities, len(y_true))
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    ece = 0.0
    for item in bins:
        if item["count"]:
            ece += (item["count"] / len(y_true)) * abs(item["observed_frequency"] - item["mean_probability"])
    return {
        "n": int(len(y_true)), "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
        "brier_score": float(np.mean((y_prob - y_true) ** 2)), "ece": float(ece),
        "n_bins": n_bins, "reliability_bins": bins,
        "threshold_metrics": confusion_metrics(y_true, y_prob, threshold=threshold),
        "threshold": float(threshold),
        "score_semantics": "P(PNEUMONIA); labels 1=PNEUMONIA and 0=NORMAL",
        "interpretation": (
            "The reliability diagram compares mean predicted P(PNEUMONIA) with observed "
            "pneumonia frequency in each bin; threshold metrics summarize the selected cutoff."
        ),
    }

def threshold_sweep(labels: Sequence[Any], probabilities: Sequence[Any], thresholds: Iterable[float] | None = None) -> list[dict[str, Any]]:
    y_true = normalize_labels(labels)
    y_prob = validate_probabilities(probabilities, len(y_true))
    threshold_values = np.linspace(0.0, 1.0, 101).tolist() if thresholds is None else list(thresholds)
    if not threshold_values:
        raise ValueError("At least one threshold must be supplied.")
    return [confusion_metrics(y_true, y_prob, threshold=value) for value in threshold_values]

def parse_probability_csv(content: bytes | str, *, label_column: str = "label", probability_column: str = "probability_pneumonia", max_rows: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV must be UTF-8 encoded.") from exc
    elif isinstance(content, str):
        text = content
    else:
        raise TypeError("CSV content must be bytes or text.")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV header row is missing.")
    if label_column not in reader.fieldnames or probability_column not in reader.fieldnames:
        raise ValueError(
            f"CSV must contain columns {label_column!r} and {probability_column!r}. "
            f"Available columns: {', '.join(reader.fieldnames)}"
        )
    labels: list[str] = []
    probabilities: list[float] = []
    for row_number, row in enumerate(reader, start=2):
        if row_number - 1 > max_rows:
            raise ValueError(f"CSV exceeds the {max_rows} data-row limit.")
        label_value = (row.get(label_column) or "").strip()
        probability_value = (row.get(probability_column) or "").strip()
        if not label_value or not probability_value:
            raise ValueError(f"CSV row {row_number} has an empty label or probability.")
        try:
            probability = float(probability_value)
        except ValueError as exc:
            raise ValueError(f"CSV row {row_number} has a non-numeric probability.") from exc
        labels.append(label_value)
        probabilities.append(probability)
    y_true = normalize_labels(labels)
    y_prob = validate_probabilities(probabilities, len(y_true))
    return y_true, y_prob

def threshold_results_to_csv(rows: Sequence[Mapping[str, Any]]) -> bytes:
    fields = ["threshold", "n", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in fields})
    return output.getvalue().encode("utf-8-sig")
