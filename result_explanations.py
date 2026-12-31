"""Evidence-grounded narrative helpers for AURELIS outputs."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def explain_probabilities(
    probabilities: Mapping[str, Any],
    *,
    reported_label: str | None = None,
    model_name: str = "AURELIS ResNet-18 ONNX",
    image_size: int = 224,
) -> dict[str, Any]:
    """Explain the actual two-class score vector without inventing image findings."""
    if not isinstance(probabilities, Mapping) or set(probabilities) != set(CLASS_NAMES):
        raise ValueError("probabilities must contain NORMAL and PNEUMONIA scores.")
    values = {name: float(probabilities[name]) for name in CLASS_NAMES}
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values.values()):
        raise ValueError("class probabilities must be finite values from 0 to 1.")
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("class probabilities must sum to 1.")

    ranked = sorted(values.items(), key=lambda item: item[1], reverse=True)
    top_name, top_score = ranked[0]
    second_name, second_score = ranked[1]
    margin = top_score - second_score
    label = (reported_label or top_name).strip()
    if label == "UNCERTAIN":
        decision_text = (
            f"The application displays UNCERTAIN because the top class score "
            f"({_percent(top_score)}) is below its current 65% display threshold. "
            f"{top_name} is still the higher-scoring of the two model classes."
        )
    else:
        decision_text = (
            f"The displayed model label is {label}. The highest score is assigned to "
            f"{top_name} ({_percent(top_score)}), compared with {second_name} "
            f"({_percent(second_score)})."
        )

    paragraphs = [
        (
            f"For this input, {top_name} received the highest model score at "
            f"{_percent(top_score)}. {second_name} received {_percent(second_score)}. "
            f"The difference between the two scores is {margin * 100:.1f} percentage points."
        ),
        decision_text,
        (
            f"How the value was produced: the image is converted to RGB, resized to "
            f"{image_size} × {image_size} pixels, normalized channel-by-channel, and passed to the "
            f"{model_name} ONNX model. Its two output logits are converted into the "
            "NORMAL and PNEUMONIA scores using the softmax function."
        ),
        (
            "How to read the score: the two softmax values are normalized model scores, not "
            "a guarantee that the image has either condition. The calibration workspace measures "
            "how closely such scores match observed frequencies across labelled evaluation rows. "
            "The separate occlusion-sensitivity feature measures which image patches most changed "
            "the selected class score in this run."
        ),
    ]
    return {
        "top_class": top_name,
        "top_score": top_score,
        "second_class": second_name,
        "second_score": second_score,
        "margin": margin,
        "reported_label": label,
        "paragraphs": paragraphs,
        "summary": paragraphs[0],
    }


def explain_batch_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize only processing outcomes and class scores present in batch rows."""
    rows = list(results)
    successful = [row for row in rows if row.get("status") == "SUCCESS"]
    failed = len(rows) - len(successful)
    counts: Counter[str] = Counter()
    scores: list[float] = []
    for row in successful:
        probabilities = row.get("probabilities")
        has_probability_vector = isinstance(probabilities, Mapping) and set(probabilities) == set(CLASS_NAMES)
        if has_probability_vector:
            explanation = explain_probabilities(probabilities, reported_label=row.get("prediction"))
            counts[explanation["top_class"]] += 1
            scores.append(float(explanation["top_score"]))
        else:
            label = str(row.get("prediction", "UNKNOWN"))
            if label in CLASS_NAMES:
                counts[label] += 1
            confidence = row.get("confidence")
            if isinstance(confidence, (int, float)) and math.isfinite(float(confidence)):
                scores.append(float(confidence))

    mean_score = float(np.mean(scores)) if scores else None
    count_text = ", ".join(f"{name}: {counts.get(name, 0)}" for name in CLASS_NAMES)
    paragraphs = [
        (
            f"The batch contains {len(rows)} file result(s): {len(successful)} image(s) "
            f"were processed successfully and {failed} item(s) returned an error."
        ),
        (
            f"Among the successful outputs, the highest-scoring class counts are {count_text}. "
            "These are counts of model outputs, not a comparison with ground-truth labels."
        ),
    ]
    if mean_score is not None:
        paragraphs.append(
            f"The mean of the available top-class scores is {_percent(mean_score)}. "
            "It is the arithmetic mean across the available image scores, not a batch accuracy."
        )
    paragraphs.append(
        "Each image is evaluated separately. One file's pixels and result do not alter another "
        "file's model score; failed files are kept as individual errors rather than silently omitted."
    )
    return {
        "total": len(rows),
        "successful": len(successful),
        "failed": failed,
        "class_counts": dict(counts),
        "mean_top_score": mean_score,
        "paragraphs": paragraphs,
    }


def explain_occlusion(result: Mapping[str, Any]) -> dict[str, Any]:
    """Describe measured positive/negative occlusion impacts and strongest coordinates."""
    impact = np.asarray(result.get("impact_map"), dtype=np.float64)
    if impact.ndim != 2 or impact.size == 0 or not np.isfinite(impact).all():
        raise ValueError("impact_map must be a finite, non-empty two-dimensional array.")

    positive = impact > 0
    negative = impact < 0
    near_zero = ~(positive | negative)
    total = int(impact.size)
    pos_count = int(np.sum(positive))
    neg_count = int(np.sum(negative))
    neutral_count = int(np.sum(near_zero))
    height, width = impact.shape
    max_positive = float(np.max(impact[positive])) if pos_count else 0.0
    min_negative = float(np.min(impact[negative])) if neg_count else 0.0
    paragraphs = [
        (
            f"The map contains {int(result.get('patches_evaluated', 0))} overlapping patch "
            f"evaluations using {int(result.get('patch_size', 0))}-pixel patches and a "
            f"{int(result.get('stride', 0))}-pixel stride. Each patch was replaced by the "
            "image's channel-mean colour, the model was run again, and its selected-class "
            "score was compared with the unmodified image."
        ),
        (
            f"Positive-impact pixels: {pos_count:,} ({pos_count / total:.1%}). "
            "These locations correspond to patches whose removal lowered the selected-class "
            "score. Negative-impact pixels: "
            f"{neg_count:,} ({neg_count / total:.1%}); removing those patches raised the score. "
            f"Near-zero pixels: {neutral_count:,} ({neutral_count / total:.1%})."
        ),
        (
            f"The largest positive average impact was {max_positive * 100:.2f} percentage "
            f"points; the most negative was {min_negative * 100:.2f} percentage points. "
            "The heatmap colours show direction and relative magnitude of score change, while "
            "the overlay places that map over the resized source image."
        ),
        (
            "Coordinates are image-map positions, not anatomical labels. A bright region means "
            "the model score was sensitive to replacing that area under this occlusion setup; "
            "it does not tell us the medical cause of the pattern."
        ),
    ]
    peak_coordinate = None
    if pos_count:
        index = np.unravel_index(int(np.argmax(impact)), impact.shape)
        y, x = int(index[0]), int(index[1])
        peak_coordinate = {
            "x_percent": round(100.0 * x / max(width - 1, 1), 1),
            "y_percent": round(100.0 * y / max(height - 1, 1), 1),
        }
        paragraphs.append(
            f"The strongest positive pixel is near x={peak_coordinate['x_percent']:.1f}% "
            f"and y={peak_coordinate['y_percent']:.1f}% of the displayed image area."
        )
    else:
        paragraphs.append(
            "No positive-impact pixels were measured in this run. The selected-class score "
            "was unchanged or increased at every evaluated location when that patch was replaced."
        )
    return {
        "positive_pixels": pos_count,
        "negative_pixels": neg_count,
        "near_zero_pixels": neutral_count,
        "positive_fraction": pos_count / total,
        "negative_fraction": neg_count / total,
        "max_positive_impact": max_positive,
        "min_negative_impact": min_negative,
        "peak_coordinate": peak_coordinate,
        "paragraphs": paragraphs,
    }


def explain_calibration(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a metric-by-metric explanation from the computed calibration object."""
    n = int(report["n"])
    positives = int(report["positive_count"])
    negatives = int(report["negative_count"])
    brier = float(report["brier_score"])
    ece = float(report["ece"])
    bins = [item for item in report["reliability_bins"] if int(item["count"]) > 0]
    threshold = float(report["threshold"])
    metrics = report["threshold_metrics"]

    paragraphs = [
        (
            f"The evaluation contains {n} labelled row(s): {positives} PNEUMONIA and "
            f"{negatives} NORMAL. Each row contributes its supplied true label and "
            "P(PNEUMONIA) score; the tool does not create or infer missing ground-truth labels."
        ),
        (
            f"Brier score = {brier:.4f}. It is the mean squared difference between each "
            "P(PNEUMONIA) score and its binary target (0 for NORMAL, 1 for PNEUMONIA); "
            "smaller values represent a smaller average squared probability error on these rows."
        ),
        (
            f"Expected calibration error (ECE) = {ece:.4f}. The scores are divided into "
            f"{int(report['n_bins'])} probability bins. Within each populated bin, the mean "
            "predicted score is compared with the observed PNEUMONIA frequency; the absolute "
            "gaps are weighted by each bin's share of the full dataset."
        ),
        (
            f"At threshold {threshold:.2f}, any row with P(PNEUMONIA) at or above the threshold "
            "is counted as PNEUMONIA; lower scores are counted as NORMAL. The resulting counts "
            f"are TP={int(metrics['tp'])}, FP={int(metrics['fp'])}, TN={int(metrics['tn'])}, "
            f"and FN={int(metrics['fn'])}."
        ),
        (
            f"From those counts, accuracy is {float(metrics['accuracy']):.1%}, precision is "
            f"{float(metrics['precision']):.1%}, recall is {float(metrics['recall']):.1%}, "
            f"specificity is {float(metrics['specificity']):.1%}, and balanced accuracy is "
            f"{float(metrics['balanced_accuracy']):.1%}. Changing the threshold changes the "
            "positive/negative assignments and therefore changes these metrics."
        ),
    ]
    if bins:
        largest_gap = max(
            bins,
            key=lambda item: abs(float(item["mean_probability"]) - float(item["observed_frequency"])),
        )
        gap = abs(float(largest_gap["mean_probability"]) - float(largest_gap["observed_frequency"]))
        paragraphs.append(
            f"The largest populated-bin calibration gap is {gap * 100:.1f} percentage points "
            f"in bin {int(largest_gap['bin'])} ({int(largest_gap['count'])} row(s)): the mean "
            f"predicted score is {_percent(float(largest_gap['mean_probability']))}, while the "
            f"observed PNEUMONIA frequency is {_percent(float(largest_gap['observed_frequency']))}."
        )
    return {"paragraphs": paragraphs, "populated_bins": len(bins)}


def explain_foundation_comparison(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """Explain actual sorted foundation-probe comparison values."""
    rows = list(comparison.get("results") or [])
    if not rows:
        return {"paragraphs": ["No compatible foundation comparison rows were returned."]}
    top = rows[0]
    paragraphs = [
        (
            f"{len(rows)} compatible foundation report(s) were compared. The ranking metric is "
            "linear-probe validation balanced accuracy: the mean of validation recall and "
            "validation specificity, so both classes contribute to the ranking."
        ),
        (
            f"The highest-ranked report is {top['foundation_method']} with validation balanced "
            f"accuracy {float(top['linear_validation_balanced_accuracy']):.1%}, based on "
            f"{int(top['validation_images'])} validation image(s). Its linear-probe accuracy is "
            f"{float(top['linear_validation_accuracy']):.1%}; its k-NN validation balanced "
            f"accuracy is {float(top['knn_validation_balanced_accuracy']):.1%}."
        ),
        (
            "Reports are compared only after their dataset fingerprint, random seed, class order, "
            "training-image count and validation-image count match. ROC-AUC, linear accuracy and "
            "k-NN balanced accuracy are retained as secondary metrics; they do not replace the "
            "primary ranking metric."
        ),
        (
            f"The top report's training-embedding effective rank is "
            f"{float(top.get('training_embedding_effective_rank') or 0.0):.2f}; its training-embedding "
            f"class-separation ratio is {float(top.get('training_embedding_class_separation_ratio') or 0.0):.3f}. "
            "Effective rank summarizes how broadly the embedding dimensions are used; the separation "
            "ratio summarizes class-centroid separation relative to within-class spread."
        ),
    ]
    if len(rows) > 1:
        second = rows[1]
        gap = (
            float(top["linear_validation_balanced_accuracy"])
            - float(second["linear_validation_balanced_accuracy"])
        )
        paragraphs.append(
            f"The first-to-second balanced-accuracy gap is {gap * 100:.2f} percentage points "
            f"({top['foundation_method']} versus {second['foundation_method']})."
        )
    paragraphs.append(
        "The result compares these supplied encoder reports on their shared internal validation "
        "split. It does not state that the top encoder will perform best on a different dataset."
    )
    return {"paragraphs": paragraphs}


def explain_report_contents(report: Mapping[str, Any]) -> list[str]:
    """Describe the real sections included in a generated research report."""
    summary = report.get("summary") or {}
    metrics = report.get("metrics") or {}
    details = report.get("details") or {}
    records = report.get("records") or []
    paragraphs = [
        f"The report is titled '{report.get('title', 'AURELIS report')}' and was generated from: "
        f"{report.get('source', 'the selected experiment data')}."
    ]
    paragraphs.append(
        f"It contains {len(summary)} summary field(s), {len(metrics)} metric group/value "
        f"field(s), {len(details)} detail field(s), and {len(records)} record row(s). "
        "The PDF presents the main narrative and tables; CSV and JSON retain the structured values."
    )
    if summary:
        paragraphs.append(
            "The summary records: " + "; ".join(f"{key} = {value}" for key, value in summary.items()) + "."
        )
    if metrics:
        paragraphs.append(
            "The measured metrics included are: " + ", ".join(str(key) for key in metrics.keys()) + "."
        )
    return paragraphs
