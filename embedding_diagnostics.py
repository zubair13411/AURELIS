"""Quantitative diagnostics for frozen foundation embeddings."""
from __future__ import annotations

import numpy as np


def calculate_embedding_diagnostics(features: np.ndarray, labels: np.ndarray) -> dict:
    """Measure embedding spectrum and training-set class geometry.

    This function is intended for the supervised training subset only. It does not
    estimate clinical usefulness or replace external-domain validation.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 2 or x.shape[0] < 4 or x.shape[1] < 1:
        raise ValueError("features must be a 2D array with at least four rows and one column.")
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError("labels must be a 1D array with one label per embedding.")
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values.")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("At least two classes are required for class-geometry diagnostics.")

    centered = x - x.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    eigenvalues = np.square(singular_values) / max(1, len(x) - 1)
    eigenvalues = eigenvalues[eigenvalues > np.finfo(np.float64).eps]
    if not len(eigenvalues):
        raise ValueError("The training embeddings have zero variance.")
    spectrum = eigenvalues / eigenvalues.sum()
    entropy = -float(np.sum(spectrum * np.log(spectrum)))
    effective_rank = float(np.exp(entropy))

    centroids = []
    within_class_squared_distances = []
    class_counts = {}
    for label in classes:
        group = x[y == label]
        centroid = group.mean(axis=0)
        centroids.append(centroid)
        class_counts[str(label)] = int(len(group))
        within = np.square(group - centroid).sum(axis=1)
        within_class_squared_distances.extend(within.tolist())

    between_squared_distance = float(np.square(centroids[0] - centroids[1]).sum())
    within_mean_squared_distance = float(np.mean(within_class_squared_distances))
    separation_ratio = between_squared_distance / max(
        within_mean_squared_distance, np.finfo(np.float64).eps
    )

    return {
        "images": int(len(x)),
        "feature_dimension": int(x.shape[1]),
        "class_counts": class_counts,
        "mean_absolute_feature_value": float(np.mean(np.abs(x))),
        "mean_feature_standard_deviation": float(np.std(x, axis=0).mean()),
        "effective_rank": effective_rank,
        "effective_rank_fraction": float(effective_rank / min(len(x) - 1, x.shape[1])),
        "between_class_centroid_distance": float(np.sqrt(between_squared_distance)),
        "mean_within_class_radius": float(np.sqrt(max(within_mean_squared_distance, 0.0))),
        "class_separation_ratio": float(separation_ratio),
        "protocol": (
            "Embedding spectrum and class-geometry summaries are calculated only from "
            "the supervised training embeddings. These diagnostics are descriptive and "
            "are not estimates of external-site generalization or clinical performance."
        ),
    }
