import numpy as np
import pytest

from embedding_diagnostics import calculate_embedding_diagnostics


def test_embedding_diagnostics_measure_rank_and_class_geometry():
    rng = np.random.default_rng(42)
    class_zero = rng.normal(loc=(-2.0, 0.0, 0.0), scale=0.25, size=(20, 3))
    class_one = rng.normal(loc=(2.0, 0.0, 0.0), scale=0.25, size=(20, 3))
    features = np.vstack((class_zero, class_one))
    labels = np.array([0] * 20 + [1] * 20)

    result = calculate_embedding_diagnostics(features, labels)

    assert result["images"] == 40
    assert result["feature_dimension"] == 3
    assert result["effective_rank"] > 1
    assert 0 < result["effective_rank_fraction"] <= 1
    assert result["class_separation_ratio"] > 10
    assert result["class_counts"] == {"0": 20, "1": 20}
    assert "training embeddings" in result["protocol"]


def test_embedding_diagnostics_reject_non_finite_and_single_class_inputs():
    labels = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="non-finite"):
        calculate_embedding_diagnostics(
            np.array([[0.0], [1.0], [np.nan], [3.0]]), labels
        )
    with pytest.raises(ValueError, match="At least two classes"):
        calculate_embedding_diagnostics(np.arange(8.0).reshape(4, 2), np.zeros(4))


def test_embedding_diagnostics_rejects_zero_variance_features():
    with pytest.raises(ValueError, match="zero variance"):
        calculate_embedding_diagnostics(np.ones((4, 3)), np.array([0, 0, 1, 1]))
