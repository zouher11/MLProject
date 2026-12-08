"""Contrat du benchmark étendu, avec de petits tableaux synthétiques."""
import numpy as np

from backend.expanded_benchmark import (
    BALANCING, MODELS, SELECTIONS, balanced_sample, configurations, make_pipeline,
)


def test_exactly_forty_eight_configurations_per_task():
    assert len(MODELS) == 8
    assert len(SELECTIONS) == 3
    assert len(BALANCING) == 2
    assert len(configurations()) == 48
    assert len(set(configurations())) == 48


def test_every_configuration_builds_a_pipeline():
    for model, selection, balancing in configurations():
        pipeline = make_pipeline(model, selection, balancing)
        assert list(pipeline.named_steps) == ["variance", "scaler", "selection", "model"]

    x = np.arange(400, dtype=float).reshape(40, 10)
    y = np.array(["left", "right"] * 20)
    make_pipeline("LogisticRegression", "Importance_RF_50pct", "Correction_train").fit(x, y)


def test_resampling_only_changes_models_without_class_weights():
    x = np.arange(24, dtype=float).reshape(6, 4)
    y = np.array(["rare", "rare", "common", "common", "common", "common"])
    balanced_x, balanced_y = balanced_sample(x, y, "kNN", "Correction_train")
    assert len(balanced_x) == 8
    assert dict(zip(*np.unique(balanced_y, return_counts=True))) == {"common": 4, "rare": 4}
    unchanged_x, unchanged_y = balanced_sample(x, y, "SVM", "Correction_train")
    np.testing.assert_array_equal(unchanged_x, x)
    np.testing.assert_array_equal(unchanged_y, y)
