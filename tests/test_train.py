"""Tests for model training, evaluation and reproducibility."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET
from stationwatch.config import Config
from stationwatch.data import (
    get_features_and_target,
    load_data,
    split_data,
)
from stationwatch.train import (
    build_baseline,
    build_model,
    evaluate_model,
    train_baseline,
    train_model,
)


# Prepare one shared dataset split for the training tests.
@pytest.fixture(scope="module")
def prepared_split():
    return split_data(load_data(), Config(seed=42))


# Train the majority-label baseline once.
@pytest.fixture(scope="module")
def baseline(prepared_split):
    return train_baseline(Config(), prepared_split.train)


# Train both supported model types for the tests.
@pytest.fixture(
    scope="module",
    params=["logistic_regression", "random_forest"],
)
def trained_model(request, prepared_split):
    config = Config(
        model_type=request.param,
        forest_n_estimators=20,
        forest_max_depth=5,
    )

    model = train_model(config, prepared_split.train)

    return config, model


# Verify the baseline uses the most-common-label strategy.
def test_build_baseline():
    model = build_baseline(Config())

    assert isinstance(model, DummyClassifier)
    assert model.strategy == "most_frequent"


# Verify logistic regression uses scaling and configured settings.
def test_build_logistic_regression():
    config = Config(
        seed=123,
        logistic_c=0.1,
    )

    model = build_model(config)

    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["scaler"], StandardScaler)
    assert model.named_steps["model"].C == 0.1
    assert model.named_steps["model"].random_state == 123


# Verify random forest uses the configured settings.
def test_build_random_forest():
    config = Config(
        seed=123,
        model_type="random_forest",
        forest_n_estimators=25,
        forest_max_depth=4,
    )

    model = build_model(config)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 25
    assert model.max_depth == 4
    assert model.random_state == 123


# Verify the baseline predicts only the majority label.
def test_baseline_predictions(baseline, prepared_split):
    features, _ = get_features_and_target(prepared_split.validation)

    predictions = baseline.predict(features)

    assert np.all(predictions == 0)


# Verify baseline metrics expose the weakness of accuracy alone.
def test_baseline_metrics(baseline, prepared_split):
    metrics = evaluate_model(
        baseline,
        prepared_split.validation,
        Config(),
    )

    assert metrics["accuracy"] > 0.70
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["roc_auc"] == 0.5

    assert metrics["tp"] == 0
    assert metrics["fp"] == 0

    assert metrics["fn"] == int(prepared_split.validation[TARGET].sum())


# Verify both models outperform the baseline on validation F1.
def test_model_beats_baseline(
    trained_model,
    baseline,
    prepared_split,
):
    config, model = trained_model

    baseline_metrics = evaluate_model(
        baseline,
        prepared_split.validation,
        config,
    )

    model_metrics = evaluate_model(
        model,
        prepared_split.validation,
        config,
    )

    assert model_metrics["f1"] > baseline_metrics["f1"]


# Verify predicted probabilities have valid values and dimensions.
def test_probability_range(trained_model, prepared_split):
    _, model = trained_model

    features, _ = get_features_and_target(prepared_split.validation)

    probabilities = model.predict_proba(features)

    assert probabilities.shape == (1200, 2)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


# Verify that every required evaluation metric is returned.
def test_metric_names(trained_model, prepared_split):
    config, model = trained_model

    metrics = evaluate_model(
        model,
        prepared_split.validation,
        config,
    )

    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "tn",
        "fp",
        "fn",
        "tp",
    }


# Verify that all classification scores are between zero and one.
def test_metric_ranges(trained_model, prepared_split):
    config, model = trained_model

    metrics = evaluate_model(
        model,
        prepared_split.validation,
        config,
    )

    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ):
        assert 0.0 <= metrics[name] <= 1.0


# Verify confusion matrix counts account for every validation row.
def test_confusion_matrix_totals(
    trained_model,
    prepared_split,
):
    config, model = trained_model

    metrics = evaluate_model(
        model,
        prepared_split.validation,
        config,
    )

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    assert tn + fp + fn + tp == 1200

    actual_positive = int(prepared_split.validation[TARGET].sum())

    assert fn + tp == actual_positive
    assert tn + fp == 1200 - actual_positive

    assert all(type(count) is int and count >= 0 for count in (tn, fp, fn, tp))


# Verify that identical settings reproduce exact validation metrics.
@pytest.mark.parametrize(
    "model_type",
    ["logistic_regression", "random_forest"],
)
def test_identical_metrics_and_fingerprint(model_type):
    config = Config(
        seed=42,
        model_type=model_type,
        forest_n_estimators=20,
    )

    dataset = load_data()

    first_split = split_data(dataset, config)
    second_split = split_data(dataset, config)

    first_model = train_model(config, first_split.train)
    second_model = train_model(config, second_split.train)

    first_metrics = evaluate_model(
        first_model,
        first_split.validation,
        config,
    )

    second_metrics = evaluate_model(
        second_model,
        second_split.validation,
        config,
    )

    assert first_split.fingerprint == second_split.fingerprint

    # Require exact equality, not approximate equality.
    assert first_metrics == second_metrics


# Provide controlled probabilities for hand-worked metric tests.
class FixedProbabilityModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        positive = np.array([0.1, 0.8, 0.4, 0.5])

        return np.column_stack((1.0 - positive, positive))


# Verify the confusion matrix and threshold using known outcomes.
def test_hand_worked_metrics():
    data = pd.DataFrame(
        np.zeros((4, len(FEATURES))),
        columns=FEATURES,
    )

    data[TARGET] = [0, 0, 1, 1]

    metrics = evaluate_model(
        FixedProbabilityModel(),
        data,
        Config(warning_threshold=0.5),
    )

    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


# Verify that changing the threshold changes warning decisions.
def test_configurable_warning_threshold():
    data = pd.DataFrame(
        np.zeros((4, len(FEATURES))),
        columns=FEATURES,
    )

    data[TARGET] = [0, 0, 1, 1]

    model = FixedProbabilityModel()

    lower = evaluate_model(
        model,
        data,
        Config(warning_threshold=0.4),
    )

    higher = evaluate_model(
        model,
        data,
        Config(warning_threshold=0.6),
    )

    assert lower["tp"] == 2
    assert lower["fn"] == 0

    assert higher["tp"] == 0
    assert higher["fn"] == 2
