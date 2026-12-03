"""Build, train and evaluate stationwatch classification models."""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.config import Config
from stationwatch.data import get_features_and_target


# Build the most-common-label baseline classifier.
def build_baseline(config: Config) -> DummyClassifier:
    return DummyClassifier(
        strategy="most_frequent",
        random_state=config.seed,
    )


# Build the classification model using the supplied configuration.
def build_model(config: Config) -> BaseEstimator:
    if config.model_type == "logistic_regression":
        # Scale numerical features inside the training pipeline.
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=config.logistic_c,
                        max_iter=1000,
                        random_state=config.seed,
                    ),
                ),
            ]
        )

    if config.model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=config.forest_n_estimators,
            max_depth=config.forest_max_depth,
            random_state=config.seed,
            n_jobs=1,
        )

    raise ValueError(f"Unsupported model type: {config.model_type}")


# Fit the baseline using only the training records.
def train_baseline(
    config: Config,
    training_data: pd.DataFrame,
) -> BaseEstimator:
    features, target = get_features_and_target(training_data)

    baseline = build_baseline(config)
    baseline.fit(features, target)

    return baseline


# Fit a classification model using only the training records.
def train_model(
    config: Config,
    training_data: pd.DataFrame,
) -> BaseEstimator:
    features, target = get_features_and_target(training_data)

    model = build_model(config)
    model.fit(features, target)

    return model


# Evaluate a fitted model using the supplied evaluation records.
def evaluate_model(
    model: BaseEstimator,
    evaluation_data: pd.DataFrame,
    config: Config,
) -> dict[str, float | int]:
    features, target = get_features_and_target(evaluation_data)

    # Calculate the probability of a station running empty.
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(features)[:, positive_index]

    # Convert probabilities into warning decisions.
    predictions = (probabilities >= config.warning_threshold).astype(int)

    # Calculate the four confusion matrix counts.
    tn, fp, fn, tp = confusion_matrix(
        target,
        predictions,
        labels=[0, 1],
    ).ravel()

    # Return classification metrics and operational error counts.
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(
            precision_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
