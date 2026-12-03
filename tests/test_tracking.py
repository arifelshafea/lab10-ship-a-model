"""Tests for experiment tracking, model selection and CSV reporting."""

import json
import subprocess
from dataclasses import asdict

import pandas as pd
import pytest

from stationwatch.config import Config
from stationwatch.tracking import RunTracker, get_git_commit

# Use a valid example SHA-256 fingerprint for tracking tests.
FINGERPRINT = "a" * 64


# Create an isolated experiment tracker for each test.
@pytest.fixture
def tracker(tmp_path):
    return RunTracker(tmp_path / "runs")


# Provide example validation metrics.
@pytest.fixture
def metrics():
    return {
        "accuracy": 0.85,
        "precision": 0.75,
        "recall": 0.60,
        "f1": 0.6666666666666666,
        "roc_auc": 0.88,
        "average_precision": 0.80,
        "tn": 839,
        "fp": 60,
        "fn": 120,
        "tp": 181,
    }


# Verify that the tracker creates its output directory.
def test_tracker_creates_directory(tracker):
    assert tracker.runs_dir.is_dir()
    assert tracker.log_path.name == "runs.jsonl"


# Verify that a new tracker has no recorded experiments.
def test_empty_run_log(tracker):
    assert tracker.load_runs() == []


# Verify that all required experiment information is recorded.
def test_log_run(tracker, metrics):
    config = Config()

    record = tracker.log_run(
        "logistic_c1",
        "sweep",
        config,
        FINGERPRINT,
        metrics,
    )

    assert tracker.log_path.exists()

    assert record["run_name"] == "logistic_c1"
    assert record["run_type"] == "sweep"
    assert record["settings"] == asdict(config)
    assert record["data_fingerprint"] == FINGERPRINT
    assert record["validation_metrics"] == metrics

    assert record["run_id"]
    assert record["timestamp"]
    assert record["git_commit"]

    assert "test_metrics" not in record

    # Independently verify the actual saved JSON record.
    saved = json.loads(tracker.log_path.read_text(encoding="utf-8"))

    assert saved == record
    assert tracker.load_runs() == [record]


# Verify that additional runs do not overwrite previous runs.
def test_append_only_logging(tracker, metrics):
    first = tracker.log_run(
        "first_run",
        "sweep",
        Config(logistic_c=0.1),
        FINGERPRINT,
        metrics,
    )

    second = tracker.log_run(
        "second_run",
        "sweep",
        Config(logistic_c=1.0),
        FINGERPRINT,
        metrics,
    )

    records = tracker.load_runs()

    assert len(records) == 2
    assert records == [first, second]
    assert first["run_id"] != second["run_id"]

    lines = tracker.log_path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2


# Verify selection using validation F1 rather than accuracy.
def test_best_run_uses_f1(tracker):
    tracker.log_run(
        "higher_accuracy",
        "sweep",
        Config(),
        FINGERPRINT,
        {"f1": 0.60, "accuracy": 0.90},
    )

    tracker.log_run(
        "higher_f1",
        "sweep",
        Config(logistic_c=0.1),
        FINGERPRINT,
        {"f1": 0.75, "accuracy": 0.85},
    )

    best = tracker.best_run()

    assert best["run_name"] == "higher_f1"
    assert best["validation_metrics"]["f1"] == 0.75


# Verify that baseline and seed repeats are excluded from selection.
def test_best_run_filters_run_types(tracker):
    tracker.log_run(
        "baseline",
        "baseline",
        Config(),
        FINGERPRINT,
        {"f1": 0.0},
    )

    tracker.log_run(
        "sweep_candidate",
        "sweep",
        Config(),
        FINGERPRINT,
        {"f1": 0.70},
    )

    tracker.log_run(
        "seed_repeat",
        "seed_repeat",
        Config(seed=123),
        FINGERPRINT,
        {"f1": 0.80},
    )

    assert tracker.best_run()["run_name"] == "sweep_candidate"

    assert tracker.best_run(run_type="seed_repeat")["run_name"] == "seed_repeat"


# Verify that another validation metric can be selected explicitly.
def test_best_run_custom_metric(tracker):
    tracker.log_run(
        "first",
        "sweep",
        Config(),
        FINGERPRINT,
        {"f1": 0.70, "roc_auc": 0.80},
    )

    tracker.log_run(
        "second",
        "sweep",
        Config(),
        FINGERPRINT,
        {"f1": 0.65, "roc_auc": 0.90},
    )

    best = tracker.best_run(metric="roc_auc")

    assert best["run_name"] == "second"


# Verify that an empty log cannot produce a best run.
def test_best_run_empty_log(tracker):
    with pytest.raises(ValueError, match="No recorded runs"):
        tracker.best_run()


# Verify that an unknown evaluation metric is rejected.
def test_unknown_validation_metric(tracker, metrics):
    tracker.log_run(
        "candidate",
        "sweep",
        Config(),
        FINGERPRINT,
        metrics,
    )

    with pytest.raises(ValueError, match="Unknown validation metric"):
        tracker.best_run(metric="invalid_metric")


# Verify that CSV reports contain settings and validation scores.
def test_export_results(tracker, metrics, tmp_path):
    first = tracker.log_run(
        "logistic",
        "sweep",
        Config(logistic_c=0.1),
        FINGERPRINT,
        metrics,
    )

    second = tracker.log_run(
        "forest",
        "sweep",
        Config(model_type="random_forest"),
        FINGERPRINT,
        metrics,
    )

    output = tmp_path / "reports" / "results.csv"

    result_path = tracker.export_results(
        [first, second],
        output,
    )

    assert result_path == output
    assert output.is_file()

    results = pd.read_csv(output)

    assert len(results) == 2

    assert list(results["run_name"]) == [
        "logistic",
        "forest",
    ]

    assert results.loc[0, "config_logistic_c"] == 0.1

    assert results.loc[1, "config_model_type"] == "random_forest"

    assert results.loc[0, "val_f1"] == pytest.approx(metrics["f1"])

    assert results.loc[0, "val_fn"] == metrics["fn"]
    assert results.loc[0, "val_fp"] == metrics["fp"]
    assert results.loc[0, "val_tn"] == metrics["tn"]
    assert results.loc[0, "val_tp"] == metrics["tp"]

    assert results.loc[0, "data_fingerprint"] == FINGERPRINT
    assert results.loc[0, "git_commit"] == first["git_commit"]

    assert not any(column.startswith("test_") for column in results.columns)


# Verify that export includes only explicitly supplied runs.
def test_export_selected_records(tracker, metrics, tmp_path):
    tracker.log_run(
        "old_run",
        "sweep",
        Config(),
        FINGERPRINT,
        metrics,
    )

    current = tracker.log_run(
        "current_run",
        "sweep",
        Config(),
        FINGERPRINT,
        metrics,
    )

    output = tracker.export_results(
        [current],
        tmp_path / "results.csv",
    )

    results = pd.read_csv(output)

    assert len(results) == 1
    assert results.loc[0, "run_name"] == "current_run"


# Verify that exporting an empty run collection is rejected.
def test_export_empty_records(tracker, tmp_path):
    with pytest.raises(ValueError, match="No experiment records"):
        tracker.export_results(
            [],
            tmp_path / "results.csv",
        )


# Verify rejection of invalid experiment types.
@pytest.mark.parametrize(
    "run_type",
    ["invalid", "", "test"],
)
def test_invalid_run_type(tracker, metrics, run_type):
    with pytest.raises(ValueError, match="Invalid run_type"):
        tracker.log_run(
            "candidate",
            run_type,
            Config(),
            FINGERPRINT,
            metrics,
        )

    assert tracker.load_runs() == []


# Verify rejection of invalid experiment names.
@pytest.mark.parametrize("run_name", ["", "   "])
def test_invalid_run_name(tracker, metrics, run_name):
    with pytest.raises(ValueError, match="run_name"):
        tracker.log_run(
            run_name,
            "sweep",
            Config(),
            FINGERPRINT,
            metrics,
        )


# Verify rejection of invalid training fingerprints.
@pytest.mark.parametrize(
    "fingerprint",
    ["", "abc", "z" * 64],
)
def test_invalid_fingerprint(tracker, metrics, fingerprint):
    with pytest.raises(ValueError, match="fingerprint"):
        tracker.log_run(
            "candidate",
            "sweep",
            Config(),
            fingerprint,
            metrics,
        )


# Verify that the primary validation metric is required.
def test_missing_f1_metric(tracker):
    with pytest.raises(ValueError, match="must include f1"):
        tracker.log_run(
            "candidate",
            "sweep",
            Config(),
            FINGERPRINT,
            {"accuracy": 0.85},
        )


# Verify that corrupted experiment logs produce a clear error.
def test_corrupted_run_log(tracker, metrics):
    tracker.log_run(
        "valid_run",
        "sweep",
        Config(),
        FINGERPRINT,
        metrics,
    )

    with tracker.log_path.open("a", encoding="utf-8") as file:
        file.write("{invalid JSON}\n")

    with pytest.raises(ValueError, match="line 2"):
        tracker.load_runs()


# Verify retrieval of the current Git commit.
def test_get_git_commit():
    expected = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert get_git_commit() == expected


# Verify fallback when Git information cannot be retrieved.
@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Git is unavailable"),
        subprocess.CalledProcessError(1, ["git"]),
        subprocess.TimeoutExpired(["git"], 5),
    ],
)
def test_git_commit_fallback(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        "stationwatch.tracking.subprocess.run",
        fail,
    )

    assert get_git_commit() == "unknown"
