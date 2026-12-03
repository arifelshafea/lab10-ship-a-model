"""Tests for the command-line interface and validation sweep."""

from dataclasses import replace

import pandas as pd
import pytest

from stationwatch import cli
from stationwatch.config import Config
from stationwatch.data import load_data, split_data
from stationwatch.tracking import RunTracker


# Remove external settings to keep CLI tests independent.
@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import os

    for name in list(os.environ):
        if name.startswith("STATIONWATCH_"):
            monkeypatch.delenv(name)


# Verify that the sweep contains six different configurations.
def test_build_candidates():
    candidates = cli.build_candidates(Config())

    assert len(candidates) == 6

    names = [name for name, _ in candidates]

    assert len(set(names)) == 6

    logistic = [
        config for _, config in candidates if config.model_type == "logistic_regression"
    ]

    forest = [
        config for _, config in candidates if config.model_type == "random_forest"
    ]

    assert len(logistic) == 3
    assert len(forest) == 3

    assert {config.logistic_c for config in logistic} == {
        0.01,
        0.1,
        1.0,
    }

    assert {config.forest_max_depth for config in forest} == {
        3,
        5,
        10,
    }


# Verify that candidates preserve shared experiment settings.
def test_candidates_preserve_shared_settings():
    base = Config(
        seed=123,
        split_seed=42,
        warning_threshold=0.65,
        forest_n_estimators=20,
    )

    candidates = cli.build_candidates(base)

    for _, config in candidates:
        assert config.seed == 123
        assert config.split_seed == 42
        assert config.warning_threshold == 0.65
        assert config.forest_n_estimators == 20
        assert config.runs_dir == base.runs_dir
        assert config.reports_dir == base.reports_dir
        assert config.registry_dir == base.registry_dir


# Verify actual CLI precedence over YAML and environment settings.
@pytest.mark.parametrize(
    "environment_seed, cli_seed, expected_seed",
    [
        (None, None, 10),
        (20, None, 20),
        (20, 30, 30),
        (None, 30, 30),
    ],
)
def test_cli_config_precedence(
    tmp_path,
    monkeypatch,
    environment_seed,
    cli_seed,
    expected_seed,
):
    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        "seed: 10\n",
        encoding="utf-8",
    )

    if environment_seed is not None:
        monkeypatch.setenv(
            "STATIONWATCH_SEED",
            str(environment_seed),
        )

    captured = []

    # Capture the configuration without training models.
    monkeypatch.setattr(
        cli,
        "run_sweep",
        captured.append,
    )

    arguments = [
        "sweep",
        "--config",
        str(config_path),
    ]

    if cli_seed is not None:
        arguments.extend(["--seed", str(cli_seed)])

    cli.main(arguments)

    assert len(captured) == 1
    assert captured[0].seed == expected_seed


# Verify numeric and text CLI overrides.
def test_cli_override_types(monkeypatch):
    captured = []

    monkeypatch.setattr(
        cli,
        "run_sweep",
        captured.append,
    )

    cli.main(
        [
            "sweep",
            "--seed",
            "123",
            "--split-seed",
            "42",
            "--warning-threshold",
            "0.65",
            "--forest-n-estimators",
            "20",
            "--runs-dir",
            "custom_runs",
        ]
    )

    config = captured[0]

    assert config.seed == 123
    assert config.split_seed == 42
    assert config.warning_threshold == 0.65
    assert config.forest_n_estimators == 20
    assert config.runs_dir == "custom_runs"


# Verify that misspelled CLI settings stop execution.
def test_cli_rejects_unknown_argument(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["sweep", "--seeed", "42"])

    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


# Verify that invalid CLI settings stop execution clearly.
@pytest.mark.parametrize(
    "arguments, expected_message",
    [
        (["--seed", "-1"], "seed"),
        (
            ["--warning-threshold", "1.5"],
            "warning_threshold",
        ),
        (
            ["--model-type", "invalid"],
            "model_type",
        ),
        (
            ["--forest-n-estimators", "0"],
            "forest_n_estimators",
        ),
    ],
)
def test_cli_rejects_invalid_settings(
    arguments,
    expected_message,
    capsys,
):
    with pytest.raises(SystemExit) as error:
        cli.main(["sweep", *arguments])

    assert error.value.code == 2
    assert expected_message in capsys.readouterr().err


# Verify the complete validation sweep using real models.
def test_validation_sweep(tmp_path, monkeypatch, capsys):
    config = Config(
        seed=42,
        split_seed=42,
        forest_n_estimators=10,
        runs_dir=str(tmp_path / "runs"),
        reports_dir=str(tmp_path / "reports"),
        registry_dir=str(tmp_path / "registry"),
    )

    prepared = split_data(load_data(), config)

    split_calls = []
    evaluation_calls = []
    training_calls = []

    original_evaluate = cli.evaluate_model
    original_train = cli.train_model
    original_baseline = cli.train_baseline

    # Verify that the sweep creates only one data split.
    def tracked_split(data, settings):
        split_calls.append(settings)
        return prepared

    # Ensure all evaluations use validation records only.
    def tracked_evaluate(model, data, settings):
        assert data.index.equals(prepared.validation.index)

        evaluation_calls.append(settings)

        return original_evaluate(model, data, settings)

    # Ensure all candidate models use training records only.
    def tracked_train(settings, data):
        assert data.index.equals(prepared.train.index)

        training_calls.append(settings)

        return original_train(settings, data)

    # Ensure the baseline also uses training records only.
    def tracked_baseline(settings, data):
        assert data.index.equals(prepared.train.index)

        training_calls.append(settings)

        return original_baseline(settings, data)

    monkeypatch.setattr(cli, "split_data", tracked_split)
    monkeypatch.setattr(cli, "evaluate_model", tracked_evaluate)
    monkeypatch.setattr(cli, "train_model", tracked_train)
    monkeypatch.setattr(cli, "train_baseline", tracked_baseline)

    records = cli.run_sweep(config)

    assert len(split_calls) == 1
    assert len(training_calls) == 7
    assert len(evaluation_calls) == 7

    assert len(records) == 7

    baseline = [record for record in records if record["run_type"] == "baseline"]

    candidates = [record for record in records if record["run_type"] == "sweep"]

    assert len(baseline) == 1
    assert len(candidates) == 6

    # Verify that all runs used identical training records.
    assert {record["data_fingerprint"] for record in records} == {prepared.fingerprint}

    # Verify that all runs use validation metrics only.
    assert all("test_metrics" not in record for record in records)

    # Verify that the candidates outperform the baseline.
    baseline_f1 = baseline[0]["validation_metrics"]["f1"]

    assert baseline_f1 == 0.0

    assert all(
        record["validation_metrics"]["f1"] > baseline_f1 for record in candidates
    )

    # Verify that every experiment was saved to the run log.
    tracker = RunTracker(config.runs_dir)

    assert tracker.load_runs() == records

    # Verify the actual contents of the generated CSV report.
    results_path = tmp_path / "reports" / "results.csv"

    assert results_path.is_file()

    results = pd.read_csv(results_path)

    assert len(results) == 7
    assert "val_f1" in results.columns
    assert "val_fn" in results.columns
    assert "val_fp" in results.columns

    assert not any(column.startswith("test_") for column in results.columns)

    # Verify that the final test report has not been created.
    assert not (tmp_path / "reports" / "final.json").exists()

    output = capsys.readouterr().out

    assert "Test set has not been evaluated." in output


# Verify that previous experiments cannot change current selection.
def test_sweep_ignores_previous_runs(
    tmp_path,
    monkeypatch,
    capsys,
):
    config = Config(
        runs_dir=str(tmp_path / "runs"),
        reports_dir=str(tmp_path / "reports"),
        registry_dir=str(tmp_path / "registry"),
    )

    tracker = RunTracker(config.runs_dir)

    # Insert an older experiment with an artificially high F1.
    tracker.log_run(
        "old_experiment",
        "sweep",
        config,
        "a" * 64,
        {"f1": 1.0},
    )

    # Use a lightweight candidate for this isolation test.
    monkeypatch.setattr(
        cli,
        "build_candidates",
        lambda settings: [
            (
                "current_candidate",
                replace(settings, logistic_c=0.1),
            )
        ],
    )

    records = cli.run_sweep(config)

    assert len(records) == 2
    assert len(tracker.load_runs()) == 3

    assert all(record["run_name"] != "old_experiment" for record in records)

    results = pd.read_csv(tmp_path / "reports" / "results.csv")

    assert len(results) == 2
    assert "old_experiment" not in results["run_name"].values

    output = capsys.readouterr().out

    assert "current_candidate" in output
    assert "old_experiment" not in output
