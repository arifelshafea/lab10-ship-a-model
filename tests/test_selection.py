"""Tests for seed comparison and validation-based model selection."""

from dataclasses import asdict, replace

import pandas as pd
import pytest

from stationwatch import cli, selection
from stationwatch.config import Config
from stationwatch.data import load_data, split_data
from stationwatch.selection import (
    leading_candidates,
    select_candidate,
)


# Create a sample experiment record for selection tests.
def make_record(name, config, f1, run_type="sweep"):
    return {
        "run_name": name,
        "run_type": run_type,
        "settings": asdict(config),
        "validation_metrics": {"f1": f1},
    }


# Create a sample seed comparison summary.
def make_summary(name, config, mean_f1):
    return {
        "candidate": name,
        "model_type": config.model_type,
        "logistic_c": config.logistic_c,
        "forest_max_depth": config.forest_max_depth,
        "forest_n_estimators": config.forest_n_estimators,
        "mean_f1": mean_f1,
    }


# Provide sample model configurations.
@pytest.fixture
def candidates():
    logistic = Config(logistic_c=1.0)

    forest_small = Config(
        model_type="random_forest",
        forest_max_depth=5,
    )

    forest_large = Config(
        model_type="random_forest",
        forest_max_depth=10,
    )

    return logistic, forest_small, forest_large


# Verify that only the three leading sweep candidates are selected.
def test_leading_candidates(candidates):
    logistic, forest_small, forest_large = candidates

    records = [
        make_record("logistic", logistic, 0.65),
        make_record("forest_small", forest_small, 0.66),
        make_record("forest_large", forest_large, 0.67),
        make_record("weaker_model", logistic, 0.50),
        make_record("baseline", logistic, 0.0, "baseline"),
        make_record("repeat", logistic, 0.99, "seed_repeat"),
    ]

    leaders = leading_candidates(records)

    assert [record["run_name"] for record in leaders] == [
        "forest_large",
        "forest_small",
        "logistic",
    ]


# Verify that an empty sweep produces a clear error.
def test_no_sweep_candidates():
    with pytest.raises(ValueError, match="No sweep candidates"):
        leading_candidates([])


# Verify that a clearly better model is selected.
def test_select_clear_winner(candidates):
    logistic, forest_small, forest_large = candidates

    records = [
        make_record("logistic", logistic, 0.60),
        make_record("forest_small", forest_small, 0.65),
        make_record("forest_large", forest_large, 0.72),
    ]

    summaries = [
        make_summary("logistic", logistic, 0.60),
        make_summary("forest_small", forest_small, 0.65),
        make_summary("forest_large", forest_large, 0.72),
    ]

    result = select_candidate(Config(), records, summaries)

    assert result["selected_candidate"] == "forest_large"
    assert result["effectively_tied_candidates"] == ["forest_large"]
    assert result["test_set_evaluated"] is False


# Verify that logistic regression is preferred in a practical tie.
def test_tie_prefers_logistic_regression(candidates):
    logistic, forest_small, forest_large = candidates

    records = [
        make_record("logistic", logistic, 0.648),
        make_record("forest_small", forest_small, 0.652),
        make_record("forest_large", forest_large, 0.655),
    ]

    summaries = [
        make_summary("logistic", logistic, 0.648),
        make_summary("forest_small", forest_small, 0.652),
        make_summary("forest_large", forest_large, 0.655),
    ]

    result = select_candidate(Config(), records, summaries)

    assert result["selected_candidate"] == "logistic"

    assert set(result["effectively_tied_candidates"]) == {
        "logistic",
        "forest_small",
        "forest_large",
    }

    assert "simpler model" in result["selection_reason"]


# Verify that the shallower forest is preferred in a forest-only tie.
def test_tie_prefers_shallower_forest(candidates):
    _, forest_small, forest_large = candidates

    records = [
        make_record("forest_small", forest_small, 0.650),
        make_record("forest_large", forest_large, 0.655),
    ]

    summaries = [
        make_summary("forest_small", forest_small, 0.650),
        make_summary("forest_large", forest_large, 0.655),
    ]

    result = select_candidate(Config(), records, summaries)

    assert result["selected_candidate"] == "forest_small"


# Verify that the shipped model uses the original configured seed.
def test_selection_preserves_original_seed(candidates):
    logistic, _, _ = candidates

    config = Config(seed=42, split_seed=42)

    records = [
        make_record(
            "logistic",
            replace(logistic, seed=2026),
            0.65,
        )
    ]

    summaries = [make_summary("logistic", logistic, 0.65)]

    result = select_candidate(config, records, summaries)

    assert result["selected_settings"]["seed"] == 42
    assert result["selected_settings"]["split_seed"] == 42


# Verify that selection requires seed comparison evidence.
def test_empty_seed_summaries():
    with pytest.raises(ValueError, match="No seed comparison"):
        select_candidate(Config(), [], [])


# Verify the complete validation-only comparison workflow.
def test_full_comparison(tmp_path, monkeypatch):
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

    original_evaluate = cli.evaluate_model

    # Confirm that the complete workflow creates only one split.
    def tracked_split(data, settings):
        split_calls.append(settings)
        return prepared

    # Refuse any evaluation that uses non-validation records.
    def tracked_evaluate(model, data, settings):
        assert data.index.equals(prepared.validation.index)

        evaluation_calls.append(settings)

        return original_evaluate(model, data, settings)

    monkeypatch.setattr(cli, "split_data", tracked_split)
    monkeypatch.setattr(cli, "evaluate_model", tracked_evaluate)
    monkeypatch.setattr(selection, "evaluate_model", tracked_evaluate)

    result = cli.run_comparison(config)

    # Verify one split and all sixteen validation evaluations.
    assert len(split_calls) == 1
    assert len(evaluation_calls) == 16

    # Verify the generated reports.
    reports_dir = tmp_path / "reports"

    assert (reports_dir / "results.csv").is_file()
    assert (reports_dir / "seed_comparison.csv").is_file()
    assert (reports_dir / "selection.json").is_file()

    # Verify all baseline, sweep and seed repetition records.
    results = pd.read_csv(reports_dir / "results.csv")

    assert len(results) == 16

    assert results["run_type"].value_counts().to_dict() == {
        "baseline": 1,
        "sweep": 6,
        "seed_repeat": 9,
    }

    assert results["data_fingerprint"].nunique() == 1

    # Verify three distinct seeds for each repeated candidate.
    repeats = results[results["run_type"] == "seed_repeat"]

    assert set(repeats["config_seed"]) == {42, 123, 2026}
    assert set(repeats["config_split_seed"]) == {42}

    # Verify the saved seed statistics.
    summaries = pd.read_csv(reports_dir / "seed_comparison.csv")

    assert len(summaries) == 3

    for _, row in summaries.iterrows():
        scores = [
            row["f1_seed_42"],
            row["f1_seed_123"],
            row["f1_seed_2026"],
        ]

        assert row["mean_f1"] == pytest.approx(sum(scores) / 3)
        assert row["min_f1"] == pytest.approx(min(scores))
        assert row["max_f1"] == pytest.approx(max(scores))

        assert row["f1_range"] == pytest.approx(max(scores) - min(scores))

    # Verify that the selected model remains validation-based.
    assert result["test_set_evaluated"] is False
    assert result["data_fingerprint"] == prepared.fingerprint

    assert result["selected_candidate"] in (result["effectively_tied_candidates"])

    # Confirm that no final test report was generated.
    assert not (reports_dir / "final.json").exists()
