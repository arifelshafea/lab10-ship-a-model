"""Tests for the complete model reproduction workflow."""

from unittest.mock import Mock

import pytest

from stationwatch import cli, ship
from stationwatch.config import Config


# Verify that reproduction prepares the data split only once.
def test_reproduction_prepares_split_once(tmp_path, monkeypatch):
    config = Config(reports_dir=str(tmp_path))
    prepared = Mock()

    prepare = Mock(return_value=(config, prepared))
    compare = Mock()
    release = Mock()

    monkeypatch.setattr(ship, "prepare_experiment", prepare)
    monkeypatch.setattr(ship, "run_comparison", compare)
    monkeypatch.setattr(ship, "release_model", release)

    ship.reproduce_model(config)

    prepare.assert_called_once_with(config)
    compare.assert_called_once_with(config, prepared)
    release.assert_called_once_with(config, prepared)


# Verify that comparison reuses an existing data partition.
def test_comparison_reuses_existing_split(tmp_path, monkeypatch):
    config = Config(
        split_seed=42,
        reports_dir=str(tmp_path / "reports"),
        runs_dir=str(tmp_path / "runs"),
    )

    prepared = Mock()

    prepare = Mock(side_effect=AssertionError("Data must not be split again."))

    execute = Mock(side_effect=RuntimeError("Reached validation experiments."))

    monkeypatch.setattr(cli, "prepare_experiment", prepare)
    monkeypatch.setattr(cli, "execute_validation_runs", execute)

    with pytest.raises(
        RuntimeError,
        match="Reached validation experiments",
    ):
        cli.run_comparison(config, prepared)

    prepare.assert_not_called()
    execute.assert_called_once()

    assert execute.call_args.args[1] is prepared


# Verify that reproduction protects existing final reports.
def test_reproduction_protects_existing_report(
    tmp_path,
    monkeypatch,
):
    config = Config(reports_dir=str(tmp_path))

    final_path = tmp_path / "final.json"
    original_content = '{"test_evaluation_count": 1}'

    final_path.write_text(
        original_content,
        encoding="utf-8",
    )

    prepare = Mock()
    compare = Mock()
    release = Mock()

    monkeypatch.setattr(ship, "prepare_experiment", prepare)
    monkeypatch.setattr(ship, "run_comparison", compare)
    monkeypatch.setattr(ship, "release_model", release)

    with pytest.raises(ValueError, match="already exist"):
        ship.reproduce_model(config)

    prepare.assert_not_called()
    compare.assert_not_called()
    release.assert_not_called()

    assert final_path.read_text(encoding="utf-8") == original_content


# Verify that the shipping parser supports both commands.
@pytest.mark.parametrize("command", ["release", "reproduce"])
def test_shipping_parser(command):
    parser = cli.build_parser(commands=("release", "reproduce"))

    args = parser.parse_args([command, "--config", "configs/base.yaml"])

    assert args.command == command
    assert args.config == "configs/base.yaml"
