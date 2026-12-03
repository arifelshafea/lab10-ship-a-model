"""Tests for final evaluation, model versioning and model cards."""

import json
from dataclasses import replace

import pytest

from stationwatch import cli, finalize, release
from stationwatch.card import generate_model_card
from stationwatch.config import Config
from stationwatch.data import load_data, split_data
from stationwatch.registry import ModelRegistry, file_hash
from stationwatch.release import release_model, save_version


# Create isolated release artifacts for the combined tests.
@pytest.fixture(scope="module")
def completed_release(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")

    config = Config(
        seed=42,
        split_seed=42,
        forest_n_estimators=10,
        runs_dir=str(root / "runs"),
        reports_dir=str(root / "reports"),
        registry_dir=str(root / "registry"),
    )

    prepared = split_data(load_data(), config)

    # Generate validation evidence without accessing test scores.
    cli.run_comparison(config)

    # Count actual held-out test evaluation calls.
    evaluation_calls = []
    original_evaluate = finalize.evaluate_model

    def tracked_evaluate(model, data, settings):
        assert data.index.equals(prepared.test.index)

        evaluation_calls.append(settings)

        return original_evaluate(model, data, settings)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            finalize,
            "evaluate_model",
            tracked_evaluate,
        )

        result = release_model(config, prepared)

    return config, prepared, result, evaluation_calls


# Verify that the selected model is evaluated exactly once.
def test_single_test_evaluation(completed_release):
    _, _, result, calls = completed_release

    assert len(calls) == 1

    report = result["report"]

    assert report["test_evaluation_count"] == 1

    assert calls[0].model_type == report["settings"]["model_type"]
    assert calls[0].seed == report["settings"]["seed"]


# Verify the actual saved final evaluation report.
def test_final_report(completed_release):
    config, prepared, result, _ = completed_release

    from pathlib import Path

    path = Path(config.reports_dir) / "final.json"

    assert path.is_file()

    report = json.loads(path.read_text(encoding="utf-8"))

    assert report == result["report"]
    assert report["data_fingerprint"] == prepared.fingerprint

    assert report["data_sizes"] == {
        "train": 3600,
        "validation": 1200,
        "test": 1200,
    }

    metrics = report["test_metrics"]

    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == 1200

    assert report["test_evaluation_count"] == 1


# Verify that repeated test evaluation is refused.
def test_repeated_evaluation_refused(
    completed_release,
    monkeypatch,
):
    config, prepared, _, _ = completed_release

    def forbidden_evaluation(*args, **kwargs):
        pytest.fail("Test evaluation must not run again.")

    monkeypatch.setattr(
        finalize,
        "evaluate_model",
        forbidden_evaluation,
    )

    with pytest.raises(ValueError, match="already exist"):
        finalize.finalize_model(config, prepared)


# Verify that missing validation evidence stops finalization.
def test_missing_selection(tmp_path):
    config = Config(reports_dir=str(tmp_path))

    with pytest.raises(ValueError, match="Selection report not found"):
        finalize.finalize_model(config)


# Verify that a mismatched training fingerprint is rejected.
def test_fingerprint_mismatch(completed_release, tmp_path):
    config, prepared, _, _ = completed_release

    from pathlib import Path

    selection_path = Path(config.reports_dir) / "selection.json"

    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    selection["data_fingerprint"] = "a" * 64

    destination = tmp_path / "selection.json"

    destination.write_text(
        json.dumps(selection),
        encoding="utf-8",
    )

    settings = replace(config, reports_dir=str(tmp_path))

    with pytest.raises(ValueError, match="fingerprint does not match"):
        finalize.finalize_model(settings, prepared)


# Verify that both complete model versions exist.
def test_release_versions(completed_release):
    config, _, result, _ = completed_release

    registry = ModelRegistry(config.registry_dir)

    assert registry.available_versions() == ["v0001", "v0002"]
    assert result["validation_version"] == "v0001"
    assert result["shipping_version"] == "v0002"

    for version in registry.available_versions():
        directory = registry.root / version

        assert (directory / "model.joblib").is_file()
        assert (directory / "metadata.json").is_file()
        assert (directory / "MODEL_CARD.md").is_file()


# Verify that saving a new version never overwrites an earlier one.
def test_registry_never_overwrites(
    completed_release,
    tmp_path,
):
    config, _, _, _ = completed_release

    source = ModelRegistry(config.registry_dir)
    model, metadata = source.load("v0002")

    registry = ModelRegistry(tmp_path / "registry")

    first = save_version(registry, model, metadata)

    first_directory = registry.root / first

    original_files = {
        path.name: path.read_bytes() for path in first_directory.iterdir()
    }

    second = save_version(registry, model, metadata)

    assert first == "v0001"
    assert second == "v0002"

    for name, content in original_files.items():
        assert (first_directory / name).read_bytes() == content


# Verify loading by explicit version and latest.
def test_registry_load_versions(completed_release):
    config, _, _, _ = completed_release

    registry = ModelRegistry(config.registry_dir)

    model, metadata = registry.load("v0001")
    latest_model, latest_metadata = registry.load("latest")

    assert hasattr(model, "predict_proba")
    assert hasattr(latest_model, "predict_proba")

    assert metadata["version"] == "v0001"
    assert latest_metadata["version"] == "v0002"

    assert metadata["test_metrics"] is None
    assert latest_metadata["test_evaluation_count"] == 1


# Verify required metadata and the saved model hash.
def test_registry_metadata(completed_release):
    config, prepared, _, _ = completed_release

    registry = ModelRegistry(config.registry_dir)
    metadata = registry.load_metadata("v0002")

    assert metadata["data_fingerprint"] == prepared.fingerprint

    assert "settings" in metadata
    assert "test_metrics" in metadata
    assert "library_versions" in metadata
    assert "git_commit" in metadata

    for library in (
        "python",
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "PyYAML",
        "gradio",
    ):
        assert metadata["library_versions"][library]

    model_path = registry.root / "v0002" / "model.joblib"

    assert metadata["model_sha256"] == file_hash(model_path)


# Verify that damaged models are refused before deserialization.
def test_damaged_model_refused(
    completed_release,
    tmp_path,
    monkeypatch,
):
    config, _, _, _ = completed_release

    source = ModelRegistry(config.registry_dir)
    model, metadata = source.load("v0002")

    registry = ModelRegistry(tmp_path / "registry")

    version = save_version(registry, model, metadata)

    model_path = registry.root / version / "model.joblib"

    with model_path.open("ab") as file:
        file.write(b"damaged model")

    # Ensure joblib.load is never reached for a damaged model.
    def forbidden_load(*args, **kwargs):
        pytest.fail("Damaged model reached deserialization.")

    monkeypatch.setattr(
        "stationwatch.registry.joblib.load",
        forbidden_load,
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        registry.load(version)


# Verify the clear message for a missing model version.
def test_missing_version(completed_release):
    config, _, _, _ = completed_release

    registry = ModelRegistry(config.registry_dir)

    with pytest.raises(
        ValueError,
        match="v9999.*Available versions: v0001, v0002",
    ):
        registry.load("v9999")


# Verify required model-card headings in both versions.
@pytest.mark.parametrize("version", ["v0001", "v0002"])
def test_model_card_headings(completed_release, version):
    config, _, _, _ = completed_release

    registry = ModelRegistry(config.registry_dir)

    path = registry.root / version / "MODEL_CARD.md"

    content = path.read_text(encoding="utf-8")

    for heading in (
        "Intended use",
        "Model",
        "Data",
        "Results",
        "Limits",
    ):
        assert f"## {heading}\n" in content

    assert "| Metric | Baseline | Selected model |" in content
    assert "synthetic data" in content
    assert "false alarms" in content
    assert "empty stations" in content


# Verify that model-card results agree with saved metadata.
def test_model_card_results(completed_release):
    config, _, _, _ = completed_release

    registry = ModelRegistry(config.registry_dir)

    metadata = registry.load_metadata("v0002")
    metrics = metadata["test_metrics"]

    content = generate_model_card(metadata)

    assert "test rows were scored once" in content

    assert f"The model missed {metrics['fn']} empty stations" in content
    assert f"It also raised {metrics['fp']} false alarms" in content

    assert f"| True negatives | {metrics['tn']} |" in content
    assert f"| False positives | {metrics['fp']} |" in content
    assert f"| False negatives | {metrics['fn']} |" in content
    assert f"| True positives | {metrics['tp']} |" in content

    saved_card = registry.root / "v0002" / "MODEL_CARD.md"

    assert saved_card.read_text(encoding="utf-8") == content


# Verify that a failed card does not leave an incomplete version.
def test_failed_card_cleanup(
    completed_release,
    tmp_path,
    monkeypatch,
):
    config, _, _, _ = completed_release

    source = ModelRegistry(config.registry_dir)
    model, metadata = source.load("v0002")

    registry = ModelRegistry(tmp_path / "registry")

    first = save_version(registry, model, metadata)

    def failed_card(*args, **kwargs):
        raise OSError("Unable to write model card")

    monkeypatch.setattr(
        release,
        "write_model_card",
        failed_card,
    )

    with pytest.raises(OSError, match="Unable to write"):
        save_version(registry, model, metadata)

    assert registry.available_versions() == [first]
