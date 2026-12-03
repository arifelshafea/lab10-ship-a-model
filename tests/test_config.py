"""Tests for configuration loading, precedence and validation."""

from dataclasses import FrozenInstanceError

import pytest

from stationwatch.config import Config, load_config


# Remove external configuration variables to keep tests independent.
@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    import os

    for name in list(os.environ):
        if name.startswith("STATIONWATCH_"):
            monkeypatch.delenv(name)


# Verify the default configuration values.
def test_default_config():
    config = load_config()

    assert config.seed == 42
    assert config.model_type == "logistic_regression"
    assert config.warning_threshold == 0.5
    assert config.runs_dir == "runs"
    assert config.registry_dir == "registry"


# Verify that the configuration cannot be modified after creation.
def test_config_is_frozen():
    config = Config()

    with pytest.raises(FrozenInstanceError):
        config.seed = 100


# Verify configuration precedence from weakest to strongest.
@pytest.mark.parametrize(
    "file_seed, env_seed, override_seed, expected_seed",
    [
        (None, None, None, 42),
        (10, None, None, 10),
        (10, 20, None, 20),
        (10, 20, 30, 30),
        (None, 20, 30, 30),
    ],
)
def test_config_precedence(
    tmp_path,
    monkeypatch,
    file_seed,
    env_seed,
    override_seed,
    expected_seed,
):
    config_path = None
    overrides = {}

    if file_seed is not None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            f"seed: {file_seed}\n",
            encoding="utf-8",
        )

    if env_seed is not None:
        monkeypatch.setenv(
            "STATIONWATCH_SEED",
            str(env_seed),
        )

    if override_seed is not None:
        overrides["seed"] = override_seed

    config = load_config(config_path, overrides)

    assert config.seed == expected_seed


# Verify that invalid configuration values are rejected.
@pytest.mark.parametrize(
    "setting, value",
    [
        ("seed", -1),
        ("seed", 2**32),
        ("seed", "invalid"),
        ("seed", True),
        ("split_seed", -1),
        ("model_type", "unknown_model"),
        ("logistic_c", 0),
        ("logistic_c", -1),
        ("logistic_c", float("nan")),
        ("logistic_c", float("inf")),
        ("forest_n_estimators", 0),
        ("forest_max_depth", -1),
        ("warning_threshold", 0),
        ("warning_threshold", 1),
        ("warning_threshold", -0.1),
        ("warning_threshold", 1.1),
        ("warning_threshold", float("nan")),
        ("runs_dir", ""),
        ("registry_dir", " "),
        ("reports_dir", ""),
    ],
)
def test_invalid_settings(setting, value):
    with pytest.raises(ValueError, match=setting):
        Config(**{setting: value})


# Verify that a misspelled YAML setting is rejected.
def test_unknown_yaml_setting(tmp_path):
    config_path = tmp_path / "invalid.yaml"

    config_path.write_text(
        "warning_thresold: 0.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="warning_thresold"):
        load_config(config_path)


# Verify that a misspelled environment variable is rejected.
def test_unknown_environment_setting(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_SEEED", "42")

    with pytest.raises(ValueError, match="seeed"):
        load_config()


# Verify that a misspelled override is rejected.
def test_unknown_override_setting():
    with pytest.raises(ValueError, match="model_typ"):
        load_config(overrides={"model_typ": "random_forest"})


# Verify that invalid numeric environment values are rejected.
def test_invalid_environment_value(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_SEED", "invalid")

    with pytest.raises(ValueError, match="STATIONWATCH_SEED"):
        load_config()


# Verify that environment values are converted to numeric types.
def test_environment_value_conversion(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_LOGISTIC_C", "0.25")
    monkeypatch.setenv("STATIONWATCH_FOREST_N_ESTIMATORS", "50")
    monkeypatch.setenv("STATIONWATCH_WARNING_THRESHOLD", "0.65")

    config = load_config()

    assert config.logistic_c == 0.25
    assert config.forest_n_estimators == 50
    assert config.warning_threshold == 0.65


# Verify that a missing configuration file raises a clear error.
def test_missing_yaml_file(tmp_path):
    config_path = tmp_path / "missing.yaml"

    with pytest.raises(
        ValueError,
        match="Could not read configuration file",
    ):
        load_config(config_path)


# Verify that malformed YAML is rejected.
def test_malformed_yaml(tmp_path):
    config_path = tmp_path / "malformed.yaml"
    config_path.write_text("seed: [42\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Could not read configuration file",
    ):
        load_config(config_path)


# Verify that YAML must contain a mapping of settings.
def test_yaml_requires_mapping(tmp_path):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("- seed\n- 42\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a mapping"):
        load_config(config_path)


# Verify that an empty YAML file uses default settings.
def test_empty_yaml_file(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    assert load_config(config_path) == Config()


# Verify the default and explicit split seed behavior.
def test_effective_split_seed():
    assert Config(seed=42).effective_split_seed == 42
    assert Config(seed=123).effective_split_seed == 123

    config = Config(seed=123, split_seed=42)

    assert config.effective_split_seed == 42


# Verify that the actual project YAML files are valid.
@pytest.mark.parametrize(
    "config_path, expected_model",
    [
        ("configs/base.yaml", "logistic_regression"),
        ("configs/forest.yaml", "random_forest"),
    ],
)
def test_project_yaml_files(config_path, expected_model):
    config = load_config(config_path)

    assert config.model_type == expected_model
    assert config.seed == 42
    assert config.effective_split_seed == 42
    assert config.warning_threshold == 0.5
