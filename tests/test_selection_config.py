"""Tests for model comparison seeds and practical tie tolerance."""

import os

import pytest

from stationwatch.config import Config, load_config


# Remove external configuration variables to isolate the tests.
@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("STATIONWATCH_"):
            monkeypatch.delenv(name)


# Verify the default model comparison settings.
def test_default_comparison_settings():
    config = Config()

    assert config.repeat_seeds == (42, 123, 2026)
    assert config.tie_tolerance == 0.01


# Verify that custom comparison seeds are accepted.
def test_custom_comparison_seeds():
    config = Config(
        repeat_seed_1=10,
        repeat_seed_2=20,
        repeat_seed_3=30,
    )

    assert config.repeat_seeds == (10, 20, 30)


# Verify that invalid comparison seeds are rejected.
@pytest.mark.parametrize(
    "setting, value",
    [
        ("repeat_seed_1", -1),
        ("repeat_seed_1", True),
        ("repeat_seed_2", 2**32),
        ("repeat_seed_2", "invalid"),
        ("repeat_seed_3", 1.5),
        ("repeat_seed_3", -100),
    ],
)
def test_invalid_comparison_seeds(setting, value):
    with pytest.raises(ValueError, match=setting):
        Config(**{setting: value})


# Verify that all three comparison seeds must be distinct.
@pytest.mark.parametrize(
    "seeds",
    [
        (42, 42, 2026),
        (42, 123, 42),
        (42, 123, 123),
        (42, 42, 42),
    ],
)
def test_duplicate_comparison_seeds(seeds):
    with pytest.raises(ValueError, match="must be distinct"):
        Config(
            repeat_seed_1=seeds[0],
            repeat_seed_2=seeds[1],
            repeat_seed_3=seeds[2],
        )


# Verify that invalid tie tolerance values are rejected.
@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        0,
        1,
        1.5,
        float("nan"),
        float("inf"),
        "invalid",
        True,
    ],
)
def test_invalid_tie_tolerance(value):
    with pytest.raises(ValueError, match="tie_tolerance"):
        Config(tie_tolerance=value)


# Verify that a valid custom tie tolerance is accepted.
def test_custom_tie_tolerance():
    config = Config(tie_tolerance=0.005)

    assert config.tie_tolerance == 0.005


# Verify that both project YAML files include the new settings.
@pytest.mark.parametrize(
    "config_path",
    [
        "configs/base.yaml",
        "configs/forest.yaml",
    ],
)
def test_yaml_comparison_settings(config_path):
    config = load_config(config_path)

    assert config.repeat_seeds == (42, 123, 2026)
    assert config.tie_tolerance == 0.01


# Verify that environment variables override comparison settings.
def test_environment_comparison_settings(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_REPEAT_SEED_1", "10")
    monkeypatch.setenv("STATIONWATCH_REPEAT_SEED_2", "20")
    monkeypatch.setenv("STATIONWATCH_REPEAT_SEED_3", "30")
    monkeypatch.setenv("STATIONWATCH_TIE_TOLERANCE", "0.005")

    config = load_config("configs/base.yaml")

    assert config.repeat_seeds == (10, 20, 30)
    assert config.tie_tolerance == 0.005


# Verify precedence for the new comparison settings.
@pytest.mark.parametrize(
    "env_value, override_value, expected",
    [
        (None, None, 0.01),
        ("0.02", None, 0.02),
        ("0.02", 0.005, 0.005),
        (None, 0.03, 0.03),
    ],
)
def test_comparison_precedence(
    monkeypatch,
    env_value,
    override_value,
    expected,
):
    overrides = {}

    if env_value is not None:
        monkeypatch.setenv(
            "STATIONWATCH_TIE_TOLERANCE",
            env_value,
        )

    if override_value is not None:
        overrides["tie_tolerance"] = override_value

    config = load_config(
        "configs/base.yaml",
        overrides=overrides,
    )

    assert config.tie_tolerance == expected


# Verify that changing model seeds preserves the fixed split seed.
def test_comparison_preserves_split_seed():
    config = Config(
        seed=123,
        split_seed=42,
        repeat_seed_1=10,
        repeat_seed_2=20,
        repeat_seed_3=30,
    )

    assert config.seed == 123
    assert config.effective_split_seed == 42
    assert config.repeat_seeds == (10, 20, 30)
