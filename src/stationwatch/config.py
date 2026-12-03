"""Load and validate configuration for the stationwatch project."""

import math
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

# Define the supported model types.
MODEL_TYPES = ("logistic_regression", "random_forest")

# Define the prefix used for environment variables.
ENV_PREFIX = "STATIONWATCH_"


# Store project settings in an immutable configuration object.
@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic_regression"
    logistic_c: float = 1.0
    forest_n_estimators: int = 100
    forest_max_depth: int = 5
    warning_threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"
    split_seed: int | None = None

    # Settings for validation model comparison.
    repeat_seed_1: int = 42
    repeat_seed_2: int = 123
    repeat_seed_3: int = 2026
    tie_tolerance: float = 0.01

    # Validate every setting when the configuration is created.
    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer from 0 to 4294967295.")

        if self.split_seed is not None:
            if type(self.split_seed) is not int or not 0 <= self.split_seed < 2**32:
                raise ValueError("split_seed must be an integer from 0 to 4294967295.")

        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of: {', '.join(MODEL_TYPES)}.")

        if (
            type(self.logistic_c) not in (int, float)
            or not math.isfinite(self.logistic_c)
            or self.logistic_c <= 0
        ):
            raise ValueError("logistic_c must be a positive finite number.")

        if type(self.forest_n_estimators) is not int or self.forest_n_estimators <= 0:
            raise ValueError("forest_n_estimators must be a positive integer.")

        if type(self.forest_max_depth) is not int or self.forest_max_depth <= 0:
            raise ValueError("forest_max_depth must be a positive integer.")

        if (
            type(self.warning_threshold) not in (int, float)
            or not math.isfinite(self.warning_threshold)
            or not 0 < self.warning_threshold < 1
        ):
            raise ValueError("warning_threshold must be between 0 and 1, exclusive.")

        # Validate the output directory settings.
        for name in ("runs_dir", "registry_dir", "reports_dir"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        # Validate the three seeds used for model comparison.
        for name in (
            "repeat_seed_1",
            "repeat_seed_2",
            "repeat_seed_3",
        ):
            value = getattr(self, name)

            if type(value) is not int or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be an integer from 0 to 4294967295.")

        # Require three distinct model comparison seeds.
        if len(set(self.repeat_seeds)) != 3:
            raise ValueError("The three repeat seeds must be distinct.")

        # Validate the practical tie tolerance.
        if (
            type(self.tie_tolerance) not in (int, float)
            or not math.isfinite(self.tie_tolerance)
            or not 0 < self.tie_tolerance < 1
        ):
            raise ValueError("tie_tolerance must be between 0 and 1, exclusive.")

    # Use the main seed unless a separate split seed is supplied.
    @property
    def effective_split_seed(self) -> int:
        if self.split_seed is None:
            return self.seed

        return self.split_seed

    # Return the three configured model comparison seeds.
    @property
    def repeat_seeds(self) -> tuple[int, int, int]:
        return (
            self.repeat_seed_1,
            self.repeat_seed_2,
            self.repeat_seed_3,
        )


# Reject settings that do not belong to the Config dataclass.
def check_unknown_settings(
    settings: dict[str, Any],
    source: str,
) -> None:
    valid_names = {field.name for field in fields(Config)}

    unknown = set(settings) - valid_names

    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"Unknown setting(s) in {source}: {names}")


# Read settings from a YAML configuration file.
def read_yaml(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).open(encoding="utf-8") as file:
            settings = yaml.safe_load(file)

    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"Could not read configuration file {path}: {error}"
        ) from error

    if settings is None:
        return {}

    if not isinstance(settings, dict):
        raise ValueError(f"Configuration file {path} must contain a mapping.")

    check_unknown_settings(settings, str(path))

    return settings


# Read configuration settings from environment variables.
def read_environment() -> dict[str, Any]:
    settings = {}

    for name, value in os.environ.items():
        if not name.startswith(ENV_PREFIX):
            continue

        key = name[len(ENV_PREFIX) :].lower()

        # Convert numeric settings to their appropriate Python types.
        try:
            if key in (
                "seed",
                "split_seed",
                "forest_n_estimators",
                "forest_max_depth",
                "repeat_seed_1",
                "repeat_seed_2",
                "repeat_seed_3",
            ):
                settings[key] = int(value)

            elif key in (
                "logistic_c",
                "warning_threshold",
                "tie_tolerance",
            ):
                settings[key] = float(value)

            else:
                settings[key] = value

        except ValueError as error:
            raise ValueError(
                f"Invalid value for environment variable {name}: {value}"
            ) from error

    check_unknown_settings(settings, "environment variables")

    return settings


# Combine settings from weakest to strongest priority.
def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    settings: dict[str, Any] = {}

    # YAML settings override the dataclass defaults.
    if config_path is not None:
        settings.update(read_yaml(config_path))

    # Environment variables override YAML settings.
    settings.update(read_environment())

    # Command-line settings have the highest priority.
    if overrides is not None:
        check_unknown_settings(overrides, "command-line overrides")
        settings.update(overrides)

    # Construct and validate the final immutable configuration.
    return Config(**settings)
