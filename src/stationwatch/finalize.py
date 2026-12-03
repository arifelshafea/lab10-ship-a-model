"""Evaluate the locked model configuration on the held-out test set."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from stationwatch.config import Config
from stationwatch.data import DataSplit, load_data, split_data
from stationwatch.tracking import get_git_commit
from stationwatch.train import evaluate_model, train_model


# Load the model selection decision made using validation records.
def load_selection(reports_dir: str | Path) -> dict[str, Any]:
    path = Path(reports_dir) / "selection.json"

    if not path.is_file():
        raise ValueError("Selection report not found. Run the compare command first.")

    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read selection report: {error}") from error


# Load the baseline and selected model's saved validation metrics.
def load_validation_metrics(
    reports_dir: str | Path,
    candidate: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(reports_dir) / "results.csv"

    if not path.is_file():
        raise ValueError("Validation results.csv was not found.")

    results = pd.read_csv(path)

    baseline = results[results["run_type"] == "baseline"]

    selected = results[
        (results["run_type"] == "sweep") & (results["run_name"] == candidate)
    ]

    if len(baseline) != 1 or len(selected) != 1:
        raise ValueError("Expected one baseline and one selected validation run.")

    # Extract validation metrics without including test information.
    def extract_metrics(row):
        metrics = {}

        for name, value in row.items():
            if not name.startswith("val_"):
                continue

            metric = name.removeprefix("val_")

            if metric in ("tn", "fp", "fn", "tp"):
                metrics[metric] = int(value)
            else:
                metrics[metric] = float(value)

        return metrics

    return (
        extract_metrics(baseline.iloc[0]),
        extract_metrics(selected.iloc[0]),
    )


# Evaluate only the selected model using the reserved test records.
def finalize_model(
    config: Config,
    prepared: DataSplit | None = None,
) -> tuple[Any, dict[str, Any]]:
    reports_dir = Path(config.reports_dir)
    final_path = reports_dir / "final.json"

    # Prevent accidental repeated evaluation in the same report directory.
    if final_path.exists():
        raise ValueError(
            "Final test results already exist. "
            "Do not repeat test evaluation for model selection."
        )

    # Read the locked validation-based selection.
    selection = load_selection(reports_dir)

    selected_config = Config(**selection["selected_settings"])

    # Recreate the original split if it was not supplied.
    if prepared is None:
        prepared = split_data(
            load_data(),
            selected_config,
        )

    # Verify that the training records match the original experiments.
    if prepared.fingerprint != selection["data_fingerprint"]:
        raise ValueError(
            "Training data fingerprint does not match the locked selection."
        )

    # Read the existing validation evidence without recomputing it.
    baseline_metrics, validation_metrics = load_validation_metrics(
        reports_dir,
        selection["selected_candidate"],
    )

    # Fit only the locked model using the original training records.
    model = train_model(
        selected_config,
        prepared.train,
    )

    # Evaluate the chosen model on the test records exactly once.
    test_metrics = evaluate_model(
        model,
        prepared.test,
        selected_config,
    )

    # Record the complete final evaluation evidence.
    report = {
        "selected_candidate": selection["selected_candidate"],
        "selection_metric": selection["selection_metric"],
        "selection_reason": selection["selection_reason"],
        "effectively_tied_candidates": (selection["effectively_tied_candidates"]),
        "settings": asdict(selected_config),
        "data_fingerprint": prepared.fingerprint,
        "git_commit": get_git_commit(),
        "data_sizes": {
            "train": len(prepared.train),
            "validation": len(prepared.validation),
            "test": len(prepared.test),
        },
        "baseline_validation_metrics": baseline_metrics,
        "selected_validation_metrics": validation_metrics,
        "seed_comparison": selection["selected_seed_summary"],
        "test_metrics": test_metrics,
        "test_evaluation_count": 1,
    }

    # Save the final metrics for reporting and model versioning.
    reports_dir.mkdir(parents=True, exist_ok=True)

    with final_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    return model, report
