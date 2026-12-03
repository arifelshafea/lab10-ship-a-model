"""Command-line interface for stationwatch experiments."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pandas as pd

from stationwatch.config import Config, load_config
from stationwatch.data import DataSplit, load_data, split_data
from stationwatch.selection import (
    repeat_candidates,
    select_candidate,
)
from stationwatch.tracking import RunTracker
from stationwatch.train import (
    evaluate_model,
    train_baseline,
    train_model,
)

# Define the primary model selection metric.
SELECTION_METRIC = "f1"


# Define the six model configurations for the experiment sweep.
def build_candidates(
    config: Config,
) -> list[tuple[str, Config]]:
    candidates = []

    # Create three logistic regression configurations.
    for c_value in (0.01, 0.1, 1.0):
        candidate = replace(
            config,
            model_type="logistic_regression",
            logistic_c=c_value,
        )

        candidates.append((f"logistic_c_{c_value}", candidate))

    # Create three random forest configurations.
    for depth in (3, 5, 10):
        candidate = replace(
            config,
            model_type="random_forest",
            forest_max_depth=depth,
        )

        candidates.append((f"forest_depth_{depth}", candidate))

    return candidates


# Display the validation results of an experiment.
def print_run(record: dict[str, Any]) -> None:
    metrics = record["validation_metrics"]

    print(
        f"{record['run_name']}: "
        f"F1={metrics['f1']:.4f}, "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"precision={metrics['precision']:.4f}, "
        f"recall={metrics['recall']:.4f}, "
        f"ROC-AUC={metrics['roc_auc']:.4f}"
    )


# Prepare one fixed data split for an experiment workflow.
def prepare_experiment(
    config: Config,
) -> tuple[Config, DataSplit]:
    dataset = load_data()
    prepared = split_data(dataset, config)

    config = replace(
        config,
        split_seed=config.effective_split_seed,
    )

    print("\n=== DATA SPLIT ===")
    print(f"Training records: {len(prepared.train)}")
    print(f"Validation records: {len(prepared.validation)}")
    print(f"Test records reserved: {len(prepared.test)}")
    print(f"Training fingerprint: {prepared.fingerprint}")

    return config, prepared


# Conduct the baseline and six validation experiments.
def execute_validation_runs(
    config: Config,
    prepared: DataSplit,
    tracker: RunTracker,
) -> list[dict[str, Any]]:
    records = []

    # Train and evaluate the most-common-label baseline.
    print("\n=== BASELINE ===")

    baseline = train_baseline(
        config,
        prepared.train,
    )

    baseline_metrics = evaluate_model(
        baseline,
        prepared.validation,
        config,
    )

    baseline_record = tracker.log_run(
        run_name="majority_label_baseline",
        run_type="baseline",
        config=config,
        fingerprint=prepared.fingerprint,
        validation_metrics=baseline_metrics,
    )

    records.append(baseline_record)
    print_run(baseline_record)

    # Train and evaluate each candidate on the same data.
    print("\n=== VALIDATION SWEEP ===")

    for run_name, candidate in build_candidates(config):
        model = train_model(
            candidate,
            prepared.train,
        )

        metrics = evaluate_model(
            model,
            prepared.validation,
            candidate,
        )

        record = tracker.log_run(
            run_name=run_name,
            run_type="sweep",
            config=candidate,
            fingerprint=prepared.fingerprint,
            validation_metrics=metrics,
        )

        records.append(record)
        print_run(record)

    # Identify the initial leading validation candidate.
    sweep_records = [record for record in records if record["run_type"] == "sweep"]

    best = max(
        sweep_records,
        key=lambda record: record["validation_metrics"][SELECTION_METRIC],
    )

    print("\n=== LEADING VALIDATION CANDIDATE ===")
    print_run(best)

    return records


# Conduct only the initial validation sweep.
def run_sweep(config: Config) -> list[dict[str, Any]]:
    config, prepared = prepare_experiment(config)

    tracker = RunTracker(config.runs_dir)

    records = execute_validation_runs(
        config,
        prepared,
        tracker,
    )

    output_path = tracker.export_results(
        records,
        Path(config.reports_dir) / "results.csv",
    )

    print(f"\nResults saved to: {output_path}")
    print(f"Experiment log: {tracker.log_path}")
    print("Test set has not been evaluated.")

    return records


# Save structured information as a JSON report.
def save_json(
    data: dict[str, Any],
    output_path: str | Path,
) -> Path:
    destination = Path(output_path)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            allow_nan=False,
        )

        file.write("\n")

    return destination


# Run the full validation comparison without scoring the test set.
def run_comparison(
    config: Config,
    prepared: DataSplit | None = None,
) -> dict[str, Any]:
    # Reuse the existing partition when running the complete workflow.
    if prepared is None:
        config, prepared = prepare_experiment(config)
    else:
        config = replace(config, split_seed=config.effective_split_seed)

    tracker = RunTracker(config.runs_dir)

    # Conduct the baseline and initial model experiments.
    records = execute_validation_runs(
        config,
        prepared,
        tracker,
    )

    # Repeat the leading candidates over three model seeds.
    print("\n=== THREE-SEED COMPARISON ===")

    repeat_records, summaries = repeat_candidates(
        config,
        prepared,
        records,
        tracker,
    )

    for record in repeat_records:
        print_run(record)

    # Select the final configuration using validation evidence.
    selection = select_candidate(
        config,
        records,
        summaries,
    )

    selection["data_fingerprint"] = prepared.fingerprint

    # Include every run from the current comparison.
    all_records = records + repeat_records

    reports_dir = Path(config.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracker.export_results(
        all_records,
        reports_dir / "results.csv",
    )

    # Save individual seed scores and summary statistics.
    comparison = pd.DataFrame(summaries).sort_values(
        "mean_f1",
        ascending=False,
    )

    comparison.to_csv(
        reports_dir / "seed_comparison.csv",
        index=False,
    )

    # Save the validation-only selection decision.
    save_json(
        selection,
        reports_dir / "selection.json",
    )

    print("\n=== SEED COMPARISON SUMMARY ===")
    print(
        comparison.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    print("\n=== FINAL VALIDATION SELECTION ===")

    print(
        "Selected candidate:",
        selection["selected_candidate"],
    )

    print(
        "Effectively tied candidates:",
        ", ".join(selection["effectively_tied_candidates"]),
    )

    print("Selection reason:", selection["selection_reason"])
    print("Selected model seed:", selection["selected_settings"]["seed"])
    print("Total recorded runs:", len(all_records))

    print("\nReports saved to:", reports_dir)
    print("Test set has not been evaluated.")

    return selection


# Create the command-line argument parser.
def build_parser(
    commands: tuple[str, ...] = ("sweep", "compare"),
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run stationwatch model experiments.",
        allow_abbrev=False,
    )

    parser.add_argument(
        "command",
        choices=list(commands),
        help="Experiment command to execute.",
    )

    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML configuration file.",
    )

    # Support command-line overrides for all configuration fields.
    defaults = Config()

    for field in fields(Config):
        name = field.name
        default = getattr(defaults, name)

        if name == "split_seed":
            value_type = int
        else:
            value_type = type(default)

        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            type=value_type,
            default=None,
            help=f"Override the {name} setting.",
        )

    return parser


# Load configuration and execute the requested command.
def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Collect only explicitly supplied command-line settings.
    overrides = {
        field.name: getattr(args, field.name)
        for field in fields(Config)
        if getattr(args, field.name) is not None
    }

    try:
        config = load_config(
            config_path=args.config,
            overrides=overrides,
        )

        if args.command == "sweep":
            run_sweep(config)

        elif args.command == "compare":
            run_comparison(config)

    except ValueError as error:
        parser.error(str(error))


# Allow execution using python -m stationwatch.cli.
if __name__ == "__main__":
    main()
