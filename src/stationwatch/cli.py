"""Command-line interface for stationwatch experiments."""

import argparse
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from stationwatch.config import Config, load_config
from stationwatch.data import load_data, split_data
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


# Conduct the baseline and six validation experiments.
def run_sweep(config: Config) -> list[dict[str, Any]]:
    # Generate the original data and create one fixed split.
    dataset = load_data()
    prepared = split_data(dataset, config)

    # Explicitly preserve the split seed for later experiments.
    config = replace(
        config,
        split_seed=config.effective_split_seed,
    )

    tracker = RunTracker(config.runs_dir)
    records = []

    print("\n=== DATA SPLIT ===")
    print(f"Training records: {len(prepared.train)}")
    print(f"Validation records: {len(prepared.validation)}")
    print(f"Test records reserved: {len(prepared.test)}")
    print(f"Training fingerprint: {prepared.fingerprint}")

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

    # Select the leading candidate from this sweep only.
    sweep_records = [record for record in records if record["run_type"] == "sweep"]

    best = max(
        sweep_records,
        key=lambda record: record["validation_metrics"][SELECTION_METRIC],
    )

    print("\n=== LEADING VALIDATION CANDIDATE ===")
    print_run(best)

    # Save the current experiment results.
    output_path = tracker.export_results(
        records,
        Path(config.reports_dir) / "results.csv",
    )

    print(f"\nResults saved to: {output_path}")
    print(f"Experiment log: {tracker.log_path}")
    print("Test set has not been evaluated.")

    return records


# Create the command-line argument parser.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run stationwatch model experiments.",
        allow_abbrev=False,
    )

    parser.add_argument(
        "command",
        choices=["sweep"],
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

    except ValueError as error:
        parser.error(str(error))


# Allow execution using python -m stationwatch.cli.
if __name__ == "__main__":
    main()
