"""Command-line entry point for releasing the selected model."""

from dataclasses import fields
from pathlib import Path

from stationwatch.cli import build_parser, prepare_experiment, run_comparison
from stationwatch.config import Config, load_config
from stationwatch.release import release_model


# Run a complete experiment using one fixed data partition.
def reproduce_model(config: Config) -> None:
    # Refuse to overwrite existing final evaluation evidence.
    if (Path(config.reports_dir) / "final.json").exists():
        raise ValueError(
            "Final test results already exist. Use new reproduction output directories."
        )

    # Create the data split only once.
    config, prepared = prepare_experiment(config)

    # Use the same partition for validation and final evaluation.
    run_comparison(config, prepared)
    release_model(config, prepared)


# Load configuration and release or reproduce the selected model.
def main(argv: list[str] | None = None) -> None:
    parser = build_parser(commands=("release", "reproduce"))
    parser.description = "Release or reproduce the stationwatch model."
    args = parser.parse_args(argv)

    # Collect explicitly supplied configuration overrides.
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

        if args.command == "reproduce":
            reproduce_model(config)
        else:
            release_model(config)

    except (ValueError, OSError) as error:
        parser.error(str(error))


# Allow execution from the command line.
if __name__ == "__main__":
    main()
