"""Command-line entry point for releasing the selected model."""

from dataclasses import fields

from stationwatch.cli import build_parser, run_comparison
from stationwatch.config import Config, load_config
from stationwatch.release import release_model


# Load configuration and release the locked model.
def main(argv: list[str] | None = None) -> None:
    parser = build_parser()

    # Extend the existing CLI with release commands.
    for action in parser._actions:
        if action.dest == "command":
            action.choices = ["release", "reproduce"]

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

        # Recreate validation evidence when reproducing the project.
        if args.command == "reproduce":
            run_comparison(config)

        # Evaluate and save the selected model.
        release_model(config)

    except (ValueError, OSError) as error:
        parser.error(str(error))


# Allow execution from the command line.
if __name__ == "__main__":
    main()
