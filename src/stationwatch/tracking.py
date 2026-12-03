"""Record, retrieve and compare stationwatch experiment runs."""

import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from stationwatch.config import Config


# Retrieve the current Git commit for experiment traceability.
def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        return result.stdout.strip() or "unknown"

    except (OSError, subprocess.SubprocessError):
        return "unknown"


# Manage experiment records in a JSON Lines file.
class RunTracker:
    def __init__(self, runs_dir: str | Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self.log_path = self.runs_dir / "runs.jsonl"

    # Record a completed experiment immediately.
    def log_run(
        self,
        run_name: str,
        run_type: str,
        config: Config,
        fingerprint: str,
        validation_metrics: dict[str, float | int],
    ) -> dict[str, Any]:
        if run_type not in ("baseline", "sweep", "seed_repeat"):
            raise ValueError(f"Invalid run_type: {run_type}")

        if not run_name.strip():
            raise ValueError("run_name must not be empty.")

        if len(fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in fingerprint
        ):
            raise ValueError("Invalid training data fingerprint.")

        if "f1" not in validation_metrics:
            raise ValueError("Validation metrics must include f1.")

        record = {
            "run_id": uuid4().hex,
            "timestamp": datetime.now(UTC).isoformat(),
            "run_name": run_name,
            "run_type": run_type,
            "settings": asdict(config),
            "data_fingerprint": fingerprint,
            "git_commit": get_git_commit(),
            "validation_metrics": validation_metrics,
        }

        # Append instead of overwriting earlier experiments.
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")

        return record

    # Read all previously recorded experiments.
    def load_runs(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []

        records = []

        with self.log_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    records.append(json.loads(line))

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid run log at line {line_number}."
                    ) from error

        return records

    # Find the best recorded run using a validation metric.
    def best_run(
        self,
        metric: str = "f1",
        run_type: str = "sweep",
    ) -> dict[str, Any]:
        candidates = [
            record for record in self.load_runs() if record["run_type"] == run_type
        ]

        if not candidates:
            raise ValueError(f"No recorded runs found for run_type: {run_type}")

        if any(metric not in record["validation_metrics"] for record in candidates):
            raise ValueError(f"Unknown validation metric: {metric}")

        return max(
            candidates,
            key=lambda record: record["validation_metrics"][metric],
        )

    # Export experiment settings and validation scores to CSV.
    def export_results(
        self,
        records: list[dict[str, Any]],
        output_path: str | Path,
    ) -> Path:
        if not records:
            raise ValueError("No experiment records to export.")

        rows = []

        for record in records:
            row = {
                "run_name": record["run_name"],
                "run_type": record["run_type"],
                "data_fingerprint": record["data_fingerprint"],
                "git_commit": record["git_commit"],
            }

            # Flatten configuration settings into separate columns.
            for name, value in record["settings"].items():
                row[f"config_{name}"] = value

            # Flatten validation metrics into separate columns.
            for name, value in record["validation_metrics"].items():
                row[f"val_{name}"] = value

            rows.append(row)

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(rows).to_csv(
            destination,
            index=False,
        )

        return destination
