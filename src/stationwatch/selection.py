"""Compare model configurations across seeds and select a final model."""

from dataclasses import asdict, replace
from statistics import mean
from typing import Any

from stationwatch.config import Config
from stationwatch.data import DataSplit
from stationwatch.tracking import RunTracker
from stationwatch.train import evaluate_model, train_model

# Define the primary validation selection metric.
SELECTION_METRIC = "f1"


# Identify the leading three configurations from the initial sweep.
def leading_candidates(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = [record for record in records if record["run_type"] == "sweep"]

    if not candidates:
        raise ValueError("No sweep candidates available for comparison.")

    ranked = sorted(
        candidates,
        key=lambda record: record["validation_metrics"][SELECTION_METRIC],
        reverse=True,
    )

    return ranked[:3]


# Repeat the leading configurations using three distinct model seeds.
def repeat_candidates(
    config: Config,
    prepared: DataSplit,
    records: list[dict[str, Any]],
    tracker: RunTracker,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    repeat_records = []
    summaries = []

    for candidate in leading_candidates(records):
        candidate_name = candidate["run_name"]
        candidate_config = Config(**candidate["settings"])

        scores = []

        for seed in config.repeat_seeds:
            settings = replace(
                candidate_config,
                seed=seed,
                split_seed=config.effective_split_seed,
            )

            # Fit using training records only.
            model = train_model(settings, prepared.train)

            # Evaluate using the unchanged validation records.
            metrics = evaluate_model(
                model,
                prepared.validation,
                settings,
            )

            record = tracker.log_run(
                run_name=f"{candidate_name}_seed_{seed}",
                run_type="seed_repeat",
                config=settings,
                fingerprint=prepared.fingerprint,
                validation_metrics=metrics,
            )

            repeat_records.append(record)
            scores.append(metrics[SELECTION_METRIC])

        # Summarize the validation F1 scores across seeds.
        summary = {
            "candidate": candidate_name,
            "model_type": candidate_config.model_type,
            "logistic_c": candidate_config.logistic_c,
            "forest_max_depth": candidate_config.forest_max_depth,
            "forest_n_estimators": candidate_config.forest_n_estimators,
        }

        for seed, score in zip(
            config.repeat_seeds,
            scores,
            strict=True,
        ):
            summary[f"f1_seed_{seed}"] = score

        summary.update(
            {
                "mean_f1": mean(scores),
                "min_f1": min(scores),
                "max_f1": max(scores),
                "f1_range": max(scores) - min(scores),
            }
        )

        summaries.append(summary)

    return repeat_records, summaries


# Rank model complexity for practical tie-breaking.
def complexity_rank(
    summary: dict[str, Any],
) -> tuple[int, int, int, float]:
    if summary["model_type"] == "logistic_regression":
        return (0, 0, 0, summary["logistic_c"])

    return (
        1,
        summary["forest_max_depth"],
        summary["forest_n_estimators"],
        0.0,
    )


# Select a final configuration using validation evidence only.
def select_candidate(
    config: Config,
    records: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    if not summaries:
        raise ValueError("No seed comparison summaries available.")

    highest_mean = max(summary["mean_f1"] for summary in summaries)

    # Identify candidates within the practical tie tolerance.
    tied = [
        summary
        for summary in summaries
        if highest_mean - summary["mean_f1"] <= config.tie_tolerance
    ]

    # Prefer the simpler model among effectively tied candidates.
    selected = min(
        tied,
        key=lambda summary: (
            complexity_rank(summary),
            -summary["mean_f1"],
        ),
    )

    selected_record = next(
        record
        for record in records
        if record["run_name"] == selected["candidate"] and record["run_type"] == "sweep"
    )

    # Preserve the original model seed for the shipped model.
    selected_config = replace(
        Config(**selected_record["settings"]),
        seed=config.seed,
        split_seed=config.effective_split_seed,
    )

    # Explain the decision without claiming statistical significance.
    if len(tied) > 1:
        reason = (
            "Candidates within the practical F1 tolerance "
            "were treated as effectively tied. "
            "The simpler model was preferred."
        )
    else:
        reason = (
            "The selected model achieved the highest mean "
            "validation F1 across the configured seeds."
        )

    return {
        "selection_metric": SELECTION_METRIC,
        "tie_tolerance": config.tie_tolerance,
        "repeat_seeds": list(config.repeat_seeds),
        "highest_mean_f1": highest_mean,
        "effectively_tied_candidates": [summary["candidate"] for summary in tied],
        "selected_candidate": selected["candidate"],
        "selected_settings": asdict(selected_config),
        "selected_seed_summary": selected,
        "selection_reason": reason,
        "test_set_evaluated": False,
    }
