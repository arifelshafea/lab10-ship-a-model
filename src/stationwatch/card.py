"""Generate model cards from saved stationwatch metadata."""

from pathlib import Path
from typing import Any


# Format a comparison table using saved validation metrics.
def validation_table(metadata: dict[str, Any]) -> str:
    baseline = metadata["baseline_validation_metrics"]
    selected = metadata["selected_validation_metrics"]

    lines = [
        "| Metric | Baseline | Selected model |",
        "|---|---:|---:|",
    ]

    for metric, label in (
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average precision"),
        ("tn", "True negatives"),
        ("fp", "False positives"),
        ("fn", "False negatives"),
        ("tp", "True positives"),
    ):
        if metric in ("tn", "fp", "fn", "tp"):
            lines.append(f"| {label} | {baseline[metric]} | {selected[metric]} |")
        else:
            lines.append(
                f"| {label} | {baseline[metric]:.4f} | {selected[metric]:.4f} |"
            )

    return "\n".join(lines)


# Format the saved held-out test results.
def test_results(metadata: dict[str, Any]) -> str:
    metrics = metadata.get("test_metrics")

    # Describe the validation snapshot without misleading claims.
    if metrics is None:
        validation = metadata["selected_validation_metrics"]

        return (
            "This snapshot contains validation evidence only. "
            "The final held-out test results are not included "
            "in this version.\n\n"
            f"On validation records, the model missed "
            f"{validation['fn']} empty stations and raised "
            f"{validation['fp']} false alarms."
        )

    lines = [
        "The held-out test rows were scored once, after model selection was completed.",
        "",
        f"Test evaluation count: {metadata['test_evaluation_count']}.",
        "",
        "| Test metric | Value |",
        "|---|---:|",
    ]

    for metric, label in (
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average precision"),
    ):
        lines.append(f"| {label} | {metrics[metric]:.4f} |")

    for metric, label in (
        ("tn", "True negatives"),
        ("fp", "False positives"),
        ("fn", "False negatives"),
        ("tp", "True positives"),
    ):
        lines.append(f"| {label} | {metrics[metric]} |")

    actual_positive = metrics["fn"] + metrics["tp"]

    missed_rate = metrics["fn"] / actual_positive if actual_positive else 0.0

    lines.extend(
        [
            "",
            f"The model missed {metrics['fn']} empty stations "
            f"({missed_rate:.1%} of actual empty stations).",
            "",
            f"It also raised {metrics['fp']} false alarms, "
            "which could result in unnecessary van dispatches.",
        ]
    )

    return "\n".join(lines)


# Generate a complete model card using saved metadata.
def generate_model_card(metadata: dict[str, Any]) -> str:
    settings = metadata["settings"]
    sizes = metadata["data_sizes"]
    seeds = metadata["seed_comparison"]

    lines = [
        f"# Stationwatch model card: {metadata['version']}",
        "",
        "## Intended use",
        "",
        "Estimate the probability that a Lakeshore Bike Share "
        "station will run empty during the next hour.",
        "",
        "The model supports operations staff in prioritizing "
        "stations for possible restocking. It should not make "
        "dispatch decisions without human oversight.",
        "",
        "## Model",
        "",
        f"- Model type: {settings['model_type']}",
        f"- Model seed: {settings['seed']}",
        f"- Split seed: {settings['split_seed']}",
        f"- Warning threshold: {settings['warning_threshold']}",
    ]

    # Include settings relevant to the saved model type.
    if settings["model_type"] == "logistic_regression":
        lines.extend(
            [
                f"- Logistic regression C: {settings['logistic_c']}",
                "- Numerical features are scaled inside the pipeline.",
            ]
        )

    elif settings["model_type"] == "random_forest":
        lines.extend(
            [
                f"- Number of trees: {settings['forest_n_estimators']}",
                f"- Maximum depth: {settings['forest_max_depth']}",
            ]
        )

    lines.extend(
        [
            f"- Code version: {metadata['git_commit']}",
            f"- Model SHA-256: {metadata['model_sha256']}",
            "",
            "### Release information",
            "",
            metadata["release_note"],
            "",
            "### Library versions",
            "",
        ]
    )

    # Record actual library versions from saved metadata.
    for name, installed_version in metadata["library_versions"].items():
        lines.append(f"- {name}: {installed_version}")

    lines.extend(
        [
            "",
            "## Data",
            "",
            "The dataset contains 6,000 invented station-hour "
            "records generated by the instructor-provided bike_data.py.",
            "",
            "The eight input features are hour, weekday, temp_c, "
            "rain_mm, capacity, bikes_now, event_nearby and "
            "minutes_since_restock.",
            "",
            "The target is runs_empty, indicating whether the "
            "station ran out of bikes during the next hour.",
            "",
            f"- Training records: {sizes['train']}",
            f"- Validation records: {sizes['validation']}",
            f"- Test records: {sizes['test']}",
            f"- Training fingerprint: {metadata['data_fingerprint']}",
            "",
            "## Results",
            "",
            "### Validation comparison",
            "",
            validation_table(metadata),
            "",
            f"Selection metric: {metadata['selection_metric']}.",
            "",
            metadata["selection_reason"],
            "",
            "Effectively tied candidates: "
            + ", ".join(metadata["effectively_tied_candidates"])
            + ".",
            "",
            "### Seed comparison",
            "",
            f"- Mean validation F1: {seeds['mean_f1']:.4f}",
            f"- Minimum validation F1: {seeds['min_f1']:.4f}",
            f"- Maximum validation F1: {seeds['max_f1']:.4f}",
            f"- Validation F1 range: {seeds['f1_range']:.4f}",
            "",
            "The seed comparison used the same data split. "
            "It does not establish uncertainty on new datasets.",
            "",
            "### Held-out test results",
            "",
            test_results(metadata),
            "",
            "## Limits",
            "",
            "- The model was trained on synthetic data, not real "
            "bike-sharing operations.",
            "- It has not been tested on real stations, new cities "
            "or future operational periods.",
            "- It has not been tested on changes in customer "
            "behavior, exceptional weather or major disruptions.",
            "- The model can miss stations that will run empty "
            "and can raise unnecessary warnings.",
            "- Predicted probabilities have not been independently "
            "validated for calibration.",
            "- The warning threshold is not optimized using real dispatch costs.",
            "- The model should be validated on real operational "
            "data before production use.",
            "",
        ]
    )

    return "\n".join(lines)


# Write the generated model card into a saved version directory.
def write_model_card(
    metadata: dict[str, Any],
    version_dir: str | Path,
) -> Path:
    destination = Path(version_dir) / "MODEL_CARD.md"

    content = generate_model_card(metadata)

    destination.write_text(
        content,
        encoding="utf-8",
    )

    return destination
