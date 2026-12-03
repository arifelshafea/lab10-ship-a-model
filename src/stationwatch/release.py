"""Release the selected stationwatch model as versioned artifacts."""

import shutil
from pathlib import Path
from typing import Any

from stationwatch.card import write_model_card
from stationwatch.config import Config
from stationwatch.data import DataSplit
from stationwatch.finalize import finalize_model
from stationwatch.registry import ModelRegistry


# Save a complete version and generate its card from saved metadata.
def save_version(
    registry: ModelRegistry,
    model: Any,
    metadata: dict[str, Any],
) -> str:
    version = registry.save(model, metadata)
    version_dir = registry.root / version

    try:
        saved_metadata = registry.load_metadata(version)

        write_model_card(
            saved_metadata,
            version_dir,
        )

    except Exception:
        # Remove only the incomplete version created by this call.
        shutil.rmtree(version_dir)
        raise

    return version


# Evaluate the selected model and create two versioned releases.
def release_model(
    config: Config,
    prepared: DataSplit | None = None,
) -> dict[str, Any]:
    registry = ModelRegistry(config.registry_dir)

    # Evaluate the locked model on the held-out test set once.
    model, report = finalize_model(config, prepared)

    # Save a snapshot containing only validation evidence.
    validation_metadata = {
        **report,
        "test_metrics": None,
        "test_evaluation_count": 0,
        "release_stage": "validation_snapshot",
        "release_note": (
            "This snapshot contains validation evidence only. "
            "It contains the same fitted model as the final "
            "shipping release but does not include test scores."
        ),
    }

    first_version = save_version(
        registry,
        model,
        validation_metadata,
    )

    # Save the shipping version with complete evaluation evidence.
    final_metadata = {
        **report,
        "release_stage": "final_evaluated",
        "previous_version": first_version,
        "release_note": (
            "This shipping version contains the same fitted model "
            "as the validation snapshot, with the final held-out "
            "test results included."
        ),
    }

    shipping_version = save_version(
        registry,
        model,
        final_metadata,
    )

    # Confirm that both trusted model versions load successfully.
    registry.load(first_version)
    registry.load(shipping_version)

    print("\n=== MODEL RELEASE ===")
    print("Selected candidate:", report["selected_candidate"])
    print("Validation snapshot:", first_version)
    print("Shipping version:", shipping_version)
    print("Training fingerprint:", report["data_fingerprint"])

    print("\n=== FINAL TEST METRICS ===")

    for name, value in report["test_metrics"].items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print(
        "\nTest evaluation count:",
        report["test_evaluation_count"],
    )

    print(
        "Final report:",
        Path(config.reports_dir) / "final.json",
    )

    print(
        "Shipping model card:",
        registry.root / shipping_version / "MODEL_CARD.md",
    )

    return {
        "validation_version": first_version,
        "shipping_version": shipping_version,
        "report": report,
    }
