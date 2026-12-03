"""Serve the versioned stationwatch model through a Gradio application."""

import math
import os
from typing import Any

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import ModelRegistry

# Define supported input ranges.
INPUT_LIMITS = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-16.7, 49.5),
    "rain_mm": (0.0, 5.0),
    "capacity": (15, 35),
    "bikes_now": (0, 35),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 719),
}

# Define fields that must contain whole numbers.
INTEGER_FIELDS = {
    "hour",
    "weekday",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
}

# Define station capacities supported by the original generator.
VALID_CAPACITIES = (15, 19, 23, 27, 35)


# Validate all eight inputs before making a prediction.
def validate_inputs(
    values: dict[str, Any],
) -> dict[str, int | float]:
    cleaned = {}

    for name in FEATURES:
        value = values.get(name)

        # Reject missing values.
        if value is None or value == "":
            raise ValueError(f"{name} is required.")

        # Reject nonnumeric and nonfinite values.
        if type(value) not in (int, float):
            raise ValueError(f"{name} must be a number.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

        minimum, maximum = INPUT_LIMITS[name]

        # Reject values outside the supported range.
        if not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}.")

        # Reject fractional values for integer fields.
        if name in INTEGER_FIELDS:
            if not float(value).is_integer():
                raise ValueError(f"{name} must be a whole number.")

            cleaned[name] = int(value)

        else:
            cleaned[name] = float(value)

    # Verify that the station capacity is supported.
    if cleaned["capacity"] not in VALID_CAPACITIES:
        raise ValueError("capacity must be one of: 15, 19, 23, 27 or 35.")

    # Verify that the number of bikes does not exceed capacity.
    if cleaned["bikes_now"] > cleaned["capacity"]:
        raise ValueError("bikes_now cannot exceed station capacity.")

    return cleaned


# Load the requested model version from environment settings.
def load_serving_model() -> tuple[Any, dict[str, Any]]:
    root = os.environ.get("MODEL_ROOT", "registry")
    model_version = os.environ.get("MODEL_VERSION", "v0002")

    registry = ModelRegistry(root)

    return registry.load(model_version)


# Validate station inputs and calculate the shortage probability.
def predict_station(
    model: Any,
    metadata: dict[str, Any],
    values: dict[str, Any],
) -> dict[str, Any]:
    cleaned = validate_inputs(values)

    # Preserve the feature order used during model training.
    features = pd.DataFrame(
        [cleaned],
        columns=FEATURES,
    )

    positive_index = list(model.classes_).index(1)

    probability = float(model.predict_proba(features)[0, positive_index])

    # Read the warning threshold from the saved model metadata.
    threshold = metadata["settings"]["warning_threshold"]

    return {
        "probability": probability,
        "warning": probability >= threshold,
        "threshold": threshold,
        "version": metadata["version"],
    }


# Convert prediction results into user-friendly application outputs.
def predict_for_app(
    model: Any,
    metadata: dict[str, Any],
    *inputs: Any,
) -> tuple[str, str]:
    try:
        if len(inputs) != len(FEATURES):
            raise ValueError("All eight station inputs are required.")

        values = dict(zip(FEATURES, inputs, strict=True))

        result = predict_station(
            model,
            metadata,
            values,
        )

    except ValueError as error:
        return "Prediction unavailable", f"Input error: {error}"

    # Present a clear operational recommendation.
    if result["warning"]:
        recommendation = "WARNING: Prioritize this station for possible restocking."

    else:
        recommendation = "No warning: Continue normal station monitoring."

    message = (
        f"{recommendation}\n\n"
        f"Warning threshold: {result['threshold']:.0%}\n"
        f"Model version: {result['version']}"
    )

    return f"{result['probability']:.2%}", message


# Build the Gradio application using the loaded model.
def build_app(
    model: Any,
    metadata: dict[str, Any],
) -> gr.Blocks:
    threshold = metadata["settings"]["warning_threshold"]
    model_version = metadata["version"]
    model_type = metadata["settings"]["model_type"]

    with gr.Blocks() as app:
        gr.Markdown(
            "# Lakeshore Bike Share — Stationwatch\n"
            "Predict whether a station will run out of bikes "
            "during the next hour."
        )

        gr.Markdown(
            f"**Model version:** {model_version} | "
            f"**Model:** {model_type} | "
            f"**Warning threshold:** {threshold:.0%}"
        )

        with gr.Row():
            hour = gr.Number(
                label="Hour of day (5–22)",
                value=8,
            )

            weekday = gr.Number(
                label="Weekday (0 = Monday, 6 = Sunday)",
                value=0,
            )

        with gr.Row():
            temp_c = gr.Number(
                label="Temperature (°C)",
                value=18,
            )

            rain_mm = gr.Number(
                label="Rainfall (mm)",
                value=0,
            )

        with gr.Row():
            capacity = gr.Dropdown(
                choices=list(VALID_CAPACITIES),
                label="Station capacity",
                value=23,
            )

            bikes_now = gr.Number(
                label="Bikes currently available",
                value=3,
            )

        with gr.Row():
            event_nearby = gr.Dropdown(
                choices=[0, 1],
                label="Nearby event (0 = No, 1 = Yes)",
                value=1,
            )

            minutes_since_restock = gr.Number(
                label="Minutes since restocking (0–719)",
                value=480,
            )

        predict_button = gr.Button(
            "Check station risk",
            variant="primary",
        )

        probability = gr.Textbox(
            label="Probability of running empty",
            interactive=False,
        )

        recommendation = gr.Textbox(
            label="Operational recommendation",
            lines=5,
            interactive=False,
        )

        # Pass the inputs to the same tested prediction function.
        def handle_prediction(*inputs):
            return predict_for_app(
                model,
                metadata,
                *inputs,
            )

        predict_button.click(
            fn=handle_prediction,
            inputs=[
                hour,
                weekday,
                temp_c,
                rain_mm,
                capacity,
                bikes_now,
                event_nearby,
                minutes_since_restock,
            ],
            outputs=[probability, recommendation],
        )

        gr.Markdown(
            "**Limitations:** This model was trained on synthetic "
            "data and has not been validated on real bike-sharing "
            "operations. Use it as decision support, not as an "
            "automatic dispatch system."
        )

    return app


# Start the application using the requested model version.
def main() -> None:
    try:
        model, metadata = load_serving_model()

    except (ValueError, OSError) as error:
        print(f"Startup error: {error}")
        raise SystemExit(1) from None

    print(
        f"Stationwatch starting with model version {metadata['version']} on port 7860.",
        flush=True,
    )

    app = build_app(model, metadata)

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


# Allow execution using python -m stationwatch.serve.
if __name__ == "__main__":
    main()
