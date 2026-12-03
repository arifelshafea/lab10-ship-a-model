"""Tests for stationwatch inference and application validation."""

import pytest

from stationwatch.serve import (
    build_app,
    load_serving_model,
    predict_for_app,
    predict_station,
    validate_inputs,
)


# Provide a valid station input for application tests.
@pytest.fixture
def valid_inputs():
    return {
        "hour": 8,
        "weekday": 0,
        "temp_c": 18.0,
        "rain_mm": 0.0,
        "capacity": 23,
        "bikes_now": 3,
        "event_nearby": 1,
        "minutes_since_restock": 480,
    }


# Load the committed shipping model without retraining.
@pytest.fixture
def serving_model(monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", "registry")
    monkeypatch.setenv("MODEL_VERSION", "v0002")

    return load_serving_model()


# Verify that valid station inputs are accepted.
def test_valid_inputs(valid_inputs):
    assert validate_inputs(valid_inputs) == valid_inputs


# Verify that every required input rejects missing values.
@pytest.mark.parametrize(
    "field",
    [
        "hour",
        "weekday",
        "temp_c",
        "rain_mm",
        "capacity",
        "bikes_now",
        "event_nearby",
        "minutes_since_restock",
    ],
)
def test_missing_inputs(valid_inputs, field):
    del valid_inputs[field]

    with pytest.raises(ValueError, match=field):
        validate_inputs(valid_inputs)


# Verify that empty values produce a clear message.
@pytest.mark.parametrize("value", [None, ""])
def test_empty_input(valid_inputs, value):
    valid_inputs["hour"] = value

    with pytest.raises(ValueError, match="hour is required"):
        validate_inputs(valid_inputs)


# Verify both boundaries of every numerical input.
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hour", 4),
        ("hour", 23),
        ("weekday", -1),
        ("weekday", 7),
        ("temp_c", -17),
        ("temp_c", 50),
        ("rain_mm", -0.1),
        ("rain_mm", 5.1),
        ("capacity", 14),
        ("capacity", 36),
        ("bikes_now", -1),
        ("bikes_now", 36),
        ("event_nearby", -1),
        ("event_nearby", 2),
        ("minutes_since_restock", -1),
        ("minutes_since_restock", 720),
    ],
)
def test_out_of_range_inputs(valid_inputs, field, value):
    valid_inputs[field] = value

    with pytest.raises(ValueError, match=field):
        validate_inputs(valid_inputs)


# Verify that integer fields reject fractional values.
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hour", 8.5),
        ("weekday", 2.5),
        ("capacity", 23.5),
        ("bikes_now", 3.5),
        ("event_nearby", 0.5),
        ("minutes_since_restock", 480.5),
    ],
)
def test_fractional_inputs(valid_inputs, field, value):
    valid_inputs[field] = value

    with pytest.raises(ValueError, match="whole number"):
        validate_inputs(valid_inputs)


# Verify rejection of invalid numerical values.
@pytest.mark.parametrize(
    "value",
    [
        "hello",
        True,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_numbers(valid_inputs, value):
    valid_inputs["temp_c"] = value

    with pytest.raises(ValueError, match="temp_c"):
        validate_inputs(valid_inputs)


# Verify that unsupported station capacities are refused.
def test_unsupported_capacity(valid_inputs):
    valid_inputs["capacity"] = 20

    with pytest.raises(ValueError, match="capacity must be one of"):
        validate_inputs(valid_inputs)


# Verify that bikes cannot exceed station capacity.
def test_bikes_exceed_capacity(valid_inputs):
    valid_inputs["capacity"] = 15
    valid_inputs["bikes_now"] = 16

    with pytest.raises(
        ValueError,
        match="bikes_now cannot exceed station capacity",
    ):
        validate_inputs(valid_inputs)


# Verify that a real prediction returns a valid probability.
def test_prediction_probability(serving_model, valid_inputs):
    model, metadata = serving_model

    result = predict_station(model, metadata, valid_inputs)

    assert 0.0 <= result["probability"] <= 1.0
    assert result["version"] == "v0002"

    assert result["threshold"] == metadata["settings"]["warning_threshold"]

    assert result["warning"] == (result["probability"] >= result["threshold"])


# Verify that the saved model is loaded using environment variables.
@pytest.mark.parametrize("version", ["v0001", "v0002", "latest"])
def test_environment_model_version(monkeypatch, version):
    monkeypatch.setenv("MODEL_ROOT", "registry")
    monkeypatch.setenv("MODEL_VERSION", version)

    model, metadata = load_serving_model()

    expected = "v0002" if version == "latest" else version

    assert metadata["version"] == expected
    assert hasattr(model, "predict_proba")


# Verify a clear error when the requested version does not exist.
def test_missing_model_version(monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", "registry")
    monkeypatch.setenv("MODEL_VERSION", "v9999")

    with pytest.raises(
        ValueError,
        match="v9999.*Available versions: v0001, v0002",
    ):
        load_serving_model()


# Verify a user-friendly prediction from the application callback.
def test_app_prediction(serving_model, valid_inputs):
    model, metadata = serving_model

    probability, message = predict_for_app(
        model,
        metadata,
        *valid_inputs.values(),
    )

    assert probability.endswith("%")
    assert 0 <= float(probability.removesuffix("%")) <= 100
    assert "Warning threshold: 50%" in message
    assert "Model version: v0002" in message

    assert "WARNING:" in message or "No warning:" in message


# Verify a clear application error for an impossible input.
def test_app_out_of_range(serving_model, valid_inputs):
    model, metadata = serving_model

    valid_inputs["hour"] = 25

    probability, message = predict_for_app(
        model,
        metadata,
        *valid_inputs.values(),
    )

    assert probability == "Prediction unavailable"
    assert "Input error:" in message
    assert "hour must be between 5 and 22" in message


# Verify a clear application error for an empty input.
def test_app_missing_input(serving_model, valid_inputs):
    model, metadata = serving_model

    valid_inputs["bikes_now"] = None

    probability, message = predict_for_app(
        model,
        metadata,
        *valid_inputs.values(),
    )

    assert probability == "Prediction unavailable"
    assert "bikes_now is required" in message


# Verify that an incomplete input list is rejected.
def test_app_incomplete_inputs(serving_model):
    model, metadata = serving_model

    probability, message = predict_for_app(
        model,
        metadata,
        8,
        0,
    )

    assert probability == "Prediction unavailable"
    assert "All eight station inputs are required" in message


# Verify that the Gradio interface builds successfully.
def test_build_app(serving_model):
    model, metadata = serving_model

    app = build_app(model, metadata)

    assert app is not None

    app.close()
