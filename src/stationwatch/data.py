"""Load, split and fingerprint the station-hour dataset."""

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours
from stationwatch.config import Config

# Define the required data split proportions.
TRAIN_SIZE = 0.60
VALIDATION_SIZE = 0.20
TEST_SIZE = 0.20


# Store the three dataset splits and training fingerprint.
@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str


# Load the original instructor-provided dataset.
def load_data() -> pd.DataFrame:
    return make_station_hours()


# Generate a SHA-256 fingerprint of the training rows.
def data_fingerprint(data: pd.DataFrame) -> str:
    # Sort by the original row index for consistent ordering.
    ordered_data = data.sort_index()

    # Convert the training rows into a deterministic representation.
    csv_data = ordered_data.to_csv(
        index=True,
        lineterminator="\n",
    )

    # Return the hexadecimal SHA-256 hash.
    return hashlib.sha256(csv_data.encode("utf-8")).hexdigest()


# Split the dataset into stratified training, validation and test sets.
def split_data(data: pd.DataFrame, config: Config) -> DataSplit:
    seed = config.effective_split_seed

    # Separate 60% for training and 40% for validation and testing.
    train, remaining = train_test_split(
        data,
        train_size=TRAIN_SIZE,
        random_state=seed,
        stratify=data[TARGET],
    )

    # Divide the remaining rows equally into validation and test sets.
    validation, test = train_test_split(
        remaining,
        test_size=TEST_SIZE / (VALIDATION_SIZE + TEST_SIZE),
        random_state=seed,
        stratify=remaining[TARGET],
    )

    # Calculate the fingerprint using only the training rows.
    fingerprint = data_fingerprint(train)

    return DataSplit(
        train=train,
        validation=validation,
        test=test,
        fingerprint=fingerprint,
    )


# Separate the eight input features from the prediction target.
def get_features_and_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    features = data[FEATURES].copy()
    target = data[TARGET].copy()

    return features, target
