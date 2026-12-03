"""Tests for data loading, splitting and fingerprinting."""

import pytest
from pandas.testing import assert_frame_equal

from bike_data import FEATURES, TARGET, make_station_hours
from stationwatch.config import Config
from stationwatch.data import (
    data_fingerprint,
    get_features_and_target,
    load_data,
    split_data,
)


# Create the original dataset once for the data tests.
@pytest.fixture(scope="module")
def dataset():
    return load_data()


# Create a reproducible split for the data tests.
@pytest.fixture(scope="module")
def prepared_split(dataset):
    return split_data(dataset, Config(seed=42))


# Verify that the original dataset is generated correctly.
def test_load_data(dataset):
    assert dataset.shape == (6000, 9)
    assert list(dataset.columns) == FEATURES + [TARGET]
    assert dataset.isna().sum().sum() == 0
    assert set(dataset[TARGET].unique()) == {0, 1}

    assert_frame_equal(dataset, make_station_hours())


# Verify the required 60/20/20 split sizes.
def test_split_sizes(prepared_split):
    assert len(prepared_split.train) == 3600
    assert len(prepared_split.validation) == 1200
    assert len(prepared_split.test) == 1200


# Verify that no original row appears in more than one split.
def test_splits_do_not_overlap(prepared_split):
    train_indices = set(prepared_split.train.index)
    validation_indices = set(prepared_split.validation.index)
    test_indices = set(prepared_split.test.index)

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices.isdisjoint(test_indices)
    assert validation_indices.isdisjoint(test_indices)


# Verify that every original record appears in exactly one split.
def test_no_records_lost(dataset, prepared_split):
    all_indices = (
        set(prepared_split.train.index)
        | set(prepared_split.validation.index)
        | set(prepared_split.test.index)
    )

    assert all_indices == set(dataset.index)


# Verify that stratification preserves the target distribution.
def test_stratification(dataset, prepared_split):
    original_rate = dataset[TARGET].mean()

    for part in (
        prepared_split.train,
        prepared_split.validation,
        prepared_split.test,
    ):
        split_rate = part[TARGET].mean()

        assert abs(split_rate - original_rate) < 0.01


# Verify that the same seed produces identical data and fingerprints.
def test_same_seed_reproducibility(dataset):
    first = split_data(dataset, Config(seed=42))
    second = split_data(dataset, Config(seed=42))

    assert_frame_equal(first.train, second.train)
    assert_frame_equal(first.validation, second.validation)
    assert_frame_equal(first.test, second.test)

    assert first.fingerprint == second.fingerprint


# Verify that different split seeds produce different fingerprints.
@pytest.mark.parametrize("seed", [123, 2026])
def test_different_seed_fingerprint(dataset, prepared_split, seed):
    different = split_data(dataset, Config(seed=seed))

    assert different.fingerprint != prepared_split.fingerprint

    assert set(different.train.index) != set(prepared_split.train.index)


# Verify that changing the model seed can preserve the data split.
def test_fixed_split_seed(dataset):
    first = split_data(
        dataset,
        Config(seed=42, split_seed=42),
    )

    second = split_data(
        dataset,
        Config(seed=123, split_seed=42),
    )

    assert_frame_equal(first.train, second.train)
    assert_frame_equal(first.validation, second.validation)
    assert_frame_equal(first.test, second.test)

    assert first.fingerprint == second.fingerprint


# Verify that the fingerprint is a valid SHA-256 hexadecimal hash.
def test_fingerprint_format(prepared_split):
    fingerprint = prepared_split.fingerprint

    assert len(fingerprint) == 64
    assert all(character in "0123456789abcdef" for character in fingerprint)


# Verify that the saved fingerprint represents the training rows.
def test_fingerprint_matches_training_data(prepared_split):
    assert prepared_split.fingerprint == data_fingerprint(prepared_split.train)


# Verify that changing the contents of a row changes its fingerprint.
def test_fingerprint_detects_changed_data(prepared_split):
    original = prepared_split.train
    modified = original.copy()

    first_index = modified.index[0]

    modified.loc[first_index, "temp_c"] += 1.0

    assert data_fingerprint(original) != data_fingerprint(modified)


# Verify that row ordering does not change the fingerprint.
def test_fingerprint_is_order_independent(prepared_split):
    original = prepared_split.train
    reordered = original.iloc[::-1]

    assert data_fingerprint(original) == data_fingerprint(reordered)


# Verify that an invalid dataset cannot produce a stratified split.
def test_split_rejects_missing_target(dataset):
    invalid = dataset.drop(columns=[TARGET])

    with pytest.raises(KeyError, match=TARGET):
        split_data(invalid, Config())


# Verify that predictors and target are correctly separated.
def test_features_and_target(prepared_split):
    features, target = get_features_and_target(prepared_split.train)

    assert list(features.columns) == FEATURES
    assert TARGET not in features.columns

    assert features.shape == (3600, 8)
    assert target.shape == (3600,)

    assert target.name == TARGET
    assert features.index.equals(target.index)
    assert set(target.unique()) == {0, 1}
