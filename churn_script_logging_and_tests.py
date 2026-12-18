"""
Logged tests for churn_library.py, run with pytest.

Each test logs SUCCESS or an ERROR to logs/churn_library.log and re-raises any failure so the test fails.

Author: Sharina V. Jones
Date: 2026-12-18
"""

import logging
import os

import pytest

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"

os.makedirs(LOGS_DIR, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    filemode="w",
    format="%(asctime)s %(name)s - %(levelname)s - %(message)s",
    force=True
)

# esure tests work with pytest


@pytest.fixture(name="import_data")
def import_data_():
    """Hand test_import the function it tests."""
    return cls.import_data


@pytest.fixture(name="perform_eda")
def perform_eda_():
    """Hand test_eda the function it tests."""
    return cls.perform_eda


@pytest.fixture(name="encoder_helper")
def encoder_helper_():
    """Hand test_encoder_helper the function it tests."""
    return cls.encoder_helper


@pytest.fixture(name="perform_feature_engineering")
def perform_feature_engineering_():
    """Hand test_perform_feature_engineering the function it tests."""
    return cls.perform_feature_engineering


@pytest.fixture(name="train_models")
def train_models_():
    """Hand trest_train_models the function it tests."""
    return cls.train_models


def test_import(import_data):
    """Test data import."""
    try:
        df = import_data(DATA_PATH)
        logging.info("test_imort: file read from %s", DATA_PATH)
    except FileNotFoundError as err:
        logging.error("test_import: file not found at %s", DATA_PATH)
        raise err
    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0
        logging.info(
            "test_import: SUCCESS (%s rows, %s columns )",
            df.shape[0],
            df.shape[1])
    except AssertionError as err:
        logging.error("test_import: the file has no rows or no columns")
        raise err


def test_eda(perform_eda):
    """Test EDA."""
    try:
        df = cls.import_data(DATA_PATH)
        perform_eda(df)

        # TODO:
        # assert output files exist

        # TODO: logging success

    except Exception as err:

        # TODO: logging failure

        raise err


def test_encoder_helper(encoder_helper):
    """Test encoding."""
    try:
        df = cls.import_data(DATA_PATH)

        # TODO:
        # create response column
        # call encoder_helper
        # assert encoded columns exist

        # TODO: logging success

    except Exception as err:

        # TODO: logging failure

        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """Test feature engineering."""
    try:
        df = cls.import_data(DATA_PATH)

        # TODO:
        # prepare data
        # call function
        # assert outputs

        # TODO: logging success

    except Exception as err:

        # TODO: logging failure

        raise err


def test_train_models(train_models):
    """Test model training."""
    try:
        df = cls.import_data(DATA_PATH)

        # TODO:
        # prepare data
        # call train_models
        # assert model files + images exist

        # TODO: logging success

    except Exception as err:

        # TODO: logging failure

        raise err


if __name__ == "__main__":
    # TODO: ensure logs directory exists

    test_import(cls.import_data)
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(cls.perform_feature_engineering)
    test_train_models(cls.train_models)

    print("Tests completed. Check logs for details.")
