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
    """Test data that import_data reads a DataFrame with rows and columns.
        input:
            import_data: the function under test
        output:
            None
    """
    try:
        df = import_data(DATA_PATH)
        logging.info("test_imort: file read from %s", DATA_PATH)
    except FileNotFoundError as err:
        logging.error("test_import: file not found at %s", DATA_PATH)
        raise err
    try:
        assert"Churn" in df.columns
        assert df['Churn'].isin([0,1]).all()
        logging.info("test_import: Churn column holds %s " "Churn subscribers)", df['Churn'].sum())
    except AssertionError as err:
        logging.error("test_import: Churn column missing or not 0/1")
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
    """Test that performs_eda saves every EDA image.
    input:
        perform_eda: the function under test
    output:
        None
    """
    expected = ['cancelled_hist.png', 'customer_age_hist.png', 'marital_status_bar.png', 'total_trans_ct_density.png', 'heatmap.png', 'contact_churn_rate.png']

    # ensure previous file creation is accounted for
    for name in expected:
        path = os.path.join(cls.EDA_DIR, name)
        if os.path.exists(path):
            os.remove(path)
    
    try:
        perform_eda(cls.import_data(DATA_PATH))
    except Exception as err:
        logging.error("test_eda: perform_eda raised %r", err)
        raise err
    try:
        for file in expected:
            assert os.path.exists(os.path.join(cls.EDA_DIR, file)), file
        logging.info("test_test_eda: SUCCESS (%s images)", len(expected))
    except AssertionError as err:
        logging.error("test_eda: missing image %s", err)
        raise err


def test_encoder_helper(encoder_helper):
    """Test that encoder_helper adds one filled share column per category.
    input:
        encoder_helper: the function under test
    output:
        None
    """
    try:
        df = encoder_helper(cls.import_data(DATA_PATH), cls.CAT_COLUMNS, 'Churn')
    except KeyError as err:
        logging.error("test_encoder_helper: column not found %s", err)
        raise err
    try:
        for column in cls.CAT_COLUMNS:
            encoded = df[f"{column}_Churn"]
            assert encoded.notnull().all(), column
            assert encoded.between(0, 1).all(), column
        logging.info("test_encoder_helper: SUCCESS (%s columns encoded)", len(cls.CAT_COLUMNS))
    except (KeyError, AssertionError) as err:
        logging.error("test_encoder_helper: encoded column missing or not " " a share: %s", err)
        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """Test that perform_feature_engineerign returns four matching parts.
    input:
        perform_feature_engineering: the function under test
    output:
        None
    """
    try:
        df = cls.encoder_helper(cls.import_data(DATA_PATH), cls.CAT_COLUMNS, "Churn")
        x_train, x_test, y_train, y_test = perform_feature_engineering(df, 'Churn')
    except KeyError as err:
        logging.error("test_erform_feature_engineering: column not found: %s", err)
        raise err
    try: 
        assert len(x_train) > 0 and len(x_test) > 0
        assert len(x_train) == len(y_train)
        assert len(x_test) == len(y_test)
        assert 'Churn' not in x_train.columns
        logging.info("test_perform_feature_engineering: SUCCESS " "(%s train rows, %s test rows, %s columns)", len(x_train), len(x_test), x_train.shape[1])
    except AssertionError as err:
        logging.error("test_perform_feature_engineering: parts are empty, " "mismatched or include the response")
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
