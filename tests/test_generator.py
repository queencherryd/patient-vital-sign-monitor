
import pandas as pd
import pytest

from src.data_generation.generator import (
    generate_patient_data,
    introduce_missing_values,
    introduce_duplicates,
    introduce_invalid_values
)


# ---------------------------------------
# Test data setup
# ---------------------------------------

@pytest.fixture
def patient_data():
    """Create a clean dataset for testing."""
    return generate_patient_data("SIM002", 10)


# ---------------------------------------
# Tests for generate_patient_data()
# ---------------------------------------

def test_generate_patient_data_shape(patient_data):
    assert patient_data.shape == (600, 8)


def test_generate_patient_data_columns(patient_data):
    expected_columns = [
        "patient_id",
        "timestamp",
        "heart_rate",
        "spo2",
        "temperature",
        "systolic_bp",
        "diastolic_bp",
        "data_source"
    ]

    assert list(patient_data.columns) == expected_columns


def test_generate_patient_data_patient_id(patient_data):
    assert (patient_data["patient_id"] == "SIM002").all()


def test_generate_patient_data_source(patient_data):
    assert (patient_data["data_source"] == "synthetic").all()


def test_generate_patient_data_invalid_duration():
    with pytest.raises(ValueError):
        generate_patient_data("SIM003", -5)


def test_generate_patient_data_empty_id():
    with pytest.raises(ValueError):
        generate_patient_data("", 5)


def test_generate_patient_data_decimal_duration():
    with pytest.raises(TypeError):
        generate_patient_data("SIM003", 5.5)


# ---------------------------------------
# Tests for introduce_missing_values()
# ---------------------------------------

def test_introduce_missing_values_count(patient_data):
    result = introduce_missing_values(
        patient_data, ["heart_rate"], 10
    )

    assert result["heart_rate"].isna().sum() == 60


def test_introduce_missing_values_100_percent(patient_data):
    result = introduce_missing_values(
        patient_data, ["heart_rate"], 100
    )

    assert result["heart_rate"].isna().sum() == 600


def test_introduce_missing_values_preserves_original(patient_data):
    result = introduce_missing_values(
        patient_data, ["heart_rate"], 10
    )

    assert patient_data["heart_rate"].isna().sum() == 0


def test_introduce_missing_values_negative_percentage(patient_data):
    with pytest.raises(ValueError):
        introduce_missing_values(
            patient_data, ["heart_rate"], -5
        )


def test_introduce_missing_values_above_100(patient_data):
    with pytest.raises(ValueError):
        introduce_missing_values(
            patient_data, ["heart_rate"], 150
        )


def test_introduce_missing_values_invalid_column(patient_data):
    with pytest.raises(ValueError):
        introduce_missing_values(
            patient_data, ["blood_sugar"], 10
        )


def test_introduce_missing_values_empty_columns(patient_data):
    with pytest.raises(ValueError):
        introduce_missing_values(patient_data, [], 10)


def test_introduce_missing_values_string_columns(patient_data):
    with pytest.raises(TypeError):
        introduce_missing_values(patient_data, "heart_rate", 10)


# ---------------------------------------
# Tests for introduce_duplicates()
# ---------------------------------------

def test_introduce_duplicates_count(patient_data):
    result = introduce_duplicates(patient_data, 10)

    assert len(result) == 610
    assert result.duplicated().sum() == 10


def test_introduce_duplicates_zero(patient_data):
    result = introduce_duplicates(patient_data, 0)

    assert len(result) == len(patient_data)


def test_introduce_duplicates_maximum(patient_data):
    result = introduce_duplicates(patient_data, 600)

    assert len(result) == 1200


def test_introduce_duplicates_negative(patient_data):
    with pytest.raises(ValueError):
        introduce_duplicates(patient_data, -5)


def test_introduce_duplicates_excessive(patient_data):
    with pytest.raises(ValueError):
        introduce_duplicates(patient_data, 700)


def test_introduce_duplicates_decimal(patient_data):
    with pytest.raises(TypeError):
        introduce_duplicates(patient_data, 5.5)


# ---------------------------------------
# Tests for introduce_invalid_values()
# ---------------------------------------

def test_introduce_invalid_values(patient_data):
    result = introduce_invalid_values(
        patient_data,
        {"heart_rate": -15}
    )

    assert (result["heart_rate"] == -15).sum() == 1


def test_introduce_invalid_values_empty_dictionary(patient_data):
    result = introduce_invalid_values(patient_data, {})

    assert result.shape == patient_data.shape


def test_introduce_invalid_values_invalid_column(patient_data):
    with pytest.raises(ValueError):
        introduce_invalid_values(
            patient_data, {"blood_sugar": -5}
        )


def test_introduce_invalid_values_non_dictionary(patient_data):
    with pytest.raises(TypeError):
        introduce_invalid_values(patient_data, "heart_rate")


def test_introduce_invalid_values_text_replacement(patient_data):
    with pytest.raises(TypeError):
        introduce_invalid_values(
            patient_data, {"heart_rate": "invalid"}
        )


def test_introduce_invalid_values_non_numeric_column(patient_data):
    with pytest.raises(ValueError):
        introduce_invalid_values(
            patient_data, {"patient_id": -5}
        )


# ---------------------------------------
# Tests for input validation
# ---------------------------------------

def test_missing_values_rejects_non_dataframe():
    with pytest.raises(TypeError):
        introduce_missing_values(
            "not a dataframe", ["heart_rate"], 10
        )


def test_duplicates_rejects_non_dataframe():
    with pytest.raises(TypeError):
        introduce_duplicates("not a dataframe", 5)


def test_invalid_values_rejects_non_dataframe():
    with pytest.raises(TypeError):
        introduce_invalid_values(
            "not a dataframe", {"heart_rate": -15}
        )


# ---------------------------------------
# Tests for empty datasets
# ---------------------------------------

def test_invalid_values_rejects_empty_dataset(patient_data):
    empty_data = patient_data.iloc[0:0].copy()

    with pytest.raises(ValueError):
        introduce_invalid_values(
            empty_data, {"heart_rate": -15}
        )


def test_invalid_values_empty_dictionary_empty_dataset(patient_data):
    empty_data = patient_data.iloc[0:0].copy()

    result = introduce_invalid_values(empty_data, {})

    assert result.empty


def test_missing_values_zero_percent_empty_dataset(patient_data):
    empty_data = patient_data.iloc[0:0].copy()

    result = introduce_missing_values(
        empty_data, ["heart_rate"], 0
    )

    assert result.empty
