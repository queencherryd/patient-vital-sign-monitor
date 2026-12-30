import pandas as pd
import pytest

from src.data_import.csv_loader import load_csv

def test_load_csv_success(tmp_path):

    # Create a temporary CSV file
    temp_csv = tmp_path / "patients.csv"

    # Create sample patient data
    sample_data = pd.DataFrame({
        "patient_id": ["SIM001", "SIM002"],
        "heart_rate": [75, 82],
        "spo2": [98, 97]
    })

    # Save the sample data as a CSV file
    sample_data.to_csv(temp_csv, index=False)

    # Load the CSV using our function
    result = load_csv(temp_csv)

    # Check that the result is a DataFrame
    assert isinstance(result, pd.DataFrame)

    # Check that both observations were loaded
    assert len(result) == 2

    # Check that the original column names were preserved
    assert list(result.columns) == [
        "patient_id", "heart_rate", "spo2"
    ]


def test_load_csv_file_not_found(tmp_path):

    # Create a path to a file that doesn't exist
    missing_file = tmp_path / "missing.csv"

    # Check that our function raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_csv(missing_file)


def test_load_csv_wrong_extension(tmp_path):

    # Create a path with the wrong extension
    wrong_file = tmp_path / "patients.xlsx"

    # Check that our function rejects the file
    with pytest.raises(ValueError):
        load_csv(wrong_file)

def test_load_vitaldb_clinical_dataset():
    file_path = "data/raw/clinical_data.csv"

    result = load_csv(file_path)

    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0
    assert "caseid" in result.columns
    assert "subjectid" in result.columns

def test_load_vitaldb_track_names():
    file_path = "data/raw/track_names.csv"

    result = load_csv(file_path)

    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0