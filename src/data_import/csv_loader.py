import pandas as pd
from pathlib import Path


def load_csv(file_path):

    # Convert the supplied path into a Path object
    file_path = Path(file_path)

    # Check whether the file is a CSV
    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "The supplied file must be a CSV file."
        )

    # Check whether the file exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    # Load the CSV file
    data = pd.read_csv(file_path)

    # Return the loaded dataset
    return data
