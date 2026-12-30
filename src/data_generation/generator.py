import random
from datetime import datetime, timedelta
import pandas as pd

def generate_patient_data(patient_id, duration_minutes):

    # Validate patient ID
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("Patient ID must be a non-empty string.")

    # Validate simulation duration
    if not isinstance(duration_minutes, int) or isinstance(duration_minutes, bool):
        raise TypeError("Duration must be a whole number of minutes.")

    if duration_minutes <= 0:
        raise ValueError("Duration must be greater than zero.")
    
    # Calculate how many observations we need
    total_observations = duration_minutes * 60

    # Store our observations
    observations = []

    # Record the starting time
    start_time = datetime.now()

    # Generate each observation
    for i in range(total_observations):

        timestamp = start_time + timedelta(seconds=i)

        heart_rate = round(random.gauss(75, 5))
        spo2 = round(random.gauss(98, 1))
        temperature = round(random.gauss(36.8, 0.2), 1)

        systolic_bp = round(random.gauss(120, 8))
        diastolic_bp = round(random.gauss(80, 5))

        # Add the observation to our list
        observations.append({
            "patient_id": patient_id,
            "timestamp": timestamp,
            "heart_rate": heart_rate,
            "spo2": spo2,
            "temperature": temperature,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "data_source": "synthetic"
        })

    # Convert observations into a Pandas DataFrame
    patient_data = pd.DataFrame(observations)

    return patient_data

def introduce_missing_values(data, columns, percentage):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame.")

    # Validate percentage
    if not isinstance(percentage, (int, float)) or isinstance(percentage, bool):
        raise TypeError("Percentage must be a number.")

    if not 0 <= percentage <= 100:
        raise ValueError("Percentage must be between 0 and 100.")

    # Validate selected columns
    if not columns:
        raise ValueError("At least one column must be selected.")
    
    if not isinstance(columns, (list, tuple)):
        raise TypeError("Columns must be provided as a list or tuple.")
    
    for column in columns:
        if column not in data.columns:
            raise ValueError(f"Column '{column}' does not exist.")

    # Create a copy so we don't modify the original dataset
    modified_data = data.copy()

    # Calculate how many values should become missing
    number_of_missing = int(len(modified_data) * percentage / 100)

    # Introduce missing values in each selected column
    for column in columns:

        # Randomly select row positions
        selected_rows = random.sample(
            range(len(modified_data)),
            number_of_missing
        )

        # Replace selected values with missing values
        modified_data.loc[selected_rows, column] = None

    return modified_data

def introduce_duplicates(data, number_of_duplicates):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame.")
    
    # Validate duplicate count
    if not isinstance(number_of_duplicates, int) or isinstance(number_of_duplicates, bool):
        raise TypeError("Duplicate count must be a whole number.")

    if number_of_duplicates < 0:
        raise ValueError("Duplicate count cannot be negative.")

    if number_of_duplicates > len(data):
        raise ValueError("Duplicate count cannot exceed dataset size.")
    
    # Create a copy of the original dataset
    modified_data = data.copy()

    # Randomly select observations to duplicate
    duplicate_rows = modified_data.sample(
        n=number_of_duplicates,
        random_state=None
    )

    # Append the selected observations
    modified_data = pd.concat(
        [modified_data, duplicate_rows],
        ignore_index=True
    )

    return modified_data

def introduce_invalid_values(data, invalid_values):

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame.")

    # Validate invalid_values
    if not isinstance(invalid_values, dict):
        raise TypeError("Invalid values must be provided as a dictionary.")

    # Validate selected columns
    for column in invalid_values:

        if column not in data.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"Column '{column}' must contain numeric measurements.")

    # Validate replacement values
    for value in invalid_values.values():

        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError("Invalid measurement values must be numeric.")

    if invalid_values and data.empty:
       raise ValueError("Cannot introduce invalid values into an empty dataset.")  
    
    # Create a copy of the original dataset
    modified_data = data.copy()

    # Go through each column and its invalid value
    for column, invalid_value in invalid_values.items():

        # Randomly select one observation
        selected_row = random.choice(
            range(len(modified_data))
        )

        # Replace the selected value
        modified_data.loc[selected_row, column] = invalid_value

    return modified_data