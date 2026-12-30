import vitaldb
import pandas as pd

from importlib.metadata import version
# Display the installed VitalDB library version
print("VitalDB library:", version("vitaldb"))

# Load the local clinical dataset
clinical_data = pd.read_csv("data/raw/clinical_data.csv")

# Display basic information
print("\nDataset dimensions:")
print(clinical_data.shape)

print("\nFirst five surgical cases:")
print(clinical_data.head())

print("\nAvailable columns:")
print(clinical_data.columns.tolist())

# Select the surgical case
case_id = 1

# Our five selected vital-sign measurements
selected_tracks = [
    "Solar8000/HR",
    "Solar8000/PLETH_SPO2",
    "Solar8000/BT",
    "Solar8000/NIBP_SBP",
    "Solar8000/NIBP_DBP"
]

print("\nLoading measurements for case:", case_id)

# Retrieve the selected measurements at one-second intervals
readings = vitaldb.load_case(
    case_id,
    selected_tracks,
    interval=1
)

if readings is None:
    print("No data was returned for this case.")

else:
    print("\nRetrieved data shape:")
    print(readings.shape)

    print("\nFirst five observations:")
    readings_df = pd.DataFrame(
        readings,
        columns=selected_tracks
    )
    print(readings_df.head())

    # Count available measurements in each column
    print("\nAvailable measurements per vital sign:")
    print(readings_df.count())

    # Count missing measurements in each column
    print("\nMissing measurements per vital sign:")
    print(readings_df.isna().sum())

    # Calculate missing data percentages
    print("\nMissing data percentages:")
    print((readings_df.isna().mean() * 100).round(2))

# Basic statistics for each vital sign
print("\nVital sign summary:")
print(readings_df.describe())
