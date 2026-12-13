from pathlib import Path

import pandas as pd


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"

PROCESSED_DATA_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_data.csv"
)

# Features available at prediction time
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET_COLUMN = "Machine failure"


def load_data():
    """Load the original dataset."""

    return pd.read_csv(RAW_DATA_PATH)


def clean_data(df):
    """Remove unnecessary columns and duplicate records."""

    df = df.copy()

    df = df.drop_duplicates()

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]]

    return df


def save_processed_data(df):
    """Save the cleaned dataset."""

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_DATA_PATH, index=False)


def main():
    df = load_data()

    print("Original dataset shape:", df.shape)
    print("Duplicate rows:", df.duplicated().sum())
    print("Missing values:", df.isnull().sum().sum())

    cleaned_df = clean_data(df)

    save_processed_data(cleaned_df)

    print("Cleaned dataset shape:", cleaned_df.shape)
    print("Cleaned dataset saved successfully.")

    print("\nCleaned dataset preview:")
    print(cleaned_df.head())


if __name__ == "__main__":
    main()
