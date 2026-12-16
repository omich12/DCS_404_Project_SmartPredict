import sys
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data import FEATURE_COLUMNS
from src.features import add_engineering_features


MODEL_PATH = BASE_DIR / "models/model.joblib"


@lru_cache(maxsize=1)
def load_model():
    """Load the saved machine learning pipeline."""

    return joblib.load(MODEL_PATH)


def predict_failure(
    product_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear
):
    """Predict machine failure from operating parameters."""

    model = load_model()

    input_data = pd.DataFrame([{
        "Type": product_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    input_data = input_data[FEATURE_COLUMNS]

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    # Calculate engineering features for display only.
    # The saved pipeline handles its own preprocessing.
    engineered = add_engineering_features(
        input_data.copy()
    ).iloc[0]

    return {
        "prediction": prediction,
        "condition": (
            "Failure Predicted"
            if prediction == 1
            else "No Failure Predicted"
        ),
        "failure_probability": float(probabilities[1]),
        "normal_probability": float(probabilities[0]),
        "temperature_difference": float(
            engineered["Temperature difference"]
        ),
        "mechanical_power": float(
            engineered["Mechanical power"]
        ),
        "tool_strain": float(
            engineered["Tool strain indicator"]
        )
    }


if __name__ == "__main__":

    result = predict_failure(
        product_type="M",
        air_temperature=298.1,
        process_temperature=308.6,
        rotational_speed=1551,
        torque=42.8,
        tool_wear=0
    )

    for key, value in result.items():
        print(f"{key}: {value}")
