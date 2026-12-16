import pandas as pd
import pytest
import joblib

from pathlib import Path
from src.data import load_data, clean_data, FEATURE_COLUMNS
from src.features import add_engineering_features


ROOT = Path(__file__).resolve().parents[1]


# Test 1: Dataset cleaning
def test_data_cleaning():

    df = clean_data(load_data())

    assert df.shape == (10000, 7)
    assert df.isnull().sum().sum() == 0
    assert set(df["Machine failure"].unique()) == {0, 1}


# Test 2: Engineering feature calculations
def test_engineering_features():

    sample = pd.DataFrame({
        "Type": ["L"],
        "Air temperature [K]": [303.7],
        "Process temperature [K]": [312.1],
        "Rotational speed [rpm]": [1363],
        "Torque [Nm]": [51.8],
        "Tool wear [min]": [90]
    })

    result = add_engineering_features(sample)

    assert result["Temperature difference"].iloc[0] == pytest.approx(8.4)

    assert result["Mechanical power"].iloc[0] == pytest.approx(
        2 * 3.141592653589793 * 1363 * 51.8 / 60
    )

    assert result["Tool strain indicator"].iloc[0] == pytest.approx(4662)


# Test 3: Saved model predictions
@pytest.mark.parametrize("actual", [0, 1])
def test_model_prediction(actual):

    model = joblib.load(ROOT / "models/model.joblib")

    df = pd.read_csv(ROOT / "results/test_predictions.csv")

    sample = df[
        (df["Actual"] == actual) &
        (df["Predicted"] == actual)
    ].head(1)

    prediction = model.predict(sample[FEATURE_COLUMNS])[0]

    probability = model.predict_proba(
        sample[FEATURE_COLUMNS]
    )[0][1]

    assert prediction == sample["Predicted"].iloc[0]

    assert probability == pytest.approx(
        sample["Failure Probability"].iloc[0]
    )