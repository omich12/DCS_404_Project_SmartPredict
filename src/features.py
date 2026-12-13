import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline


NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

CATEGORICAL_FEATURES = ["Type"]

ENGINEERED_FEATURES = [
    "Temperature difference",
    "Mechanical power",
    "Tool strain indicator"
]


def add_engineering_features(df):
    """Create three engineering-based features."""

    df = df.copy()

    df["Temperature difference"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    df["Mechanical power"] = (
        2 * np.pi
        * df["Rotational speed [rpm]"]
        * df["Torque [Nm]"]
        / 60
    )

    df["Tool strain indicator"] = (
        df["Tool wear [min]"]
        * df["Torque [Nm]"]
    )

    return df


def build_preprocessor(use_engineered_features=False):
    """Create the numerical and categorical preprocessing."""

    numerical_columns = NUMERICAL_FEATURES.copy()

    if use_engineered_features:
        numerical_columns += ENGINEERED_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_columns
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


def build_pipeline(model, use_engineered_features=False):
    """Combine feature engineering, preprocessing and model."""

    steps = []

    if use_engineered_features:
        steps.append(
            (
                "feature_engineering",
                FunctionTransformer(
                    add_engineering_features,
                    validate=False
                )
            )
        )

    steps.append(
        (
            "preprocessing",
            build_preprocessor(use_engineered_features)
        )
    )

    steps.append(("model", model))

    return Pipeline(steps)
