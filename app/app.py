import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_failure


# Page configuration
st.set_page_config(
    page_title="SmartPredict",
    page_icon="⚙️",
    layout="wide"
)


# Load evaluation results
@st.cache_data
def load_results():

    with open(
        BASE_DIR / "results/model_info.json"
    ) as file:
        info = json.load(file)

    metrics = pd.read_csv(
        BASE_DIR / "results/metrics.csv"
    )

    return info, metrics


model_info, results = load_results()


# Application header
st.title("⚙️ SmartPredict")

st.subheader(
    "Intelligent Machine Failure Prediction"
)

st.write(
    "An engineering-enhanced machine learning "
    "application for predictive maintenance."
)

st.caption(
    "DCS 404 — Machine Learning and Artificial Intelligence"
)

st.divider()


# Sidebar
with st.sidebar:

    st.header("Project Information")

    st.write("**Dataset:** AI4I 2020")
    st.write("**Track:** Supervised Learning")
    st.write("**Task:** Binary Classification")
    st.write("**Records:** 10,000")

    st.divider()

    st.write(
        "**Selected model:**",
        model_info["model_name"]
    )

    st.write(
        "**Feature set:**",
        model_info["feature_set"]
    )

    st.metric(
        "Test F1-score",
        f"{model_info['test_metrics']['F1-score']:.2%}"
    )

    st.info(
        "Academic prototype using synthetic "
        "industrial machine data."
    )


# Main tabs
assessment_tab, performance_tab, about_tab = st.tabs([
    "Machine Assessment",
    "Model Performance",
    "About"
])


# TAB 1: Machine Assessment
with assessment_tab:

    st.header("Machine Condition Assessment")

    st.write(
        "Enter the machine operating parameters "
        "to assess its predicted failure condition."
    )

    with st.form("prediction_form"):

        product_type = st.selectbox(
            "Product quality type",
            options=["L", "M", "H"],
            index=1,
            format_func=lambda x: {
                "L": "Low (L)",
                "M": "Medium (M)",
                "H": "High (H)"
            }[x]
        )

        col1, col2 = st.columns(2)

        with col1:

            air_temperature = st.number_input(
                "Air temperature (K)",
                min_value=295.3,
                max_value=304.5,
                value=298.1,
                step=0.1
            )

            rotational_speed = st.number_input(
                "Rotational speed (RPM)",
                min_value=1168,
                max_value=2886,
                value=1551,
                step=1
            )

            tool_wear = st.number_input(
                "Tool wear (minutes)",
                min_value=0,
                max_value=253,
                value=0,
                step=1
            )

        with col2:

            process_temperature = st.number_input(
                "Process temperature (K)",
                min_value=305.7,
                max_value=313.8,
                value=308.6,
                step=0.1
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=3.8,
                max_value=76.6,
                value=42.8,
                step=0.1
            )

        submitted = st.form_submit_button(
            "Predict Machine Condition",
            type="primary",
            use_container_width=True
        )

    st.caption(
        "Input limits are based on the observed "
        "ranges in the training dataset."
    )

    if submitted:

        result = predict_failure(
            product_type,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear
        )

        st.divider()

        st.header("Prediction Results")

        if result["prediction"] == 1:

            st.warning("⚠️ Failure Predicted")

            st.write(
                "The entered operating conditions "
                "show patterns associated with "
                "machine failure in the dataset."
            )

        else:

            st.success("No Failure Predicted")

            st.write(
                "The entered operating conditions "
                "are classified as normal by the model."
            )

        p1, p2 = st.columns(2)

        p1.metric(
            "Estimated Failure Probability",
            f"{result['failure_probability']:.2%}"
        )

        p2.metric(
            "Estimated Normal Probability",
            f"{result['normal_probability']:.2%}"
        )

        st.progress(result["failure_probability"])

        st.caption(
            "These are model-estimated probabilities, "
            "not calibrated real-world failure risks."
        )

        st.subheader("Calculated Engineering Parameters")

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Temperature Difference",
            f"{result['temperature_difference']:.2f} K"
        )

        e2.metric(
            "Mechanical Power",
            f"{result['mechanical_power'] / 1000:.2f} kW"
        )

        e3.metric(
            "Tool Strain Indicator",
            f"{result['tool_strain']:.1f} Nm·min"
        )

        st.caption(
            "The tool strain indicator is a load-wear "
            "proxy, not a physical strain measurement."
        )

        st.subheader("Maintenance Guidance")

        if result["prediction"] == 1:

            st.write(
                "Review the operating parameters, "
                "inspect the machine condition and "
                "consult maintenance personnel."
            )

        else:

            st.write(
                "Continue routine condition monitoring "
                "and scheduled maintenance activities."
            )

        st.info(
            "The prediction should not replace "
            "engineering judgment, physical inspection "
            "or established safety procedures."
        )


# TAB 2: Model Performance
with performance_tab:

    st.header("Model Evaluation")

    st.write(
        "Performance of the selected model on "
        "2,000 held-out test observations."
    )

    metrics = model_info["test_metrics"]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    m2.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    m3.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    m4.metric(
        "F1-score",
        f"{metrics['F1-score']:.2%}"
    )

    st.subheader("Model Comparison")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.image(
        str(BASE_DIR / "results/model_comparison.png"),
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    st.image(
        str(BASE_DIR / "results/confusion_matrix.png"),
        width=600
    )

    cm = model_info["confusion_matrix"]

    st.write(
        f"The model detected {cm['true_positive']} "
        f"actual failures, missed "
        f"{cm['false_negative']} failures and generated "
        f"{cm['false_positive']} false alarms."
    )

    st.subheader("Impact of Feature Engineering")

    st.write(
        "The test F1-score improved from 74.19% "
        "to 88.19% after introducing "
        "engineering-based features."
    )

    importance_path = (
        BASE_DIR / "results/feature_importance.png"
    )

    if importance_path.exists():

        st.subheader("Feature Importance")

        st.image(
            str(importance_path),
            use_container_width=True
        )


# TAB 3: About
with about_tab:

    st.header("About SmartPredict")

    st.write(
        "SmartPredict is a supervised machine learning "
        "project designed to support maintenance "
        "decision-making by identifying operating "
        "conditions associated with machine failure."
    )

    st.subheader("Dataset")

    st.write(
        "The project uses the AI4I 2020 Predictive "
        "Maintenance Dataset containing 10,000 "
        "synthetic industrial machine observations."
    )

    st.markdown(
        "[AI4I 2020 Dataset — UCI Machine Learning Repository]"
        "(https://archive.ics.uci.edu/dataset/601/"
        "ai4i+2020+predictive+maintenance+dataset)"
    )

    st.subheader("Methodology")

    st.markdown("""
- Data exploration and cleaning
- Engineering-based feature extraction
- Stratified 80/20 train-test split
- Baseline and model comparison
- Five-fold cross-validation
- Hyperparameter tuning
- Model evaluation and deployment
    """)

    st.subheader("Limitations")

    st.markdown("""
- The dataset contains synthetic machine observations.
- The model missed 12 out of 68 test failures.
- Model probabilities are not calibrated.
- The system does not predict when a failure will occur.
- Real industrial validation is required before deployment.
    """)

    st.subheader("Technologies")

    st.write(
        "Python, pandas, NumPy, scikit-learn, "
        "joblib, Matplotlib, Seaborn and Streamlit."
    )


# Footer
st.divider()

st.caption(
    "SmartPredict | DCS 404 Course Project | "
    "Predictive Maintenance Decision Support"
)
