# SmartPredict

Engineering-Enhanced Machine Failure Prediction Using Machine Learning

## Project Overview

SmartPredict is a supervised machine learning application developed
for the DCS 404 Artificial Intelligence & Machine Learning course.

The project aims to classify industrial machine operating conditions
as failure or non-failure using machine learning.

## Project Track

Track A - Supervised Learning (Binary Classification)

## Dataset

- Name: AI4I 2020 Predictive Maintenance Dataset
- Source: UCI Machine Learning Repository
- Records: 10,000
- Columns: 14
- Licence: CC BY 4.0
- DOI: https://doi.org/10.24432/C5HS5C

Dataset URL:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset contains synthetic industrial operating observations.

## Machine Learning Models

- Dummy Classifier (Baseline)
- Logistic Regression
- Decision Tree
- Random Forest

## Evaluation Metrics

- F1-score (Primary metric)
- Accuracy
- Precision
- Recall
- Confusion Matrix

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Status

Completed. The application has been developed, tested,
and successfully containerized using Docker.

## Running with Docker

Make sure Docker Desktop is installed and running.

Start the application:

docker compose up -d --build

Open http://localhost:8501 in your browser.

To stop the application:

docker compose down

## Limitations

The application is an academic demonstration using synthetic data
and is not validated for real-world industrial safety decisions.
