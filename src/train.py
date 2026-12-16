import sys
from pathlib import Path

# Make project imports work when running python src/train.py
BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data import (
    load_data,
    clean_data,
    save_processed_data,
    FEATURE_COLUMNS,
    TARGET_COLUMN
)

from src.features import build_pipeline


RANDOM_STATE = 42

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def evaluate_model(model, X_test, y_test):
    """Calculate evaluation metrics on unseen test data."""

    predictions = model.predict(X_test)

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        )
    }


def main():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and clean dataset
    df = clean_data(load_data())
    save_processed_data(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 2. Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training dataset:", X_train.shape)
    print("Testing dataset:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    # 3. Cross-validation configuration
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # 4. Models and hyperparameters
    model_configs = {
        "Dummy Classifier": {
            "model": DummyClassifier(
                strategy="most_frequent"
            ),
            "params": {}
        },

        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),
            "params": {
                "model__C": [0.1, 1, 10],
                "model__class_weight": [
                    None, "balanced"
                ]
            }
        },

        "Decision Tree": {
            "model": DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),
            "params": {
                "model__max_depth": [5, 10, None],
                "model__class_weight": [
                    None, "balanced"
                ]
            }
        },

        "Random Forest": {
            "model": RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=1
            ),
            "params": {
                "model__max_depth": [10, None],
                "model__class_weight": [
                    None, "balanced"
                ]
            }
        }
    }

    experiments = []

    # 5. Train models with raw features
    for name, config in model_configs.items():

        print(f"\nTraining: {name}")

        pipeline = build_pipeline(
            config["model"],
            use_engineered_features=False
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        experiments.append({
            "Model": name,
            "Features": "Raw",
            "CV F1-score": search.best_score_,
            "Best Parameters": search.best_params_,
            "Estimator": search.best_estimator_
        })

        print("Best parameters:", search.best_params_)
        print("CV F1-score:", round(search.best_score_, 4))

    # 6. Select best raw-feature ML model using CV
    best_raw = max(
        [
            item for item in experiments
            if item["Model"] != "Dummy Classifier"
        ],
        key=lambda item: item["CV F1-score"]
    )

    best_raw_name = best_raw["Model"]

    print("\nBest raw-feature model:", best_raw_name)

    # 7. Compare the same model with engineered features
    config = model_configs[best_raw_name]

    engineered_pipeline = build_pipeline(
        config["model"],
        use_engineered_features=True
    )

    print("\nTraining engineering-enhanced model...")

    engineered_search = GridSearchCV(
        estimator=engineered_pipeline,
        param_grid=config["params"],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    engineered_search.fit(X_train, y_train)

    experiments.append({
        "Model": best_raw_name,
        "Features": "Engineered",
        "CV F1-score": engineered_search.best_score_,
        "Best Parameters": engineered_search.best_params_,
        "Estimator": engineered_search.best_estimator_
    })

    # 8. Select final model using CV only
    best_experiment = max(
        [
            item for item in experiments
            if item["Model"] != "Dummy Classifier"
        ],
        key=lambda item: item["CV F1-score"]
    )

    best_model = best_experiment["Estimator"]

    # 9. Evaluate all models on held-out test data
    results = []

    for experiment in experiments:

        metrics = evaluate_model(
            experiment["Estimator"],
            X_test,
            y_test
        )

        results.append({
            "Model": experiment["Model"],
            "Features": experiment["Features"],
            "CV F1-score": experiment["CV F1-score"],
            **metrics
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "metrics.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.round(4).to_string(index=False))

    # 10. Save complete trained pipeline
    joblib.dump(
        best_model,
        MODELS_DIR / "model.joblib"
    )

    # 11. Final predictions
    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nBEST MODEL:", best_experiment["Model"])
    print("FEATURE SET:", best_experiment["Features"])

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Failure", "Failure"],
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    # 12. Save confusion matrix visualization
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Failure", "Failure"],
        yticklabels=["No Failure", "Failure"]
    )

    plt.xlabel("Predicted Condition")
    plt.ylabel("Actual Condition")
    plt.title("Confusion Matrix - Best Model")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # 13. Save model comparison visualization
    plot_df = results_df.copy()

    plot_df["Experiment"] = (
        plot_df["Model"]
        + " (" + plot_df["Features"] + ")"
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=plot_df,
        x="F1-score",
        y="Experiment",
        color="steelblue"
    )

    plt.xlim(0, 1)
    plt.title("Model Comparison - Test F1-score")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "model_comparison.png",
        dpi=150
    )

    plt.close()

    # 14. Save test predictions for error analysis
    test_results = X_test.copy()

    test_results["Actual"] = y_test
    test_results["Predicted"] = y_pred
    test_results["Failure Probability"] = (
        best_model.predict_proba(X_test)[:, 1]
    )

    test_results.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    # 15. Save model information
    metadata = {
        "model_name": best_experiment["Model"],
        "feature_set": best_experiment["Features"],
        "cv_f1_score": float(
            best_experiment["CV F1-score"]
        ),
        "best_parameters": best_experiment[
            "Best Parameters"
        ],
        "test_metrics": evaluate_model(
            best_model, X_test, y_test
        ),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        }
    }

    with open(
        RESULTS_DIR / "model_info.json", "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nModel and evaluation results saved.")
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
