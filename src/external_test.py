import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from preprocess import ROOT_DIR
from evaluate import evaluate_model


def main():

    start_time = time.time()

    data_path = ROOT_DIR / "data" / "test_synthetic.csv"
    model_path = ROOT_DIR / "models" / "xgboost.joblib"

    results_dir = ROOT_DIR / "results" / "external_test"
    figures_dir = results_dir / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load external test dataset
    print("[1/7] Loading external test dataset...")

    data = pd.read_csv(data_path)

    print("Testing samples:", len(data))
    print("Dataset shape:", data.shape)

    has_labels = "is_fraud" in data.columns

    # 2. Load trained model
    print("\n[2/7] Loading trained XGBoost model...")

    model = joblib.load(model_path)

    expected_features = list(
        model.feature_names_in_
    )

    # 3. Validate dataset
    print("\n[3/7] Validating dataset...")

    missing_features = [
        col for col in expected_features
        if col not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X_test = data[expected_features]

    print("Expected features:", len(expected_features))
    print("Input shape:", X_test.shape)
    print("Missing values:", X_test.isna().sum().sum())

    if has_labels:

        if not data["is_fraud"].isin([0, 1]).all():
            raise ValueError("is_fraud must contain 0 or 1")

        y_test = data["is_fraud"].astype(int)

        print(f"Fraud ratio: {y_test.mean():.4%}")

    # 4. Load optimized threshold
    print("\n[4/7] Loading optimized threshold...")

    threshold_path = (
        ROOT_DIR / "results" / "best_threshold_xgb.json"
    )

    with open(threshold_path, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    best_threshold = threshold_config["optimized_threshold"]

    print("Default threshold:", 0.5)
    print("Optimized threshold:", best_threshold)

    # 5. Predict
    print("\n[5/7] Predicting external dataset...")

    y_prob = model.predict_proba(X_test)[:, 1]

    default_pred = (
        y_prob >= 0.5
    ).astype(int)

    optimized_pred = (
        y_prob >= best_threshold
    ).astype(int)

    # 6. Evaluate model
    print("\n[6/7] Evaluating prediction results...")

    if has_labels and y_test.nunique() == 2:

        print("\n========== DEFAULT THRESHOLD ==========")

        default_metrics = evaluate_model(
            y_test,
            default_pred,
            y_prob
        )

        print("\n========== OPTIMIZED THRESHOLD ==========")

        optimized_metrics = evaluate_model(
            y_test,
            optimized_pred,
            y_prob
        )

        comparison = pd.DataFrame({
            "Default": default_metrics,
            "Optimized": optimized_metrics
        })

        comparison["Difference"] = (
            comparison["Optimized"]
            - comparison["Default"]
        )

        print("\n========== EXTERNAL TEST COMPARISON ==========")

        print(comparison.round(6))

        comparison.to_csv(
            results_dir / "external_metrics_xgb.csv"
        )

        # Confusion Matrix
        for predictions, name in [
            (default_pred, "default"),
            (optimized_pred, "optimized")
        ]:

            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predictions,
                labels=[0, 1],
                display_labels=["Normal", "Fraud"],
                cmap="Blues"
            )

            plt.title(f"External Test - {name}")
            plt.tight_layout()

            plt.savefig(
                figures_dir / f"confusion_matrix_{name}.png",
                dpi=150
            )

            plt.close()

        # ROC Curve
        RocCurveDisplay.from_predictions(
            y_test,
            y_prob
        )

        plt.title("XGBoost - External Test ROC Curve")
        plt.tight_layout()

        plt.savefig(
            figures_dir / "roc_curve.png",
            dpi=150
        )

        plt.close()

        # Precision-Recall Curve
        PrecisionRecallDisplay.from_predictions(
            y_test,
            y_prob
        )

        plt.title("XGBoost - External Test PR Curve")
        plt.tight_layout()

        plt.savefig(
            figures_dir / "pr_curve.png",
            dpi=150
        )

        plt.close()

    else:
        print(
            "Evaluation skipped: both ground-truth "
            "classes are required for full evaluation."
        )

    # 7. Export prediction results
    print("\n[7/7] Saving prediction results...")

    results = pd.DataFrame({

        "id": (
            data["id"]
            if "id" in data.columns
            else np.arange(len(data))
        ),

        "fraud_probability": y_prob,

        "predicted_default": default_pred,

        "predicted_optimized": optimized_pred
    })

    if has_labels:

        results["actual_class"] = y_test

        results["correct_default"] = (
            default_pred == y_test
        )

        results["correct_optimized"] = (
            optimized_pred == y_test
        )

    results.to_csv(
        results_dir / "external_predictions_xgb.csv",
        index=False
    )

    elapsed = time.time() - start_time

    print("\n========== EXTERNAL TEST COMPLETED ==========")

    print("Output shape:", results.shape)

    print(f"Total time: {elapsed:.2f} seconds")

    print("\nPrediction preview:")
    print(results.head())


if __name__ == "__main__":
    main()