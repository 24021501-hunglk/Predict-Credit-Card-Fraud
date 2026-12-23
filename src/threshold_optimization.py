import json
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    ConfusionMatrixDisplay
)

from preprocess import ROOT_DIR, load_data, split_data
from xgboost_model import create_pipeline
from evaluate import evaluate_model


RANDOM_STATE = 42


# ==================================================
# 1. FIND OPTIMAL THRESHOLD
# ==================================================

def find_optimal_threshold(y_true, y_prob):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        y_prob
    )

    # The final precision/recall point has no threshold
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0
    )

    best_index = np.argmax(f1_scores)

    results = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_scores
    })

    best_threshold = float(thresholds[best_index])

    print("\n========== OPTIMAL THRESHOLD ==========")

    print(f"Threshold : {best_threshold:.6f}")
    print(f"Precision : {precision[best_index]:.6f}")
    print(f"Recall    : {recall[best_index]:.6f}")
    print(f"F1-score  : {f1_scores[best_index]:.6f}")

    return best_threshold, results


# ==================================================
# 2. GENERATE OUT-OF-FOLD PREDICTIONS
# ==================================================

def generate_oof_predictions(model, X, y):

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nGenerating Out-of-Fold predictions...")

    probabilities = cross_val_predict(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
        verbose=2
    )[:, 1]

    return probabilities


# ==================================================
# 3. COMPARE CLASSIFICATION THRESHOLDS
# ==================================================

def compare_thresholds(y_true, y_prob, best_threshold):

    default_pred = (y_prob >= 0.5).astype(int)

    optimized_pred = (
        y_prob >= best_threshold
    ).astype(int)

    print("\n========== DEFAULT THRESHOLD ==========")

    default_metrics = evaluate_model(
        y_true,
        default_pred,
        y_prob
    )

    print("\n========== OPTIMIZED THRESHOLD ==========")

    optimized_metrics = evaluate_model(
        y_true,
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

    print("\n========== THRESHOLD COMPARISON ==========")

    print(comparison.round(6))

    return comparison, default_pred, optimized_pred


# ==================================================
# 4. VISUALIZE THRESHOLD OPTIMIZATION
# ==================================================

def plot_threshold_metrics(
    results,
    best_threshold,
    output_dir
):

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["Threshold"],
        results["Precision"],
        label="Precision"
    )

    plt.plot(
        results["Threshold"],
        results["Recall"],
        label="Recall"
    )

    plt.plot(
        results["Threshold"],
        results["F1-score"],
        label="F1-score",
        linewidth=2
    )

    plt.axvline(
        0.5,
        linestyle="--",
        color="gray",
        label="Default Threshold"
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        color="red",
        label=f"Optimal Threshold: {best_threshold:.4f}"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("XGBoost - Threshold Optimization")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "threshold_optimization_xgb.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 5. VISUALIZE CONFUSION MATRICES
# ==================================================

def plot_confusion_matrices(
    y_true,
    default_pred,
    optimized_pred,
    best_threshold,
    output_dir
):

    configurations = [
        (
            default_pred,
            "Default Threshold (0.5)",
            "confusion_matrix_default_xgb.png"
        ),
        (
            optimized_pred,
            f"Optimized Threshold ({best_threshold:.4f})",
            "confusion_matrix_optimized_xgb.png"
        )
    ]

    for predictions, title, filename in configurations:

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            predictions,
            labels=[0, 1],
            display_labels=["Normal", "Fraud"],
            cmap="Blues",
            values_format="d"
        )

        plt.title(title)
        plt.tight_layout()

        plt.savefig(
            output_dir / filename,
            dpi=150
        )

        plt.close()


# ==================================================
# 6. MAIN PROCESS
# ==================================================

def main():

    start_time = time.time()

    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load dataset
    print("[1/7] Loading dataset...")

    X, y, _, _, _ = load_data()

    # Step 2: Split dataset
    print("\n[2/7] Splitting dataset...")

    X_train, X_val, y_train, y_val = split_data(X, y)

    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))

    # Step 3: Load optimized XGBoost parameters
    print("\n[3/7] Loading best XGBoost parameters...")

    params = pd.read_csv(
        results_dir / "best_params_xgb.csv"
    ).iloc[0]

    best_params = {
        "max_depth": int(params["max_depth"]),
        "weight_mode": str(params["weight_mode"]),
        "n_estimators": int(params["n_estimators"])
    }

    print("Best parameters:", best_params)

    model = create_pipeline(
        X_train,
        y_train,
        best_params
    )

    # Step 4: Generate OOF predictions
    print("\n[4/7] Generating OOF predictions...")

    oof_prob = generate_oof_predictions(
        model,
        X_train,
        y_train
    )

    # Step 5: Find optimal threshold
    print("\n[5/7] Optimizing threshold...")

    best_threshold, threshold_results = (
        find_optimal_threshold(
            y_train,
            oof_prob
        )
    )

    threshold_results.to_csv(
        results_dir / "threshold_results_xgb.csv",
        index=False
    )

    # Step 6: Evaluate on holdout validation set
    print("\n[6/7] Evaluating optimized threshold...")

    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]

    (
        comparison,
        default_pred,
        optimized_pred
    ) = compare_thresholds(
        y_val,
        val_prob,
        best_threshold
    )

    comparison.to_csv(
        results_dir / "threshold_comparison_xgb.csv"
    )

    # Step 7: Save results and visualizations
    print("\n[7/7] Saving results...")

    plot_threshold_metrics(
        threshold_results,
        best_threshold,
        figures_dir
    )

    plot_confusion_matrices(
        y_val,
        default_pred,
        optimized_pred,
        best_threshold,
        figures_dir
    )

    with open(
        results_dir / "best_threshold_xgb.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump({
            "default_threshold": 0.5,
            "optimized_threshold": best_threshold,
            "optimization_metric": "F1-score",
            "model_parameters": best_params
        }, file, indent=4)

    elapsed = time.time() - start_time

    print("\n========== OPTIMIZATION COMPLETED ==========")

    print(f"Best threshold: {best_threshold:.6f}")
    print(f"Total time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()