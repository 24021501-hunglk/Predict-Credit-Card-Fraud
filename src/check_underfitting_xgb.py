import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import (
    learning_curve,
    StratifiedKFold
)

from preprocess import ROOT_DIR, load_data, split_data
from xgboost_model import create_pipeline


def main():

    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    X, y, _, _, _ = load_data()

    X_train, _, y_train, _ = split_data(X, y)

    # Load previously optimized parameters
    params = pd.read_csv(
        results_dir / "best_params_xgb.csv"
    ).iloc[0]

    best_params = {
        "max_depth": int(params["max_depth"]),
        "weight_mode": str(params["weight_mode"]),
        "n_estimators": int(params["n_estimators"])
    }

    model = create_pipeline(
        X_train,
        y_train,
        best_params
    )

    # Cross validation
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    print("Generating XGBoost learning curve...")

    sizes, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X_train,
        y=y_train,
        train_sizes=[0.1, 0.5, 1.0],
        cv=cv,
        scoring="roc_auc",
        shuffle=True,
        random_state=42,
        n_jobs=1,
        verbose=2,
        error_score="raise"
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    # Save numerical results
    results = pd.DataFrame({
        "Training Samples": sizes,
        "Training AUC": train_mean,
        "Validation AUC": val_mean,
        "Training Std": train_std,
        "Validation Std": val_std,
        "Gap": train_mean - val_mean
    })

    print("\n========== LEARNING CURVE ANALYSIS ==========")
    print(results.round(6).to_string(index=False))

    results.to_csv(
        results_dir / "learning_curve_xgb.csv",
        index=False
    )

    # Plot learning curve
    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        train_mean,
        "o-",
        label="Training AUC"
    )

    plt.plot(
        sizes,
        val_mean,
        "o-",
        label="Validation AUC"
    )

    plt.fill_between(
        sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15
    )

    plt.fill_between(
        sizes,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15
    )

    plt.xlabel("Training Samples")
    plt.ylabel("ROC-AUC")
    plt.title("XGBoost - Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        figures_dir / "learning_curve_xgb.png",
        dpi=150
    )

    plt.close()

    print("\nLearning curve analysis completed!")


if __name__ == "__main__":
    main()