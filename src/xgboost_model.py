import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from itertools import product

from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from preprocess import ROOT_DIR, load_data, split_data
from evaluate import evaluate_model, evaluate_fit


RANDOM_STATE = 42
N_JOBS = 4
MAX_ESTIMATORS = 2000
EARLY_STOPPING_ROUNDS = 100


# ==================================================
# 1. DATA PREPROCESSING
# ==================================================

def create_xgb_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    boolean_cols = X.select_dtypes(
        include="bool"
    ).columns.tolist()

    return ColumnTransformer([
        ("numeric", "passthrough", numeric_cols),

        ("categorical", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32
        ), categorical_cols),

        ("boolean", "passthrough", boolean_cols)
    ])


# ==================================================
# 2. HANDLE CLASS IMBALANCE
# ==================================================

def calculate_class_weight(y, mode):

    negative = (y == 0).sum()
    positive = (y == 1).sum()

    ratio = negative / positive

    if mode == "none":
        return 1.0

    if mode == "sqrt":
        return float(np.sqrt(ratio))

    if mode == "balanced":
        return float(ratio)

    raise ValueError(f"Unknown weight mode: {mode}")


# ==================================================
# 3. INITIALIZE XGBOOST MODEL
# ==================================================

def create_model(
    max_depth,
    scale_pos_weight,
    n_estimators=MAX_ESTIMATORS,
    early_stopping=False
):

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",

        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": 0.05,

        "min_child_weight": 5,
        "gamma": 0.1,

        "subsample": 0.8,
        "colsample_bytree": 0.8,

        "reg_alpha": 0.1,
        "reg_lambda": 5.0,

        "scale_pos_weight": scale_pos_weight,

        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS
    }

    if early_stopping:
        params["early_stopping_rounds"] = (
            EARLY_STOPPING_ROUNDS
        )

    return XGBClassifier(**params)


# ==================================================
# 4. CROSS VALIDATION AND HYPERPARAMETER TUNING
# ==================================================

def tune_xgboost(X_train, y_train):

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    configurations = list(product(
        [2, 3, 4],
        ["none"]
    ))

    records = []
    histories = {}

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1
    ):

        print(f"\n========== FOLD {fold}/3 ==========")

        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]

        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        preprocessor = create_xgb_preprocessor(
            X_fold_train
        )

        X_fold_train_processed = (
            preprocessor.fit_transform(X_fold_train)
        )

        X_fold_val_processed = (
            preprocessor.transform(X_fold_val)
        )

        for depth, weight_mode in configurations:

            weight = calculate_class_weight(
                y_fold_train,
                weight_mode
            )

            print(
                f"\nDepth={depth}, "
                f"Weight={weight_mode}, "
                f"Scale={weight:.4f}"
            )

            model = create_model(
                max_depth=depth,
                scale_pos_weight=weight,
                early_stopping=True
            )

            model.fit(
                X_fold_train_processed,
                y_fold_train,

                eval_set=[
                    (
                        X_fold_train_processed,
                        y_fold_train
                    ),
                    (
                        X_fold_val_processed,
                        y_fold_val
                    )
                ],

                verbose=False
            )

            train_probs = model.predict_proba(
                X_fold_train_processed
            )[:, 1]

            val_probs = model.predict_proba(
                X_fold_val_processed
            )[:, 1]

            train_auc = roc_auc_score(
                y_fold_train,
                train_probs
            )

            val_auc = roc_auc_score(
                y_fold_val,
                val_probs
            )

            best_rounds = model.best_iteration + 1

            records.append({
                "fold": fold,
                "max_depth": depth,
                "weight_mode": weight_mode,
                "scale_pos_weight": weight,
                "train_auc": train_auc,
                "val_auc": val_auc,
                "best_rounds": best_rounds
            })

            if fold == 1:
                histories[(depth, weight_mode)] = (
                    model.evals_result(),
                    best_rounds
                )

            print(f"Train AUC: {train_auc:.6f}")
            print(f"Validation AUC: {val_auc:.6f}")
            print(f"Best rounds: {best_rounds}")

    cv_results = pd.DataFrame(records)

    summary = cv_results.groupby(
        ["max_depth", "weight_mode"],
        as_index=False
    ).agg(
        mean_train_auc=("train_auc", "mean"),
        mean_val_auc=("val_auc", "mean"),
        std_val_auc=("val_auc", "std"),
        best_rounds=("best_rounds", "median")
    )

    summary["gap"] = (
        summary["mean_train_auc"]
        - summary["mean_val_auc"]
    )

    summary = summary.sort_values(
        "mean_val_auc",
        ascending=False
    ).reset_index(drop=True)

    best = summary.iloc[0]

    best_params = {
        "max_depth": int(best["max_depth"]),
        "weight_mode": str(best["weight_mode"]),
        "n_estimators": int(best["best_rounds"])
    }

    history, best_rounds = histories[
        (
            best_params["max_depth"],
            best_params["weight_mode"]
        )
    ]

    print("\n========== CV SUMMARY ==========")
    print(summary.round(6).to_string(index=False))

    print("\nBest parameters:", best_params)

    return (
        best_params,
        cv_results,
        summary,
        history,
        best_rounds
    )


# ==================================================
# 5. CREATE FINAL TRAINING PIPELINE
# ==================================================

def create_pipeline(X, y, best_params):

    weight = calculate_class_weight(
        y,
        best_params["weight_mode"]
    )

    return Pipeline([
        (
            "preprocessor",
            create_xgb_preprocessor(X)
        ),
        (
            "classifier",
            create_model(
                max_depth=best_params["max_depth"],
                scale_pos_weight=weight,
                n_estimators=best_params["n_estimators"],
                early_stopping=False
            )
        )
    ])


# ==================================================
# 6. VISUALIZE TRAINING HISTORY
# ==================================================

def plot_training_history(
    history,
    best_rounds,
    output_dir
):

    train_auc = history["validation_0"]["auc"]
    val_auc = history["validation_1"]["auc"]

    rounds = np.arange(1, len(train_auc) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(
        rounds,
        train_auc,
        label="Training AUC"
    )

    plt.plot(
        rounds,
        val_auc,
        label="Validation AUC"
    )

    plt.axvline(
        best_rounds,
        linestyle="--",
        label=f"Best iteration: {best_rounds}"
    )

    plt.xlabel("Boosting Round")
    plt.ylabel("ROC-AUC")
    plt.title("XGBoost - Training History (Fold 1)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "training_history_xgb.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 7. VISUALIZE PREDICTION RESULTS
# ==================================================

def visualize_results(
    y_true,
    y_pred,
    y_prob,
    output_dir
):

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["Normal", "Fraud"],
        cmap="Blues"
    )

    plt.title("XGBoost - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix_xgb.png",
        dpi=150
    )

    plt.close()

    # ROC Curve
    RocCurveDisplay.from_predictions(
        y_true,
        y_prob,
        name="XGBoost"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("XGBoost - ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve_xgb.png",
        dpi=150
    )

    plt.close()

    # Precision-Recall Curve
    PrecisionRecallDisplay.from_predictions(
        y_true,
        y_prob,
        name="XGBoost"
    )

    plt.axhline(
        np.mean(y_true),
        linestyle="--",
        label="Baseline"
    )

    plt.title("XGBoost - Precision Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "pr_curve_xgb.png",
        dpi=150
    )

    plt.close()

    # Prediction Score Distribution
    labels = np.asarray(y_true)

    plt.figure(figsize=(10, 6))

    plt.hist(
        y_prob[labels == 0],
        bins=np.linspace(0, 1, 51),
        density=True,
        alpha=0.6,
        label="Normal"
    )

    plt.hist(
        y_prob[labels == 1],
        bins=np.linspace(0, 1, 51),
        density=True,
        alpha=0.6,
        label="Fraud"
    )

    plt.xlabel("Fraud Prediction Score")
    plt.ylabel("Density")
    plt.title("XGBoost - Prediction Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "probability_distribution_xgb.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 8. FEATURE IMPORTANCE
# ==================================================

def plot_feature_importance(model, output_dir):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": classifier.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        output_dir.parent / "feature_importance_xgb.csv",
        index=False
    )

    top_features = importance.head(20)

    plt.figure(figsize=(10, 8))

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Feature Importance")
    plt.title("XGBoost - Top 20 Important Features")
    plt.tight_layout()

    plt.savefig(
        output_dir / "feature_importance_xgb.png",
        dpi=150
    )

    plt.close()


# ==================================================
# 9. MAIN TRAINING PROCESS
# ==================================================

def main():

    start_time = time.time()

    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"

    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Step 1: Load dataset
    print("[1/9] Loading dataset...")

    X, y, X_test, test_ids, submission = load_data()

    print("Training samples:", len(X))
    print("Testing samples:", len(X_test))
    print(f"Fraud ratio: {y.mean():.4%}")

    # Step 2: Split dataset
    print("\n[2/9] Splitting dataset...")

    X_train, X_val, y_train, y_val = split_data(X, y)

    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))

    # Step 3: Hyperparameter tuning
    print("\n[3/9] Hyperparameter tuning...")

    (
        best_params,
        cv_results,
        cv_summary,
        history,
        best_rounds
    ) = tune_xgboost(X_train, y_train)

    cv_results.to_csv(
        results_dir / "cv_results_xgb.csv",
        index=False
    )

    cv_summary.to_csv(
        results_dir / "cv_summary_xgb.csv",
        index=False
    )

    pd.DataFrame([best_params]).to_csv(
        results_dir / "best_params_xgb.csv",
        index=False
    )

    # Step 4: Train optimized model
    print("\n[4/9] Training optimized XGBoost...")

    model = create_pipeline(
        X_train,
        y_train,
        best_params
    )

    model.fit(X_train, y_train)

    # Step 5: Evaluate model
    print("\n[5/9] Evaluating model...")

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = evaluate_model(
        y_val,
        y_pred,
        y_prob
    )

    pd.DataFrame([metrics]).to_csv(
        results_dir / "metrics_xgb.csv",
        index=False
    )

    # Export validation predictions for ensemble
    original_ids = pd.read_csv(
        ROOT_DIR / "data" / "train.csv",
        usecols=["id"]
    )

    validation_predictions = pd.DataFrame({
        "id": original_ids.loc[
            X_val.index, "id"
        ].to_numpy(),
        "is_fraud": y_val.to_numpy(),
        "prediction": y_prob
    })

    validation_predictions.to_csv(
        results_dir / "validation_predictions_xgb.csv",
        index=False
    )

    # Step 6: Overfitting / Underfitting analysis
    print("\n[6/9] Analyzing model fitting...")

    fit_results = evaluate_fit(
        model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    fit_results.to_csv(
        results_dir / "fit_analysis_xgb.csv"
    )

    # Step 7: Visualizations
    print("\n[7/9] Generating visualizations...")

    visualize_results(
        y_val,
        y_pred,
        y_prob,
        figures_dir
    )

    plot_training_history(
        history,
        best_rounds,
        figures_dir
    )

    plot_feature_importance(
        model,
        figures_dir
    )

    # Step 8: Retrain on full dataset
    print("\n[8/9] Training on full dataset...")

    final_model = create_pipeline(
        X,
        y,
        best_params
    )

    final_model.fit(X, y)

    test_probabilities = (
        final_model.predict_proba(X_test)[:, 1]
    )

    # Step 9: Generate submission
    print("\n[9/9] Saving model and submission...")

    assert test_ids.is_unique
    assert submission["id"].is_unique

    assert len(submission) == len(X_test)
    assert set(submission["id"]) == set(test_ids)

    submission["is_fraud"] = submission["id"].map(
        pd.Series(
            test_probabilities,
            index=test_ids
        )
    )

    assert submission["is_fraud"].notna().all()

    assert submission["is_fraud"].between(
        0, 1
    ).all()

    submission.to_csv(
        results_dir / "submission_xgb.csv",
        index=False
    )

    joblib.dump(
        final_model,
        models_dir / "xgboost.joblib"
    )

    elapsed = time.time() - start_time

    print("\n========== TRAINING COMPLETED ==========")

    print("Best parameters:", best_params)
    print("Submission shape:", submission.shape)

    print(f"Total time: {elapsed:.2f} seconds")

    print("\nSubmission preview:")
    print(submission.head())


if __name__ == "__main__":
    main()