import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

from xgboost_robust import make_model


# ==================================================
# CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "xgboost_cv"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"

TARGET = "is_fraud"
ID_COLUMN = "id"

RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5


# ==================================================
# LOAD DATA
# ==================================================

def load_data(external_path=None):
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_PATH)

    X = train.drop(columns=[ID_COLUMN, TARGET])
    y = train[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain labels 0 and 1.")

    X_test = test[X.columns].copy()

    X_external = None
    y_external = None

    if external_path is not None:
        external = pd.read_csv(external_path)

        X_external = external[X.columns].copy()
        y_external = external[TARGET].astype(int)

    print(f"Train samples: {len(X):,}")
    print(f"Test samples:  {len(X_test):,}")
    print(f"Features:      {X.shape[1]}")
    print(f"Fraud rate:    {y.mean():.4%}")

    if X_external is not None:
        print(f"External samples: {len(X_external):,}")

    return (
        X,
        y,
        X_test,
        X_external,
        y_external,
        train,
        test,
        sample,
    )


# ==================================================
# EVALUATION METRICS
# ==================================================

def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ==================================================
# CROSS VALIDATION
# ==================================================

def cross_validate(
    X,
    y,
    X_test,
    X_external=None,
    best_params=None,
):
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_predictions = np.full(len(X), np.nan)
    fold_assignments = np.zeros(len(X), dtype=int)
    validation_counts = np.zeros(len(X), dtype=int)

    test_predictions = np.zeros(len(X_test))

    external_predictions = (
        np.zeros(len(X_external))
        if X_external is not None
        else None
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        print(f"\n{'=' * 50}")
        print(f"FOLD {fold}/{N_SPLITS}")
        print(f"{'=' * 50}")

        # ------------------------------------------
        # SPLIT DATA
        # ------------------------------------------

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        print(f"Train samples: {len(X_train):,}")
        print(f"Val samples:   {len(X_val):,}")

        # ------------------------------------------
        # INITIALIZE PIPELINE
        # ------------------------------------------

        model = make_model(X_train)

        # Get XGBoost step name dynamically
        model_step = model.steps[-1][0]
        
        if best_params is not None:
            pipeline_params = {
                f"{model_step}__{key}": value
            for key, value in best_params.items()
        }

            model.set_params(**pipeline_params)

            model.set_params(**{
                f"{model_step}__objective": "binary:logistic",
                f"{model_step}__eval_metric": "auc",
                f"{model_step}__tree_method": "hist",
                f"{model_step}__random_state": 42,
                f"{model_step}__n_jobs": 4,
            })

        model.set_params(**{
            f"{model_step}__early_stopping_rounds": None,
            f"{model_step}__callbacks": None,
        })

        # ------------------------------------------
        # TRAIN MODEL
        # ------------------------------------------

        print("Training model...")

        # Pipeline handles preprocessing internally
        model.fit(X_train, y_train)

        # ------------------------------------------
        # PREDICT
        # ------------------------------------------

        print("Generating predictions...")

        train_probs = model.predict_proba(
            X_train
        )[:, 1]

        val_probs = model.predict_proba(
            X_val
        )[:, 1]

        test_probs = model.predict_proba(
            X_test
        )[:, 1]

        # ------------------------------------------
        # STORE OOF PREDICTIONS
        # ------------------------------------------

        oof_predictions[val_idx] = val_probs
        fold_assignments[val_idx] = fold
        validation_counts[val_idx] += 1

        # ------------------------------------------
        # K-FOLD ENSEMBLE
        # ------------------------------------------

        test_predictions += test_probs / N_SPLITS

        if X_external is not None:
            external_probs = model.predict_proba(
                X_external
            )[:, 1]

            external_predictions += (
                external_probs / N_SPLITS
            )

        # ------------------------------------------
        # EVALUATE FOLD
        # ------------------------------------------

        train_auc = roc_auc_score(
            y_train,
            train_probs,
        )

        metrics = calculate_metrics(
            y_val,
            val_probs,
        )

        result = {
            "fold": fold,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "train_auc": train_auc,
            "auc_gap": train_auc - metrics["roc_auc"],
            **metrics,
        }

        fold_results.append(result)

        print(f"Train AUC:  {train_auc:.6f}")
        print(f"Val AUC:    {metrics['roc_auc']:.6f}")
        print(f"PR/AP:      {metrics['average_precision']:.6f}")
        print(f"F1-score:   {metrics['f1']:.6f}")
        print(f"Recall:     {metrics['recall']:.6f}")
        print(f"AUC gap:    {result['auc_gap']:.6f}")

    # ----------------------------------------------
    # VERIFY OOF COVERAGE
    # ----------------------------------------------

    if np.isnan(oof_predictions).any():
        raise RuntimeError("Missing OOF predictions.")

    if not np.all(validation_counts == 1):
        raise RuntimeError("Invalid OOF coverage.")

    return (
        oof_predictions,
        fold_assignments,
        test_predictions,
        external_predictions,
        pd.DataFrame(fold_results),
    )

# ==================================================
# SAVE RESULTS
# ==================================================

def save_results(
    y,
    y_external,
    train,
    test,
    sample,
    oof_predictions,
    fold_assignments,
    test_predictions,
    external_predictions,
    fold_results,
):
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Fold metrics

    fold_results.to_csv(
        RESULTS_DIR / "fold_metrics.csv",
        index=False,
    )

    # 2. OOF predictions

    oof_df = pd.DataFrame({
        ID_COLUMN: train[ID_COLUMN],
        TARGET: y,
        "fold": fold_assignments,
        "fraud_probability": oof_predictions,
    })

    oof_df.to_csv(
        RESULTS_DIR / "oof_predictions.csv",
        index=False,
    )

    # 3. Test predictions

    test_df = pd.DataFrame({
        ID_COLUMN: test[ID_COLUMN],
        TARGET: test_predictions,
    })

    test_df.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    # 4. Kaggle submission

    prediction_map = test_df.set_index(
        ID_COLUMN
    )[TARGET]

    submission = sample.copy()

    submission[TARGET] = submission[
        ID_COLUMN
    ].map(prediction_map)

    if submission[TARGET].isna().any():
        raise ValueError("Submission ID mismatch.")

    submission.to_csv(
        RESULTS_DIR / "submission.csv",
        index=False,
    )

    # 5. Summary metrics

    oof_metrics = calculate_metrics(
        y,
        oof_predictions,
    )

    summary = {
        "cv_mean_auc": fold_results["roc_auc"].mean(),
        "cv_std_auc": fold_results["roc_auc"].std(),
        "cv_min_auc": fold_results["roc_auc"].min(),
        "cv_max_auc": fold_results["roc_auc"].max(),
        "mean_train_auc": fold_results["train_auc"].mean(),
        "mean_auc_gap": fold_results["auc_gap"].mean(),
    }

    summary.update({
        f"oof_{key}": value
        for key, value in oof_metrics.items()
    })

    # 6. External validation

    if external_predictions is not None:
        external_metrics = calculate_metrics(
            y_external,
            external_predictions,
        )

        summary.update({
            f"external_{key}": value
            for key, value in external_metrics.items()
        })

        summary["cv_external_gap"] = (
            summary["cv_mean_auc"]
            - external_metrics["roc_auc"]
        )

        pd.DataFrame({
            TARGET: y_external,
            "fraud_probability": external_predictions,
        }).to_csv(
            RESULTS_DIR / "external_predictions.csv",
            index=False,
        )

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        RESULTS_DIR / "summary.csv",
        index=False,
    )

    return summary_df


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(fold_results, summary):
    print("\n========== CROSS VALIDATION ==========")

    columns = [
        "fold",
        "train_auc",
        "roc_auc",
        "average_precision",
        "f1",
        "recall",
        "auc_gap",
    ]

    print(
        fold_results[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n========== FINAL SUMMARY ==========")

    for name, value in summary.iloc[0].items():
        print(f"{name:<28}: {value:.6f}")

    print(f"\nResults saved to: {RESULTS_DIR}")


# ==================================================
# MAIN
# ==================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--external",
        type=Path,
        default=None,
        help="Path to labeled external dataset.",
    )
    
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="Path to optimized hyperparameters.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory.",
    )

    args = parser.parse_args()
    
    global RESULTS_DIR

    if args.output is not None:
        RESULTS_DIR = args.output

    best_params = None

    if args.params is not None:
        with open(
            args.params,
            "r",
            encoding="utf-8",
        ) as file:
            best_params = json.load(file)

        print("\nUsing optimized hyperparameters:")

        for key, value in best_params.items():
            print(f"{key:<22}: {value}")

    print("[1/4] Loading datasets...")

    (
        X,
        y,
        X_test,
        X_external,
        y_external,
        train,
        test,
        sample,
    ) = load_data(args.external)

    print("\n[2/4] Running 5-Fold Cross Validation...")

    (
        oof_predictions,
        fold_assignments,
        test_predictions,
        external_predictions,
        fold_results,
    ) = cross_validate(
        X,
        y,
        X_test,
        X_external,
        best_params=best_params,
    )

    print("\n[3/4] Saving results...")

    summary = save_results(
        y,
        y_external,
        train,
        test,
        sample,
        oof_predictions,
        fold_assignments,
        test_predictions,
        external_predictions,
        fold_results,
    )

    print("\n[4/4] Displaying results...")

    display_results(
        fold_results,
        summary,
    )


if __name__ == "__main__":
    main()