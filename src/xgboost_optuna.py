import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from xgboost_robust import make_model


# ==================================================
# CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / "data" / "train.csv"

RESULTS_DIR = ROOT_DIR / "results" / "xgboost_optuna"

TARGET = "is_fraud"
ID_COLUMN = "id"

RANDOM_STATE = 42

N_SPLITS = 3
N_TRIALS = 30
N_JOBS = 4

MAX_ESTIMATORS = 4000
EARLY_STOPPING_ROUNDS = 100

BASELINE_AUC = 0.947467

STUDY_NAME = "xgboost_v4_optimization"


# ==================================================
# LOAD DATA
# ==================================================

def load_data():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[ID_COLUMN, TARGET])
    y = df[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Invalid target labels.")

    print(f"Train samples: {len(X):,}")
    print(f"Features:      {X.shape[1]}")
    print(f"Fraud rate:    {y.mean():.4%}")

    return X, y


# ==================================================
# HYPERPARAMETER SEARCH SPACE
# ==================================================

def suggest_parameters(trial):
    return {
        "max_depth": trial.suggest_int(
            "max_depth", 2, 6
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.1, log=True
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 30
        ),

        "gamma": trial.suggest_float(
            "gamma", 0.0, 2.0
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha", 1e-6, 10.0, log=True
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.1, 30.0, log=True
        ),
    }


# ==================================================
# OPTUNA OBJECTIVE
# ==================================================

def objective(trial, X, y):
    start_time = time.perf_counter()

    params = suggest_parameters(trial)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_scores = []
    train_scores = []
    best_iterations = []

    print(f"\n{'=' * 60}")
    print(f"TRIAL {trial.number}")
    print(f"{'=' * 60}")

    for name, value in params.items():
        print(f"{name:<22}: {value}")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        print(f"\n--- Fold {fold}/{N_SPLITS} ---")

        # ------------------------------------------
        # SPLIT DATA
        # ------------------------------------------

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        # ------------------------------------------
        # REUSE EXISTING PIPELINE
        # ------------------------------------------

        pipeline = make_model(X_train)

        processor = pipeline[:-1]
        model = pipeline.steps[-1][1]

        # ------------------------------------------
        # PREPROCESSING
        # ------------------------------------------

        X_train_processed = processor.fit_transform(
            X_train, y_train
        )

        X_val_processed = processor.transform(
            X_val
        )

        # ------------------------------------------
        # CONFIGURE XGBOOST
        # ------------------------------------------

        model.set_params(
            **params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            n_estimators=MAX_ESTIMATORS,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            callbacks=None,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=0,
        )

        # ------------------------------------------
        # TRAIN MODEL
        # ------------------------------------------

        model.fit(
            X_train_processed,
            y_train,
            eval_set=[
                (X_val_processed, y_val)
            ],
            verbose=False,
        )

        # ------------------------------------------
        # EVALUATE MODEL
        # ------------------------------------------

        train_probs = model.predict_proba(
            X_train_processed
        )[:, 1]

        val_probs = model.predict_proba(
            X_val_processed
        )[:, 1]

        train_auc = roc_auc_score(
            y_train, train_probs
        )

        val_auc = roc_auc_score(
            y_val, val_probs
        )

        best_iteration = model.best_iteration + 1

        train_scores.append(train_auc)
        fold_scores.append(val_auc)
        best_iterations.append(best_iteration)

        auc_gap = train_auc - val_auc

        print(f"Train AUC:   {train_auc:.6f}")
        print(f"Val AUC:     {val_auc:.6f}")
        print(f"AUC gap:     {auc_gap:.6f}")
        print(f"Best rounds: {best_iteration}")

        # ------------------------------------------
        # OPTUNA PRUNING
        # ------------------------------------------

        trial.report(
            float(np.mean(fold_scores)),
            step=fold - 1,
        )

        if fold < N_SPLITS and trial.should_prune():
            print("Trial pruned.")

            raise optuna.TrialPruned()

    # ==============================================
    # TRIAL SUMMARY
    # ==============================================

    mean_auc = float(np.mean(fold_scores))

    std_auc = float(
        np.std(fold_scores, ddof=1)
    )

    mean_train_auc = float(
        np.mean(train_scores)
    )

    mean_gap = mean_train_auc - mean_auc

    elapsed = time.perf_counter() - start_time

    # Save additional information

    trial.set_user_attr(
        "cv_std_auc", std_auc
    )

    trial.set_user_attr(
        "mean_train_auc", mean_train_auc
    )

    trial.set_user_attr(
        "mean_auc_gap", mean_gap
    )

    trial.set_user_attr(
        "best_iterations", best_iterations
    )

    trial.set_user_attr(
        "fold_scores", fold_scores
    )

    trial.set_user_attr(
        "elapsed_seconds", elapsed
    )

    print("\n--- Trial summary ---")

    print(f"Mean CV AUC: {mean_auc:.6f}")
    print(f"Std CV AUC:  {std_auc:.6f}")
    print(f"Mean gap:    {mean_gap:.6f}")
    print(f"Best rounds: {best_iterations}")
    print(f"Elapsed:     {elapsed:.2f}s")

    return mean_auc


# ==================================================
# CREATE OR RESUME OPTUNA STUDY
# ==================================================

def create_study():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    db_path = RESULTS_DIR / "optuna_study.db"

    storage = f"sqlite:///{db_path.as_posix()}"

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_STATE,
        n_startup_trials=5,
    )

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=1,
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    return study


# ==================================================
# SAVE RESULTS
# ==================================================

def save_results(study):
    # Save every trial

    trials_df = study.trials_dataframe()

    trials_df.to_csv(
        RESULTS_DIR / "trials.csv",
        index=False,
    )

    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    if not completed:
        print("No completed trials yet.")
        return

    best_trial = study.best_trial

    best_params = best_trial.params.copy()

    best_iterations = best_trial.user_attrs[
        "best_iterations"
    ]

    # Use median boosting rounds for final CV

    best_params["n_estimators"] = int(
        np.median(best_iterations)
    )

    # ------------------------------------------
    # BEST HYPERPARAMETERS
    # ------------------------------------------

    with open(
        RESULTS_DIR / "best_params.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            best_params,
            file,
            indent=4,
        )

    # ------------------------------------------
    # OPTIMIZATION SUMMARY
    # ------------------------------------------

    summary = {
        "best_trial": best_trial.number,
        "best_cv_auc": best_trial.value,
        "cv_std_auc": best_trial.user_attrs[
            "cv_std_auc"
        ],
        "mean_train_auc": best_trial.user_attrs[
            "mean_train_auc"
        ],
        "mean_auc_gap": best_trial.user_attrs[
            "mean_auc_gap"
        ],
        "best_iterations": best_iterations,
        "baseline_5fold_auc": BASELINE_AUC,
        "total_trials": len(study.trials),
        "completed_trials": len(completed),
        "pruned_trials": sum(
            trial.state == optuna.trial.TrialState.PRUNED
            for trial in study.trials
        ),
        "best_params": best_params,
    }

    with open(
        RESULTS_DIR / "optimization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    # ------------------------------------------
    # PARAMETER IMPORTANCE
    # ------------------------------------------

    if len(completed) >= 2:
        try:
            importance = (
                optuna.importance.get_param_importances(
                    study
                )
            )

            importance_df = pd.DataFrame({
                "parameter": list(importance.keys()),
                "importance": list(importance.values()),
            })

            importance_df.to_csv(
                RESULTS_DIR / "param_importance.csv",
                index=False,
            )

        except Exception as error:
            print(f"Importance unavailable: {error}")

    # ------------------------------------------
    # OPTIMIZATION HISTORY
    # ------------------------------------------

    try:
        import matplotlib.pyplot as plt

        ax = (
            optuna.visualization.matplotlib
            .plot_optimization_history(study)
        )

        ax.figure.savefig(
            RESULTS_DIR / "optimization_history.png",
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(ax.figure)

    except Exception as error:
        print(f"Plot unavailable: {error}")


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(study):
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    if not completed:
        return

    best = study.best_trial

    print("\n========== OPTIMIZATION SUMMARY ==========")

    print(f"Total trials:      {len(study.trials)}")
    print(f"Completed trials:  {len(completed)}")
    print(f"Best trial:        {best.number}")
    print(f"Best 3-Fold AUC:   {best.value:.6f}")
    print(f"Baseline 5-Fold:   {BASELINE_AUC:.6f}")

    print("\n========== BEST PARAMETERS ==========")

    for name, value in best.params.items():
        print(f"{name:<25}: {value}")

    rounds = best.user_attrs["best_iterations"]

    print(
        f"{'n_estimators':<25}: "
        f"{int(np.median(rounds))}"
    )

    print("\n========== TOP 5 TRIALS ==========")

    top_trials = sorted(
        completed,
        key=lambda trial: trial.value,
        reverse=True,
    )[:5]

    for trial in top_trials:
        print(
            f"Trial {trial.number:<4} | "
            f"AUC: {trial.value:.6f}"
        )

    print(f"\nResults saved to: {RESULTS_DIR}")


# ==================================================
# MAIN
# ==================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=N_TRIALS,
        help="Number of additional Optuna trials.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Optimization time budget in seconds.",
    )

    args = parser.parse_args()

    print("[1/4] Loading training dataset...")

    X, y = load_data()

    print("\n[2/4] Creating Optuna study...")

    study = create_study()

    print(f"Existing trials: {len(study.trials)}")

    print("\n[3/4] Running optimization...")

    try:
        study.optimize(
            lambda trial: objective(trial, X, y),
            n_trials=args.trials,
            timeout=args.timeout,
            n_jobs=1,
            gc_after_trial=True,
        )

    except KeyboardInterrupt:
        print("\nOptimization interrupted.")

    finally:
        print("\n[4/4] Saving results...")

        save_results(study)
        display_results(study)


if __name__ == "__main__":
    main()