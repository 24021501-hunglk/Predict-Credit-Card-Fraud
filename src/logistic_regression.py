import argparse
import time
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocess import (
    ROOT_DIR,
    load_data,
    split_data,
    create_preprocessor
)

from src.hyperparameter_tuning import tune_logistic_regression
from src.evaluate import evaluate_model, evaluate_fit
from src.learning_curve import plot_learning_curve
from src.visualization import visualize_results


def create_model(X):

    return Pipeline([
        ("preprocessor", create_preprocessor(X)),

        ("classifier", LogisticRegression(
            solver="lbfgs",
            C=1.0,
            max_iter=1000,
            random_state=42
        ))
    ])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--skip-learning-curve",
        action="store_true"
    )

    args = parser.parse_args()

    start_time = time.time()

    # Create output directories
    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    figures_dir = results_dir / "figures"

    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # 1. Load dataset
    print("[1/10] Loading dataset...")

    X, y, X_test, test_ids, submission = load_data()

    print("Training samples:", len(X))
    print("Testing samples:", len(X_test))
    print(f"Fraud ratio: {y.mean():.4%}")

    # 2. Split dataset
    print("\n[2/10] Splitting dataset...")

    X_train, X_val, y_train, y_val = split_data(X, y)

    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))

    # 3. Train baseline model
    print("\n[3/10] Training baseline Logistic Regression...")

    baseline_model = create_model(X_train)

    baseline_model.fit(X_train, y_train)

    baseline_pred = baseline_model.predict(X_val)

    baseline_prob = baseline_model.predict_proba(
        X_val
    )[:, 1]

    baseline_metrics = evaluate_model(
        y_val,
        baseline_pred,
        baseline_prob
    )

    # 4. Hyperparameter tuning
    print("\n[4/10] Hyperparameter tuning...")

    model = create_model(X_train)

    model, cv_results = tune_logistic_regression(
        model,
        X_train,
        y_train
    )

    pd.DataFrame(cv_results).to_csv(
        results_dir / "cv_results_lr.csv",
        index=False
    )

    # 5. Evaluate optimized model
    print("\n[5/10] Evaluating optimized model...")

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = evaluate_model(
        y_val,
        y_pred,
        y_prob
    )

    # Compare baseline and optimized model
    comparison = pd.DataFrame({
        "Baseline": baseline_metrics,
        "Optimized": metrics
    })

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.round(6))

    comparison.to_csv(
        results_dir / "comparison_lr.csv"
    )

    # 6. Analyze overfitting and underfitting
    print("\n[6/10] Analyzing model fitting...")

    fit_results = evaluate_fit(
        model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    fit_results.to_csv(
        results_dir / "fit_analysis_lr.csv"
    )

    # 7. Generate learning curve
    print("\n[7/10] Generating learning curve...")

    if not args.skip_learning_curve:

        plot_learning_curve(
            model,
            X_train,
            y_train,
            figures_dir / "learning_curve_lr.png"
        )

    else:
        print("Learning curve skipped.")

    # 8. Visualize prediction results
    print("\n[8/10] Visualizing results...")

    visualize_results(
        y_val,
        y_pred,
        y_prob,
        figures_dir
    )

    # Save evaluation metrics
    pd.DataFrame([metrics]).to_csv(
        results_dir / "metrics_lr.csv",
        index=False
    )

    # 9. Train on full dataset
    print("\n[9/10] Training on full dataset...")

    model.fit(X, y)

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # 10. Generate submission
    print("\n[10/10] Saving model and submission...")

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
        results_dir / "submission_lr.csv",
        index=False
    )

    joblib.dump(
        model,
        models_dir / "logistic_regression.joblib"
    )

    elapsed = time.time() - start_time

    print("\n========== TRAINING COMPLETED ==========")

    print("Submission shape:", submission.shape)

    print(f"Total time: {elapsed:.2f} seconds")

    print("\nSubmission preview:")
    print(submission.head())


if __name__ == "__main__":
    main()