import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    log_loss,
    auc
)


def evaluate_model(y_true, y_pred, y_prob):

    precision, recall, _ = precision_recall_curve(
        y_true, y_prob
    )

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(y_true, y_prob),

        "PR-AUC": auc(recall, precision),

        "Average Precision": average_precision_score(
            y_true, y_prob
        ),

        "Log Loss": log_loss(y_true, y_prob)
    }

    print("\n========== MODEL EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name:<20}: {value:.6f}")

    return metrics


def evaluate_fit(model, X_train, y_train, X_val, y_val):

    train_probs = model.predict_proba(X_train)[:, 1]
    val_probs = model.predict_proba(X_val)[:, 1]

    results = pd.DataFrame({
        "Training": [
            roc_auc_score(y_train, train_probs),
            average_precision_score(y_train, train_probs),
            log_loss(y_train, train_probs)
        ],

        "Validation": [
            roc_auc_score(y_val, val_probs),
            average_precision_score(y_val, val_probs),
            log_loss(y_val, val_probs)
        ]

    }, index=[
        "ROC-AUC",
        "Average Precision",
        "Log Loss"
    ])

    results["Gap"] = (
        results["Training"] - results["Validation"]
    ).abs()

    print("\n========== FIT ANALYSIS ==========")
    print(results.round(6))

    return results