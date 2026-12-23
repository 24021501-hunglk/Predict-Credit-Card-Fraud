import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    learning_curve,
    StratifiedKFold
)


def plot_learning_curve(model, X, y, output_path):

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    sizes, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X,
        y=y,
        train_sizes=[0.1, 0.3, 0.6, 1.0],
        cv=cv,
        scoring="average_precision",
        shuffle=True,
        random_state=42,
        n_jobs=2
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(10, 6))

    plt.plot(
        sizes,
        train_mean,
        "o-",
        label="Training Score"
    )

    plt.plot(
        sizes,
        val_mean,
        "o-",
        label="Validation Score"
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
    plt.ylabel("Average Precision")
    plt.title("Logistic Regression - Learning Curve")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()

    print("Learning curve saved:", output_path)