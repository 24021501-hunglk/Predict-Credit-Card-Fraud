import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


def visualize_results(y_true, y_pred, y_prob, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["Normal", "Fraud"],
        cmap="Blues"
    )

    plt.title("Logistic Regression - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix_lr.png",
        dpi=150
    )

    plt.close()

    # 2. ROC Curve
    RocCurveDisplay.from_predictions(
        y_true,
        y_prob,
        name="Logistic Regression"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("Logistic Regression - ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve_lr.png",
        dpi=150
    )

    plt.close()

    # 3. Precision-Recall Curve
    PrecisionRecallDisplay.from_predictions(
        y_true,
        y_prob,
        name="Logistic Regression"
    )

    plt.axhline(
        y=np.mean(y_true),
        linestyle="--",
        label="Baseline"
    )

    plt.title("Logistic Regression - PR Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "pr_curve_lr.png",
        dpi=150
    )

    plt.close()

    # 4. Probability Distribution
    plt.figure(figsize=(10, 6))

    labels = np.asarray(y_true)
    bins = np.linspace(0, 1, 51)

    plt.hist(
        y_prob[labels == 0],
        bins=bins,
        alpha=0.6,
        density=True,
        label="Normal"
    )

    plt.hist(
        y_prob[labels == 1],
        bins=bins,
        alpha=0.6,
        density=True,
        label="Fraud"
    )

    plt.xlabel("Fraud Probability Score")
    plt.ylabel("Density")
    plt.title("Prediction Probability Distribution")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "probability_distribution_lr.png",
        dpi=150
    )

    plt.close()

    print("Visualizations saved:", output_dir)