from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)


def tune_logistic_regression(model, X_train, y_train):

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    param_grid = {
        "classifier__C": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100
        ],
        "classifier__class_weight": [
            "balanced"
        ]
    }

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=2,
        verbose=2,
        return_train_score=True,
        refit=True
    )

    search.fit(X_train, y_train)

    print("\n========== HYPERPARAMETER TUNING ==========")

    print("Best parameters:", search.best_params_)
    print(f"Best CV score: {search.best_score_:.6f}")

    return search.best_estimator_, search.cv_results_