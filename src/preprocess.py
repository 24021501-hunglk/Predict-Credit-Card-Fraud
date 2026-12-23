from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

    X = train.drop(columns=["id", "is_fraud"])
    y = train["is_fraud"].astype(int)

    X_test = test[X.columns]

    return X, y, X_test, test["id"], submission


def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def create_preprocessor(X):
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
        ("numeric", StandardScaler(), numeric_cols),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore"
        ), categorical_cols),
        ("boolean", "passthrough", boolean_cols)
    ])