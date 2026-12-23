"""Compare Kaggle training data with a labeled external test dataset.

Place in src/ and run: python src/distribution_shift.py
This script never modifies the fraud model, source data or submissions.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET = "is_fraud"
EPS = 1e-6


def load_data(train_path, external_path):
    train = pd.read_csv(train_path)
    external = pd.read_csv(external_path)
    features = [c for c in train.columns if c not in {"id", TARGET}]
    for name, data in [("train", train), ("external", external)]:
        missing = sorted(set(features + [TARGET]) - set(data.columns))
        if missing:
            raise ValueError(f"{name}: missing columns: {missing}")
        if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
            raise ValueError(f"{name}: {TARGET} must contain both 0 and 1, without missing labels")
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(train[c])
               and not pd.api.types.is_bool_dtype(train[c])]
    categorical = [c for c in features if c not in numeric]
    # Use the training schema consistently; do not learn feature types from test.
    for name, data in [("train", train), ("external", external)]:
        for col in numeric:
            values = pd.to_numeric(data[col], errors="coerce")
            if (data[col].notna() & values.isna()).any():
                raise ValueError(f"{name}: non-numeric values in {col}")
            data[col] = values.replace([np.inf, -np.inf], np.nan)
        for col in categorical:
            data[col] = data[col].astype("string").fillna("<MISSING>").astype(str)
        data[TARGET] = data[TARGET].astype(int)
    return train, external, numeric, categorical


def psi(p, q):
    """PSI with smoothing; both inputs must describe the same bins."""
    p = np.maximum(np.asarray(p, dtype=float), EPS)
    q = np.maximum(np.asarray(q, dtype=float), EPS)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def psi_level(value):
    if not np.isfinite(value):
        return "unavailable"
    if value < 0.1:
        return "low"
    if value < 0.25:
        return "moderate"
    return "high"


def numeric_psi(a, b):
    """Reference quantile bins from training only; missing values get a bin."""
    ref = a.dropna().to_numpy(dtype=float)
    if not len(ref):
        return np.nan
    if ref.min() == ref.max():
        def proportions(s):
            v = ref[0]
            return np.array([(s < v).sum(), (s == v).sum(),
                             (s > v).sum(), s.isna().sum()]) / len(s)
    else:
        unique = np.unique(ref)
        if len(unique) <= 10:
            cuts = unique[:-1]
        else:
            cuts = np.unique(np.quantile(ref, np.linspace(0.1, 0.9, 9)))
            cuts = cuts[(cuts >= ref.min()) & (cuts < ref.max())]
        # Discrete features can have duplicate quantiles. If all inner cuts
        # collapse, use the observed minimum to separate it from higher values.
        if not len(cuts):
            cuts = np.array([ref.min()])
        def proportions(s):
            valid = s.dropna().to_numpy(dtype=float)
            bins = np.searchsorted(cuts, valid, side="left")
            counts = np.bincount(bins, minlength=len(cuts) + 1)
            return np.append(counts, s.isna().sum()) / len(s)
    return psi(proportions(a), proportions(b))


def categorical_distributions(a, b):
    p, q = a.value_counts(normalize=True).align(
        b.value_counts(normalize=True), join="outer", fill_value=0.0
    )
    return p, q


def tv_distance(a, b):
    p, q = categorical_distributions(a, b)
    return float(0.5 * np.abs(p - q).sum())


def ks(a, b):
    a, b = a.dropna(), b.dropna()
    if a.empty or b.empty:
        return np.nan, np.nan
    result = ks_2samp(a, b, alternative="two-sided", method="asymp")
    return float(result.statistic), float(result.pvalue)


def single_feature_auc(data, col):
    valid = data[col].notna()
    y = data.loc[valid, TARGET]
    if y.nunique() != 2:
        return np.nan
    # AUC below 0.5 indicates an inverse association, not necessarily a weak one.
    return roc_auc_score(y, data.loc[valid, col])


def compare_numeric(train, external, columns):
    rows = []
    for col in columns:
        a, b = train[col], external[col]
        statistic, pvalue = ks(a, b)
        value = numeric_psi(a, b)
        row = {"feature": col, "type": "numeric", "psi": value,
               "psi_level": psi_level(value), "ks_statistic": statistic,
               "ks_pvalue": pvalue, "train_missing_rate": a.isna().mean(),
               "external_missing_rate": b.isna().mean()}
        for name, series in [("train", a), ("external", b)]:
            for metric in ["mean", "median", "std", "min", "max"]:
                row[f"{name}_{metric}"] = getattr(series, metric)()
        rows.append(row)
    return pd.DataFrame(rows)


def compare_categorical(train, external, columns):
    rows, levels = [], []
    for col in columns:
        a, b = train[col], external[col]
        p, q = categorical_distributions(a, b)
        value = psi(p, q)
        rows.append({"feature": col, "type": "categorical", "psi": value,
                     "psi_level": psi_level(value), "tv_distance": tv_distance(a, b),
                     "train_unique": a.nunique(), "external_unique": b.nunique(),
                     "unseen_external_rate": (~b.isin(a.unique())).mean()})
        for level in p.index:
            levels.append({"feature": col, "category": level,
                           "train_proportion": p[level], "external_proportion": q[level],
                           "difference": q[level] - p[level]})
    return pd.DataFrame(rows), pd.DataFrame(levels)


def compare_feature_target(train, external, numeric, categorical):
    rows, level_rows = [], []
    t0, t1 = train[train[TARGET] == 0], train[train[TARGET] == 1]
    e0, e1 = external[external[TARGET] == 0], external[external[TARGET] == 1]
    for col in numeric:
        a, b = single_feature_auc(train, col), single_feature_auc(external, col)
        rows.append({"feature": col, "type": "numeric",
                     "train_feature_auc": a, "external_feature_auc": b,
                     "feature_auc_abs_change": abs(b - a),
                     "class_0_ks": ks(t0[col], e0[col])[0],
                     "class_1_ks": ks(t1[col], e1[col])[0]})
    for col in categorical:
        a, b = tv_distance(t0[col], t1[col]), tv_distance(e0[col], e1[col])
        rows.append({"feature": col, "type": "categorical",
                     "train_class_separation_tv": a, "external_class_separation_tv": b,
                     "class_separation_tv_abs_change": abs(b - a),
                     "class_0_tv": tv_distance(t0[col], e0[col]),
                     "class_1_tv": tv_distance(t1[col], e1[col])})
        # Counts help identify unreliable rates for rare categories.
        t = train.groupby(col)[TARGET].agg(["size", "mean"]).add_prefix("train_")
        e = external.groupby(col)[TARGET].agg(["size", "mean"]).add_prefix("external_")
        joined = t.join(e, how="outer").rename_axis("category").reset_index()
        joined.insert(0, "feature", col)
        joined = joined.rename(columns={"train_size": "train_count", "external_size": "external_count",
                                        "train_mean": "train_fraud_rate", "external_mean": "external_fraud_rate"})
        joined["fraud_rate_change"] = joined.external_fraud_rate - joined.train_fraud_rate
        level_rows.append(joined)
    return pd.DataFrame(rows), pd.concat(level_rows, ignore_index=True) if level_rows else pd.DataFrame()


def compare_correlations(train, external, numeric, output_dir, sample_size):
    # Spearman correlations capture monotonic relationships. Use a reproducible sample.
    def corr(data):
        return data[numeric].sample(n=min(len(data), sample_size), random_state=RANDOM_STATE).corr(method="spearman")
    a, b = corr(train), corr(external)
    a.to_csv(output_dir / "correlation_train.csv")
    b.to_csv(output_dir / "correlation_external.csv")
    (b - a).to_csv(output_dir / "correlation_difference.csv")
    rows = [{"feature_1": c, "feature_2": d, "train_correlation": a.loc[c, d],
             "external_correlation": b.loc[c, d], "absolute_change": abs(b.loc[c, d] - a.loc[c, d])}
            for i, c in enumerate(numeric) for d in numeric[i + 1:]]
    return pd.DataFrame(rows).sort_values("absolute_change", ascending=False) if rows else pd.DataFrame(rows)


def adversarial_validation(train, external, numeric, categorical, sample_size):
    features = numeric + categorical
    n = min(len(train), len(external), sample_size)
    if n < 10:
        raise ValueError("Adversarial validation needs at least 10 rows from each source")
    a = train[features].sample(n=n, random_state=RANDOM_STATE)
    b = external[features].sample(n=n, random_state=RANDOM_STATE)
    X = pd.concat([a, b], ignore_index=True)
    y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    # Neither id nor is_fraud is included: source labels only.
    preprocessing = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                       dtype=np.float32), categorical),
    ])
    model = Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                                     objective="binary:logistic", eval_metric="auc", tree_method="hist",
                                     random_state=RANDOM_STATE, n_jobs=4)),
    ])
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    # Permutation importance on held-out source-classification data; original feature names.
    importance = permutation_importance(model, X_val, y_val, scoring="roc_auc",
                                        n_repeats=2, random_state=RANDOM_STATE, n_jobs=1)
    ranking = pd.DataFrame({"feature": features, "importance_mean": importance.importances_mean,
                            "importance_std": importance.importances_std})
    ranking = ranking.sort_values("importance_mean", ascending=False)
    summary = pd.DataFrame([{"samples_per_source": n, "training_samples": len(X_train),
                             "validation_samples": len(X_val), "roc_auc": auc}])
    return summary, ranking


def plot_results(label_summary, shift, importance, figures_dir):
    plt.figure(figsize=(6, 4))
    plt.bar(label_summary["dataset"], label_summary["fraud_rate"] * 100)
    plt.ylabel("Fraud rate (%)")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png", dpi=150)
    plt.close()

    top = shift.dropna(subset=["psi"]).nlargest(15, "psi").sort_values("psi")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["psi"])
    plt.axvline(0.1, linestyle="--", label="PSI 0.10")
    plt.axvline(0.25, linestyle=":", label="PSI 0.25")
    plt.xlabel("Population Stability Index (PSI)")
    plt.title("Top Feature Distribution Shifts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_psi.png", dpi=150)
    plt.close()

    if not importance.empty:
        top = importance.head(15).sort_values("importance_mean")
        plt.figure(figsize=(9, 7))
        plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
        plt.xlabel("Mean decrease in source ROC-AUC")
        plt.title("Adversarial Validation - Permutation Importance")
        plt.tight_layout()
        plt.savefig(figures_dir / "adversarial_importance.png", dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT_DIR / "data" / "train.csv")
    parser.add_argument("--external", type=Path, default=ROOT_DIR / "data" / "test_synthetic.csv")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "results" / "distribution_shift")
    parser.add_argument("--sample-size", type=int, default=50_000,
                        help="Rows per source for adversarial validation and correlation analysis")
    parser.add_argument("--skip-adversarial", action="store_true")
    args = parser.parse_args()
    if args.sample_size < 10:
        parser.error("--sample-size must be at least 10")
    output_dir = args.output
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading datasets...")
    train, external, numeric, categorical = load_data(args.train, args.external)
    print(f"Numeric features: {len(numeric)} | Categorical/boolean: {len(categorical)}")

    print("\n[2/7] Comparing label distributions...")
    labels = pd.DataFrame([{"dataset": name, "samples": len(data),
                            "normal": int((data[TARGET] == 0).sum()),
                            "fraud": int(data[TARGET].sum()), "fraud_rate": data[TARGET].mean()}
                           for name, data in [("train", train), ("external", external)]])
    labels.to_csv(output_dir / "class_distribution.csv", index=False)
    print(labels.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n[3/7] Comparing numerical and categorical features...")
    num = compare_numeric(train, external, numeric)
    cat, levels = compare_categorical(train, external, categorical)
    num.to_csv(output_dir / "numeric_shift.csv", index=False)
    cat.to_csv(output_dir / "categorical_shift.csv", index=False)
    levels.to_csv(output_dir / "categorical_levels.csv", index=False)
    shift = pd.concat([num, cat], ignore_index=True).sort_values("psi", ascending=False)
    shift.to_csv(output_dir / "feature_shift_summary.csv", index=False)
    print("\n========== TOP FEATURE SHIFTS (PSI) ==========")
    print(shift[["feature", "type", "psi", "psi_level"]].head(15).round(6).to_string(index=False))

    print("\n[4/7] Comparing feature-target relationships...")
    target, rates = compare_feature_target(train, external, numeric, categorical)
    target.to_csv(output_dir / "feature_target_shift.csv", index=False)
    rates.to_csv(output_dir / "categorical_fraud_rates.csv", index=False)
    # Compare conditional shifts separately; KS and TV are not interchangeable.
    for kind, metric in [("numeric", "ks"), ("categorical", "tv")]:
        subset = target[target["type"] == kind]
        cols = ["feature", f"class_0_{metric}", f"class_1_{metric}"]
        if not subset.empty:
            print(f"\n========== CLASS-CONDITIONAL {metric.upper()} ==========")
            print(subset[cols].sort_values(cols[-1], ascending=False).head(10).round(6).to_string(index=False))

    print("\n[5/7] Comparing feature correlations...")
    correlations = compare_correlations(train, external, numeric, output_dir, args.sample_size)
    correlations.to_csv(output_dir / "correlation_shift.csv", index=False)
    print(correlations.head(5).round(6).to_string(index=False))

    print("\n[6/7] Running adversarial validation...")
    importance = pd.DataFrame()
    if not args.skip_adversarial:
        adversarial, importance = adversarial_validation(train, external, numeric, categorical, args.sample_size)
        adversarial.to_csv(output_dir / "adversarial_metrics.csv", index=False)
        importance.to_csv(output_dir / "adversarial_feature_importance.csv", index=False)
        print("\n========== ADVERSARIAL VALIDATION ==========")
        print(f"ROC-AUC: {adversarial.loc[0, 'roc_auc']:.6f}")
        print(importance.head(10).round(6).to_string(index=False))
    else:
        print("Skipped by --skip-adversarial")

    print("\n[7/7] Saving figures...")
    plot_results(labels, shift, importance, figures_dir)
    print("\n========== DISTRIBUTION SHIFT ANALYSIS COMPLETED ==========")
    print(f"Results: {output_dir}")
    print("PSI levels are heuristic, not proof of concept shift or model failure.")
    print("Treat this external dataset as diagnostic data if it guides further model tuning.")


if __name__ == "__main__":
    main()
