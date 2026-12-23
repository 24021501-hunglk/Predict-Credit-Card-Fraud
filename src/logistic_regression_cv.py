"""5-fold Logistic Regression predictions compatible with prediction_analysis.py."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def create_model(X, c=1.0, class_weight='balanced'):
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    boolean = X.select_dtypes(include='bool').columns.tolist()
    preprocessor = ColumnTransformer([
        ('numeric', StandardScaler(), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical),
        ('boolean', 'passthrough', boolean),
    ])
    return Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='lbfgs', C=c,
            class_weight=class_weight, max_iter=1000, random_state=SEED)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--c', type=float, default=1.0)
    parser.add_argument('--class-weight', choices=['balanced', 'none'], default='balanced')
    args = parser.parse_args()
    if not np.isfinite(args.c) or args.c <= 0:
        parser.error('--c must be finite and positive')
    out = args.output or args.root / 'results/logistic_regression'
    train = pd.read_csv(args.root / 'data/train.csv')
    test = pd.read_csv(args.root / 'data/test.csv')
    sample = pd.read_csv(args.root / 'data/sample_submission.csv')
    for name, frame in [('train', train), ('test', test), ('sample', sample)]:
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError(f'Invalid IDs in {name}')
    if len(test) != len(sample) or set(test.id) != set(sample.id):
        raise ValueError('Test and sample submission ID mismatch')
    if set(train.is_fraud.unique()) != {0, 1}:
        raise ValueError('Expected binary labels')
    X = train.drop(columns=['id', 'is_fraud'])
    y = train.is_fraud.astype(int).to_numpy()
    X_test = test[X.columns]
    oof = np.full(len(y), np.nan)
    folds = np.zeros(len(y), dtype=int)
    pred = np.zeros(len(test))
    rows = []
    weight = None if args.class_weight == 'none' else 'balanced'
    print(f'Train: {len(X):,} | Test: {len(test):,} | Features: {X.shape[1]} | Fraud: {y.mean():.4%}')
    print(f'C={args.c} | class_weight={weight}', flush=True)
    start = time.perf_counter()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for f, (ti, vi) in enumerate(cv.split(X, y), 1):
        t = time.perf_counter()
        model = create_model(X.iloc[ti], args.c, weight)
        model.fit(X.iloc[ti], y[ti])
        p = model.predict_proba(X.iloc[vi])[:, 1]
        oof[vi] = p
        folds[vi] = f
        pred += model.predict_proba(X_test)[:, 1] / 5
        train_auc = roc_auc_score(y[ti], model.predict_proba(X.iloc[ti])[:, 1])
        val_auc = roc_auc_score(y[vi], p)
        rows.append(dict(fold=f, train_auc=train_auc, val_auc=val_auc,
                         auc_gap=train_auc-val_auc,
                         average_precision=average_precision_score(y[vi], p),
                         seconds=time.perf_counter()-t))
        print(f'FOLD {f}/5 | Train AUC {train_auc:.6f} | Val AUC {val_auc:.6f} | Gap {train_auc-val_auc:.6f} | {rows[-1]["seconds"]:.1f}s', flush=True)
    for p in (oof, pred):
        if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Invalid predictions')
    if not np.all(folds > 0):
        raise ValueError('Incomplete OOF')
    metrics = pd.DataFrame(rows)
    summary = pd.DataFrame([dict(cv_mean_auc=metrics.val_auc.mean(),
        cv_std_auc=metrics.val_auc.std(ddof=1), cv_mean_train_auc=metrics.train_auc.mean(),
        cv_mean_gap=metrics.auc_gap.mean(), oof_roc_auc=roc_auc_score(y, oof),
        oof_average_precision=average_precision_score(y, oof),
        C=args.c, class_weight=args.class_weight, features=X.shape[1],
        seconds=time.perf_counter()-start)])
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / 'fold_metrics.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(dict(id=train.id, is_fraud=y, fold=folds,
                      fraud_probability=oof)).to_csv(out / 'oof_predictions.csv', index=False)
    pd.DataFrame(dict(id=test.id, is_fraud=pred)).to_csv(out / 'test_predictions.csv', index=False)
    sample['is_fraud'] = sample.id.map(pd.Series(pred, index=test.id))
    sample.to_csv(out / 'submission.csv', index=False)
    print('\n========== LOGISTIC REGRESSION CV ==========', flush=True)
    print(summary.to_string(index=False))
    print(f'Saved to {out}')


if __name__ == '__main__':
    main()
