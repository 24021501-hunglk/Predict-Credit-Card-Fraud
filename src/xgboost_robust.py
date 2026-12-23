"""Cross-validated regularization experiments; external data is diagnostic only."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve, auc)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
SEED = 42
THRESHOLD = 0.5
BASE = dict(max_depth=2, n_estimators=1944, learning_rate=0.05,
            min_child_weight=5, gamma=0.1, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=5.0, scale_pos_weight=1.0,
            objective='binary:logistic', eval_metric='auc', tree_method='hist',
            random_state=SEED)


def read_data(path):
    df = pd.read_csv(path)
    if 'is_fraud' not in df or not df['is_fraud'].isin([0, 1]).all():
        raise ValueError(f'{path}: expected binary is_fraud labels')
    if df['is_fraud'].nunique() != 2:
        raise ValueError(f'{path}: both classes required')
    X = df.drop(columns=['id', 'is_fraud'], errors='ignore')
    if X.isna().any().any():
        raise ValueError(f'{path}: missing feature values; inspect data first')
    return X, df['is_fraud'].astype(int), df


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def load_external(path, X):
    Xe, ye, df = read_data(path)
    if set(Xe.columns) != set(X.columns):
        raise ValueError('External feature names differ from training data')
    Xe = Xe[X.columns]
    for c in X:
        if pd.api.types.is_bool_dtype(X[c]):
            if not Xe[c].isin([True, False]).all():
                raise ValueError(f'Invalid boolean values: {c}')
            Xe[c] = Xe[c].astype(bool)
        elif pd.api.types.is_numeric_dtype(X[c]):
            Xe[c] = pd.to_numeric(Xe[c], errors='raise')
        else:
            Xe[c] = Xe[c].astype(str)
    return Xe, ye, df


def preprocessor(X):
    numeric = X.select_dtypes(include='number').columns.tolist()
    boolean = X.select_dtypes(include='bool').columns.tolist()
    categorical = [c for c in X if c not in numeric and c not in boolean]
    return ColumnTransformer([
        ('numeric', 'passthrough', numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                      dtype=np.float32), categorical),
        ('boolean', 'passthrough', boolean)])


def make_model(X, jobs=4, **overrides):
    return Pipeline([('preprocessor', preprocessor(X)),
                     ('classifier', XGBClassifier(**{**BASE, 'n_jobs': jobs, **overrides}))])


def metrics(y, p, threshold=THRESHOLD):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    pred = p >= threshold
    both = np.unique(y).size == 2
    precision, recall, _ = precision_recall_curve(y, p) if both else (None, None, None)
    return dict(samples=len(y), fraud=int(y.sum()), fraud_rate=float(y.mean()),
                threshold=threshold, accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                pr_auc=auc(recall, precision) if both else np.nan,
                average_precision=average_precision_score(y, p) if both else np.nan,
                log_loss=log_loss(y, p, labels=[0, 1]),
                tp=int(((y == 1) & pred).sum()), fp=int(((y == 0) & pred).sum()),
                tn=int(((y == 0) & ~pred).sum()), fn=int(((y == 1) & ~pred).sum()))


def common_args(parser, folder):
    parser.add_argument('--train', type=Path, default=ROOT_DIR / 'data' / 'train.csv')
    parser.add_argument('--external', type=Path, default=ROOT_DIR / 'data' / 'test_synthetic.csv')
    parser.add_argument('--output', type=Path, default=ROOT_DIR / 'results' / folder)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--quick', action='store_true', help='Small smoke run only, not final results')


def sample_quick(X, y, limit=12000):
    if len(y) <= limit:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=limit, stratify=y, random_state=SEED)
    return Xs, ys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, 'xgb_robust')
    parser.add_argument('--max-rounds', type=int, default=3000)
    args = parser.parse_args()
    out = args.output / 'quick' if args.quick else args.output
    out.mkdir(parents=True, exist_ok=True)
    X, y, _ = read_data(args.train)
    Xe, ye, _ = load_external(args.external, X)
    Xt, Xv, yt, yv = split_data(X, y)
    if args.quick:
        Xt, yt = sample_quick(Xt, yt)
        Xv, yv = sample_quick(Xv, yv, 6000)
        Xe, ye = sample_quick(Xe, ye, 6000)
    cap = min(40, args.max_rounds) if args.quick else args.max_rounds
    variants = {'V2_reference': {}, 'V3_A_depth1': {'max_depth': 1},
                'V3_B_regularized': {'reg_alpha': 1., 'reg_lambda': 10.},
                'V3_C_strong_regularized': {'reg_alpha': 5., 'reg_lambda': 20., 'subsample': .7}}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    records = []
    print('CV: inner 15% for early stopping; outer fold only for scoring.')
    for fold, (it, iv) in enumerate(cv.split(Xt, yt), 1):
        Xfit, Xstop, yfit, ystop = train_test_split(Xt.iloc[it], yt.iloc[it],
            test_size=.15, stratify=yt.iloc[it], random_state=SEED)
        prep = preprocessor(Xfit)
        a, b, c = prep.fit_transform(Xfit), prep.transform(Xstop), prep.transform(Xt.iloc[iv])
        for name, overrides in variants.items():
            # Fixed original V2 is a reference, not re-tuned.
            rounds = min(BASE['n_estimators'], cap) if args.quick else BASE['n_estimators']
            params = {**BASE, 'n_jobs': args.jobs, **overrides,
                      'n_estimators': rounds if name == 'V2_reference' else cap}
            if name != 'V2_reference':
                params['early_stopping_rounds'] = 8 if args.quick else 100
            model = XGBClassifier(**params)
            model.fit(a, yfit, eval_set=[(b, ystop)], verbose=False)
            n = rounds if name == 'V2_reference' else model.best_iteration + 1
            ta = roc_auc_score(yfit, model.predict_proba(a)[:, 1])
            va = roc_auc_score(yt.iloc[iv], model.predict_proba(c)[:, 1])
            records.append(dict(variant=name, fold=fold, train_auc=ta, val_auc=va, gap=ta-va, best_rounds=n))
            print(f'Fold {fold} {name}: train={ta:.6f}, CV={va:.6f}, rounds={n}', flush=True)
    detail = pd.DataFrame(records)
    summary = detail.groupby('variant', as_index=False).agg(mean_cv_auc=('val_auc','mean'),
        std_cv_auc=('val_auc','std'), mean_gap=('gap','mean'), rounds=('best_rounds','median'))
    summary = summary.sort_values('mean_cv_auc', ascending=False)
    detail.to_csv(out / 'cv_details.csv', index=False)
    summary.to_csv(out / 'cv_summary.csv', index=False)
    chosen = summary.iloc[0]['variant']
    print('\nCV SUMMARY\n', summary.to_string(index=False), '\nChosen using CV only:', chosen)
    rows = []
    for row in summary.itertuples(index=False):
        params = {**variants[row.variant], 'n_estimators': int(row.rounds)}
        model = make_model(Xt, args.jobs, **params).fit(Xt, yt)
        for name, features, labels in [('train80', Xt, yt), ('holdout20', Xv, yv), ('synthetic_diagnostic', Xe, ye)]:
            rows.append(dict(variant=row.variant, dataset=name, **metrics(labels, model.predict_proba(features)[:, 1])))
        if row.variant == chosen:
            joblib.dump(model, out / 'selected_train80.joblib')
            (out / 'selected_params.json').write_text(json.dumps({'variant': chosen, **BASE, **params}, indent=2), encoding='utf-8')
    report = pd.DataFrame(rows)
    report.to_csv(out / 'evaluation.csv', index=False)
    print('\nEVALUATION\n', report[['variant','dataset','roc_auc','average_precision','f1']].to_string(index=False))
    print('Results:', out, '\nExternal scores were not used to choose the winner. No Kaggle submission overwritten.')


if __name__ == '__main__':
    main()
