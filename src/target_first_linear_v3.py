"""TFLM V3: multi-resolution target encoding and optional original features.
Requires target_first_linear_v2.py and feature_engineering.py in src/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from target_first_linear_v2 import crossfit, SEED, ROOT

EXPERIMENTS = {
    'multi_coarse': ((24, 64, 128), False),
    'multi_fine': ((64, 128, 256), False),
    'multi_full': ((24, 64, 128, 256), False),
    'raw_fine': ((256,), True),
    'raw_multi': ((64, 128, 256), True),
}


def multi_encode(X, y, others, resolutions, alpha):
    # Only repeat columns whose keys depend on a binned numeric variable.
    # The selection uses outer training features, never validation labels.
    continuous = {c for c in X if pd.api.types.is_numeric_dtype(X[c])
                  and not pd.api.types.is_bool_dtype(X[c]) and X[c].nunique() > 30}
    blocks = [[] for _ in range(1 + len(others))]
    feature_names = []
    for i, bins in enumerate(resolutions):
        a, outputs, names = crossfit(X, y, others, bins, True, alpha)
        keep = [j for j, name in enumerate(names)
                if i == 0 or any(part in continuous for part in name.split('__'))]
        for block, values in zip(blocks, [a, *outputs]):
            block.append(values[:, keep])
        feature_names.extend(f'te_{bins}_{names[j]}' for j in keep)
        del a, outputs
    return [np.concatenate(b, axis=1) for b in blocks], feature_names


def raw_frames(X, others):
    numeric = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X if c not in numeric]
    def clean(frame):
        f = frame.copy()
        for c in numeric:
            f[c] = pd.to_numeric(f[c], errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
        for c in categorical:
            f[c] = f[c].astype('string').fillna('<MISSING>').astype(str)
        return f
    transformer = ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), categorical),
    ], sparse_threshold=1.0)
    a = transformer.fit_transform(clean(X))
    return [a, *[transformer.transform(clean(f)) for f in others]], list(transformer.get_feature_names_out())


def run(train, test, sample, out, experiment, c, alpha):
    X = train.drop(columns=['id', 'is_fraud'])
    y = train.is_fraud.to_numpy(dtype=int)
    Xt = test[X.columns]
    resolutions, use_raw = EXPERIMENTS[experiment]
    oof = np.full(len(y), np.nan)
    pred = np.zeros(len(test))
    folds = np.zeros(len(y), dtype=int)
    rows = []
    start = time.perf_counter()
    for f, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        t = time.perf_counter()
        Xtr, others = X.iloc[ti], [X.iloc[vi], Xt]
        matrices, names = multi_encode(Xtr, y[ti], others, resolutions, alpha)
        scaler = StandardScaler()
        matrices = [scaler.fit_transform(matrices[0]), *[scaler.transform(m) for m in matrices[1:]]]
        te_count = len(names)
        if use_raw:
            raw, raw_names = raw_frames(Xtr, others)
            matrices = [sparse.hstack([sparse.csr_matrix(m), sparse.csr_matrix(r)], format='csr')
                        for m, r in zip(matrices, raw)]
            names += ['raw_' + n for n in raw_names]
            del raw
        a, b, d = matrices
        model = LogisticRegression(C=c, solver='lbfgs', max_iter=1000, random_state=SEED)
        model.fit(a, y[ti])
        p = model.predict_proba(b)[:, 1]
        oof[vi] = p
        folds[vi] = f
        pred += model.predict_proba(d)[:, 1] / 5
        auc = roc_auc_score(y[vi], p)
        tr = roc_auc_score(y[ti], model.predict_proba(a)[:, 1])
        rows.append(dict(fold=f, train_auc=tr, val_auc=auc, auc_gap=tr-auc,
                         average_precision=average_precision_score(y[vi], p),
                         features=len(names), target_features=te_count,
                         raw_features=len(names)-te_count, seconds=time.perf_counter()-t))
        print(f'{experiment} FOLD {f}/5 | Features {len(names)} | Train {tr:.6f} | Val {auc:.6f} | {rows[-1]["seconds"]:.1f}s', flush=True)
        del matrices, a, b, d, model
    if not all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in (oof, pred)):
        raise ValueError('Invalid predictions')
    m = pd.DataFrame(rows)
    summary = dict(experiment=experiment, features=int(m.features.max()),
                   features_min=int(m.features.min()), bins='+'.join(map(str, resolutions)),
                   raw_features=use_raw, alpha=alpha, C=c,
                   cv_mean_auc=m.val_auc.mean(), cv_std_auc=m.val_auc.std(),
                   cv_mean_train_auc=m.train_auc.mean(), cv_mean_gap=m.auc_gap.mean(),
                   oof_roc_auc=roc_auc_score(y, oof), oof_average_precision=average_precision_score(y, oof),
                   delta_v2=m.val_auc.mean()-0.946159, seconds=time.perf_counter()-start)
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out/'fold_metrics.csv', index=False)
    pd.DataFrame([summary]).to_csv(out/'summary.csv', index=False)
    pd.DataFrame(dict(id=train.id, is_fraud=y, fold=folds, fraud_probability=oof)).to_csv(out/'oof_predictions.csv', index=False)
    pd.DataFrame(dict(id=test.id, is_fraud=pred)).to_csv(out/'test_predictions.csv', index=False)
    sub = sample.copy()
    sub['is_fraud'] = sub.id.map(pd.Series(pred, index=test.id))
    if sub.is_fraud.isna().any():
        raise ValueError('Submission ID mismatch')
    sub.to_csv(out/'submission.csv', index=False)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path)
    p.add_argument('--experiment', choices=EXPERIMENTS, default='multi_fine')
    p.add_argument('--ablation', action='store_true')
    p.add_argument('--c', type=float, default=0.1)
    p.add_argument('--alpha', type=float, default=50)
    args = p.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.c, args.alpha)):
        p.error('C and alpha must be finite and positive')
    train, test, sample = [pd.read_csv(args.root/'data'/f'{n}.csv') for n in ('train', 'test', 'sample_submission')]
    for x in (train, test, sample):
        if x.id.isna().any() or not x.id.is_unique:
            raise ValueError('Invalid IDs')
    if set(test.id) != set(sample.id) or set(train.is_fraud.unique()) != {0, 1}:
        raise ValueError('Invalid labels or sample IDs')
    out = args.output or args.root/'results/target_first_linear_v3'
    rows = []
    for e in EXPERIMENTS if args.ablation else (args.experiment,):
        rows.append(run(train, test, sample, out/e, e, args.c, args.alpha))
        table = pd.DataFrame(rows).sort_values('cv_mean_auc', ascending=False)
        table.to_csv(out/('ablation_results.csv' if args.ablation else f'{args.experiment}_results.csv'), index=False)
    print('\nABLATION RESULTS\n', table.to_string(index=False))


if __name__ == '__main__':
    main()
