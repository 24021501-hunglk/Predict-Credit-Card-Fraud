"""Audit duplicate features, label proxies, single-feature signal and shuffled labels."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.tree import DecisionTreeClassifier
from xgboost_robust import (common_args, read_data, split_data, load_external,
                            make_model, sample_quick, SEED)


def matching_rows(reference, candidate):
    rh = pd.util.hash_pandas_object(reference, index=False)
    ch = pd.util.hash_pandas_object(candidate, index=False)
    possible = candidate.loc[ch.isin(rh)]
    if possible.empty:
        return 0
    keys = reference.loc[rh.isin(ch)].drop_duplicates()
    return len(possible.merge(keys, on=list(reference.columns), how='inner'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, 'leakage_detection')
    parser.add_argument('--permutations', type=int, default=3)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error('--permutations must be >= 1')
    out = args.output / 'quick' if args.quick else args.output
    out.mkdir(parents=True, exist_ok=True)
    X, y, df = read_data(args.train)
    Xe, ye, ext = load_external(args.external, X)
    Xt, Xv, yt, yv = split_data(X, y)
    print('[1/4] Duplicate and overlap audit (full data)')
    dup = dict(train_duplicate_feature_rows=int(X.duplicated().sum()),
               external_duplicate_feature_rows=int(Xe.duplicated().sum()),
               holdout_rows_matching_train80=matching_rows(Xt, Xv),
               external_rows_matching_full_train=matching_rows(X, Xe),
               duplicate_train_ids=int(df['id'].duplicated().sum()) if 'id' in df else np.nan,
               duplicate_external_ids=int(ext['id'].duplicated().sum()) if 'id' in ext else np.nan,
               overlapping_ids=int(ext['id'].isin(df['id']).sum()) if 'id' in df and 'id' in ext else np.nan)
    pd.DataFrame([dup]).to_csv(out / 'duplicate_audit.csv', index=False)
    print(pd.Series(dup).to_string())
    print('[2/4] Exact binary label proxies (full data)')
    proxies = []
    for source, features, labels in [('train', X, y), ('external', Xe, ye)]:
        for c in features:
            if features[c].isin([0, 1]).all() and features[c].nunique() == 2:
                v = features[c].astype(int).to_numpy()
                same = float((v == labels.to_numpy()).mean())
                proxies.append(dict(dataset=source, feature=c, direct_match=same,
                    inverse_match=1-same, direct_auc=roc_auc_score(labels, v), exact_target_copy=same in (0., 1.)))
    pd.DataFrame(proxies).to_csv(out / 'binary_label_proxies.csv', index=False)
    print(pd.DataFrame(proxies).to_string(index=False))
    if args.quick:
        Xt, yt = sample_quick(Xt, yt)
        Xv, yv = sample_quick(Xv, yv, 6000)
        Xe, ye = sample_quick(Xe, ye, 6000)
    print('[3/4] Single feature models (trained on train80 only)')
    rows = []
    for c in Xt:
        a = Xt[c]
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=SEED)
            tree.fit(a.to_numpy().reshape(-1, 1), yt)
            pv = tree.predict_proba(Xv[c].to_numpy().reshape(-1, 1))[:, 1]
            pe = tree.predict_proba(Xe[c].to_numpy().reshape(-1, 1))[:, 1]
        else:
            stats = pd.DataFrame({'value': a.astype(str), 'target': yt}).groupby('value')['target'].agg(['sum','count'])
            prior = yt.mean()
            rates = (stats['sum'] + 20 * prior) / (stats['count'] + 20)
            pv = Xv[c].astype(str).map(rates).fillna(prior).to_numpy()
            pe = Xe[c].astype(str).map(rates).fillna(prior).to_numpy()
        rows.append(dict(feature=c, holdout_auc=roc_auc_score(yv, pv), external_auc=roc_auc_score(ye, pe),
                         holdout_ap=average_precision_score(yv, pv)))
    report = pd.DataFrame(rows).sort_values('holdout_auc', ascending=False)
    report.to_csv(out / 'single_feature_auc.csv', index=False)
    print(report.to_string(index=False))
    print('[4/4] Label permutation negative control')
    rng = np.random.default_rng(SEED)
    records = []
    for i in range((1 if args.quick else args.permutations) + 1):
        labels = yt if i == 0 else pd.Series(rng.permutation(yt.to_numpy()), index=yt.index)
        model = make_model(Xt, args.jobs, n_estimators=40 if args.quick else 1944).fit(Xt, labels)
        p = model.predict_proba(Xv)[:, 1]
        records.append(dict(run=i, type='true_labels' if i == 0 else 'permuted_train_labels',
                            holdout_auc=roc_auc_score(yv, p), holdout_ap=average_precision_score(yv, p)))
        print(records[-1], flush=True)
    pd.DataFrame(records).to_csv(out / 'label_permutation.csv', index=False)
    print('Results:', out)
    print('Negative controls do not rule out target proxies, temporal leakage or entity overlap.')


if __name__ == '__main__':
    main()
