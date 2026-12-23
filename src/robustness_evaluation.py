"""Evaluate fixed V2 across sources, subgroups, optional held-out channel groups."""
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost_robust import (ROOT_DIR, common_args, read_data, split_data, load_external,
                            make_model, metrics, sample_quick)

GROUP_FEATURES = ['channel', 'auth_method', 'merchant_category', 'device_type',
                  'is_ai_generated_scam_attempt', 'is_new_merchant', 'ip_country_mismatch']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, 'robustness_evaluation')
    parser.add_argument('--threshold-file', type=Path, default=ROOT_DIR / 'results' / 'best_threshold_xgb.json')
    parser.add_argument('--group-check', action='store_true', help='Also train 3 channel-group holdout models')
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
    rounds = 40 if args.quick else 1944
    thresholds = [0.5]
    if args.threshold_file.is_file():
        t = float(json.loads(args.threshold_file.read_text(encoding='utf-8'))['optimized_threshold'])
        if not 0 <= t <= 1:
            raise ValueError('Invalid threshold')
        if t != .5:
            thresholds.append(t)
    else:
        print('Threshold JSON not found; using 0.5 only.')
    print('Training fixed V2 on train80 only for a fair comparison across sources.')
    model = make_model(Xt, args.jobs, n_estimators=rounds).fit(Xt, yt)
    overall, groups = [], []
    for dataset, features, labels in [('train80', Xt, yt), ('holdout20', Xv, yv), ('synthetic_diagnostic', Xe, ye)]:
        p = model.predict_proba(features)[:, 1]
        for t in thresholds:
            overall.append(dict(dataset=dataset, **metrics(labels, p, t)))
            if dataset == 'train80':
                continue
            for c in GROUP_FEATURES:
                if c not in features:
                    continue
                for level in features[c].unique():
                    mask = features[c].eq(level).to_numpy()
                    m = metrics(labels.to_numpy()[mask], p[mask], t)
                    groups.append(dict(dataset=dataset, feature=c, level=str(level),
                                       small_positive_count=m['fraud'] < 30, **m))
    pd.DataFrame(overall).to_csv(out / 'source_metrics.csv', index=False)
    pd.DataFrame(groups).to_csv(out / 'subgroup_metrics.csv', index=False)
    print(pd.DataFrame(overall)[['dataset','threshold','roc_auc','average_precision','precision','recall','f1']].to_string(index=False))
    if args.group_check:
        print('\nGROUP CHECK: leave channel groups out (not a customer/time split).')
        rows = []
        g = Xt['channel']
        cv = GroupKFold(n_splits=3)
        for fold, (it, iv) in enumerate(cv.split(Xt, yt, groups=g), 1):
            if yt.iloc[it].nunique() < 2:
                raise ValueError('Group fold training requires both classes')
            m = make_model(Xt.iloc[it], args.jobs, n_estimators=rounds).fit(Xt.iloc[it], yt.iloc[it])
            row = dict(fold=fold, heldout_channels=';'.join(sorted(g.iloc[iv].astype(str).unique())),
                       **metrics(yt.iloc[iv], m.predict_proba(Xt.iloc[iv])[:, 1]))
            rows.append(row)
            print(row, flush=True)
        pd.DataFrame(rows).to_csv(out / 'channel_group_cv.csv', index=False)
    print('Results:', out)
    print('Small positive counts make subgroup metrics unstable. External labels are scenario assumptions.')


if __name__ == '__main__':
    main()
