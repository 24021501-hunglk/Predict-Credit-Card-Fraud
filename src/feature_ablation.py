"""Fixed-V2 feature removal experiments; external scores are diagnostic only."""
import argparse
import pandas as pd
from xgboost_robust import (common_args, read_data, split_data, load_external,
                            make_model, metrics, sample_quick)

GROUPS = {
    'V2_all_features': [],
    'without_ai_scam': ['is_ai_generated_scam_attempt'],
    'without_cvv': ['cvv_retry_count'],
    'without_auth': ['auth_method'],
    'without_merchant_and_ip': ['is_new_merchant', 'ip_country_mismatch'],
    'without_top4': ['cvv_retry_count', 'auth_method', 'is_new_merchant', 'ip_country_mismatch'],
    'without_risk_scores': ['merchant_risk_score', 'velocity_score'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser, 'feature_ablation')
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
    rows = []
    for name, removed in GROUPS.items():
        absent = set(removed) - set(X.columns)
        if absent:
            raise ValueError(f'Missing ablation features: {absent}')
        cols = [c for c in X if c not in removed]
        model = make_model(Xt[cols], args.jobs, n_estimators=40 if args.quick else 1944).fit(Xt[cols], yt)
        for dataset, features, labels in [('train80', Xt, yt), ('holdout20', Xv, yv), ('synthetic_diagnostic', Xe, ye)]:
            row = dict(variant=name, removed=';'.join(removed), dataset=dataset,
                       features=len(cols), **metrics(labels, model.predict_proba(features[cols])[:, 1]))
            rows.append(row)
            print(f'{name} | {dataset}: AUC={row["roc_auc"]:.6f} AP={row["average_precision"]:.6f}', flush=True)
    report = pd.DataFrame(rows)
    baseline = report[report.variant == 'V2_all_features'].set_index('dataset')['roc_auc']
    report['delta_auc_vs_v2'] = report['roc_auc'] - report['dataset'].map(baseline)
    report.to_csv(out / 'ablation_metrics.csv', index=False)
    summary = report.pivot(index='variant', columns='dataset', values='roc_auc')
    summary['train_holdout_gap'] = summary['train80'] - summary['holdout20']
    summary.to_csv(out / 'ablation_summary.csv')
    print('\nABLATION SUMMARY\n', summary.to_string())
    print('Results:', out, '\nDiagnostic comparisons only; no automatic feature removal or model selection.')


if __name__ == '__main__':
    main()
