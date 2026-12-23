"""Exploratory level-2 stacking on saved OOF predictions (NOT nested CV)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from prediction_analysis import ROOT, MODELS, load_bank, evaluate
from ensemble import rank_matrix

# Fixed shortlist from the previously observed All 24/26 greedy blend.
SHORTLIST = ['digits', 'target', 'amount', 'lgbm_baseline', 'lgbm_digits',
             'lgbm_target', 'lgbm_target_frequency', 'cat_target_frequency']
REFERENCE = dict(zip(SHORTLIST, [.1, .1, .2, .1, .1, .2, .1, .1]))
NOTE = ('Exploratory meta cross-validation on existing OOF; base training folds '
        'overlap meta validation labels; selection is not independent; NOT nested CV. '
        'Rank features are batch-relative and not calibrated probabilities.')


def make_meta(kind, jobs):
    if kind in ('lr_c1', 'lr_c01'):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0 if kind == 'lr_c1' else .1, solver='lbfgs',
            max_iter=1000, random_state=42))
    from lightgbm import LGBMClassifier
    return LGBMClassifier(objective='binary', n_estimators=200,
                          learning_rate=.03, max_depth=2, num_leaves=4,
                          min_child_samples=500, reg_lambda=5.,
                          random_state=42, n_jobs=jobs, verbosity=-1,
                          deterministic=True, force_col_wise=True)


def run(root, out, names, jobs, lr_only=False):
    y, folds, oof, test = load_bank(root, names)
    out.mkdir(parents=True, exist_ok=True)
    raw_a, raw_b = oof.to_numpy(), test.to_numpy()
    rank_a, rank_b = rank_matrix(oof, folds), rank_matrix(test)
    matrices = {'probability': (raw_a, raw_b), 'rank': (rank_a, rank_b),
                'probability_rank': (np.column_stack((raw_a, rank_a)),
                                     np.column_stack((raw_b, rank_b)))}
    rows, candidates = [], {}

    def record(name, p, t, kind):
        if not np.isfinite(p).all() or not np.isfinite(t).all():
            raise ValueError(f'Non-finite predictions: {name}')
        row = dict(experiment=name, kind=kind, **evaluate(y, folds, p))
        rows.append(row)
        candidates[name] = (p, t, kind)
        pd.DataFrame({'id': test.index, 'is_fraud': t}).to_csv(
            out / f'submission_{name}.csv', index=False)
        print(f'{name}: {row["cv_mean_auc"]:.6f}', flush=True)

    # Baselines are evaluated on the very same rows/folds.
    record('probability_equal', raw_a.mean(axis=1), raw_b.mean(axis=1), 'blend')
    record('rank_equal', rank_a.mean(axis=1), rank_b.mean(axis=1), 'blend')
    if all(n in names for n in REFERENCE):
        w = np.array([REFERENCE.get(n, 0.) for n in names])
        record('reference_rank_greedy', rank_a @ w, rank_b @ w, 'blend')

    kinds = ['lr_c1', 'lr_c01'] + ([] if lr_only else ['lgbm'])
    for feature_kind, (a, b) in matrices.items():
        for kind in kinds:
            name = f'{kind}_{feature_kind}'
            p = np.full(len(y), np.nan)
            # Meta-level fold holdout only: does not remove base-level leakage.
            for f in range(1, 6):
                tr, va = folds != f, folds == f
                model = make_meta(kind, jobs)
                model.fit(a[tr], y[tr])
                p[va] = model.predict_proba(a[va])[:, 1]
            # Refit meta-model on all saved OOF for the competition test set.
            model = make_meta(kind, jobs)
            model.fit(a, y)
            t = model.predict_proba(b)[:, 1]
            record(name, p, t, 'stack')
            if kind.startswith('lr'):
                labels = ([f'prob_{n}' for n in names] + [f'rank_{n}' for n in names]
                          if feature_kind == 'probability_rank' else
                          [f'{feature_kind}_{n}' for n in names])
                pd.DataFrame({'feature': labels,
                              'standardized_coefficient': model[-1].coef_[0]}).to_csv(
                    out / f'coefficients_{name}.csv', index=False)

    result = pd.DataFrame(rows).sort_values('cv_mean_auc', ascending=False, kind='stable')
    result['delta_reference'] = result.cv_mean_auc - .948250
    result.to_csv(out / 'stacking_comparison.csv', index=False)
    best_stack = result[result.kind == 'stack'].iloc[0].experiment
    best = result.iloc[0].experiment
    for name, suffix in ((best_stack, 'stacking'), (best, 'best')):
        p, t, _ = candidates[name]
        pd.DataFrame({'id': oof.index, 'is_fraud': y, 'fold': folds,
                      'fraud_probability': p}).to_csv(out / f'oof_{suffix}.csv', index=False)
        pd.DataFrame({'id': test.index, 'is_fraud': t}).to_csv(
            out / f'submission_{suffix}.csv', index=False)
    # Intentionally do not export a standard base-model OOF file: these meta OOF
    # predictions are not safe to treat as independent base OOF in another layer.
    (out / 'best_model.json').write_text(json.dumps(dict(
        best_overall=best, best_stack=best_stack, models=names,
        evaluation=NOTE), indent=2), encoding='utf-8')
    print('\nSTACKING COMPARISON\n' + result[['experiment', 'cv_mean_auc',
          'oof_roc_auc', 'oof_average_precision', 'delta_reference']].to_string(index=False))
    print(f'\nBest stack: {best_stack}\nBest overall: {best}\n{NOTE}\nSaved to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--models', nargs='+', choices=list(MODELS))
    group.add_argument('--all', action='store_true', help='Use all registered models')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--lr-only', action='store_true')
    args = parser.parse_args()
    names = list(dict.fromkeys(list(MODELS) if args.all else args.models or SHORTLIST))
    missing = [n for n in names if n not in MODELS]
    if missing:
        parser.error(f'Models not registered in prediction_analysis.MODELS: {missing}')
    run(args.root, args.output or args.root / 'results/stacking', names, args.jobs, args.lr_only)


if __name__ == '__main__':
    main()
