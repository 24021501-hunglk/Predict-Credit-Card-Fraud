"""CatBoost with fold-local features and native categorical handling."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from feature_engineering import GROUPS, engineer_fold

ROOT = Path(__file__).resolve().parents[1]
TARGET, ID = 'is_fraud', 'id'
SEED, FOLDS = 42, 5
BASELINE = 0.948232  # XGBoost + LightGBM exploratory CV reference
XGB_SINGLE = 0.947844


def metrics(y, p):
    pred = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                tn=tn, fp=fp, fn=fn, tp=tp)


def prepare_frames(train, others):
    """Keep categorical values as strings; numeric missing values as NaN."""
    frames = [train.copy(), *[x.copy() for x in others]]
    names = list(train.columns)
    cats = []
    for i, c in enumerate(names):
        if pd.api.types.is_bool_dtype(train[c].dtype) or not pd.api.types.is_numeric_dtype(train[c].dtype):
            cats.append(i)
            for frame in frames:
                # Prefix observed values to distinguish them from missing values.
                frame[c] = frame[c].astype('string').radd('v:').fillna('missing:').astype(object)
        else:
            for frame in frames:
                frame[c] = pd.to_numeric(frame[c], errors='coerce').replace([np.inf, -np.inf], np.nan).astype('float32')
    for frame in frames:
        frame.columns = [f'f{i}' for i in range(len(names))]
    return frames[0], frames[1:], names, cats


def build_model(n_estimators=1500, n_jobs=4):
    return CatBoostClassifier(
        loss_function='Logloss', eval_metric='AUC', iterations=n_estimators,
        learning_rate=0.05, depth=4, l2_leaf_reg=5.0,
        random_seed=SEED, thread_count=n_jobs, task_type='CPU',
        boosting_type='Plain', bootstrap_type='Bernoulli', subsample=0.85,
        rsm=0.85, one_hot_max_size=2, max_ctr_complexity=2,
        verbose=False, allow_writing_files=False,
    )


def run(name, groups, train, test, sample, external, root, n_estimators=1500, n_jobs=4):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    X = train.drop(columns=[ID, TARGET]); y = train[TARGET].astype(int)
    Xt = test[X.columns]; Xe = None if external is None else external[X.columns]
    oof = np.full(len(X), np.nan); fold_ids = np.zeros(len(X), dtype=int)
    test_p = np.zeros(len(Xt)); ext_p = None if Xe is None else np.zeros(len(Xe))
    rows, importance = [], []
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (ti, vi) in enumerate(cv.split(X, y), 1):
        print(f'\n[{name}] FOLD {fold}/{FOLDS}', flush=True)
        tr, va = X.iloc[ti], X.iloc[vi]
        others = [va, Xt] + ([] if Xe is None else [Xe])
        tr_fe, transformed = engineer_fold(tr, y.iloc[ti], others, groups, seed=SEED)
        tr_fe, transformed, names, cats = prepare_frames(tr_fe, transformed)
        model = build_model(n_estimators, n_jobs)
        print(f'Features: {tr_fe.shape[1]} | Training...', flush=True)
        model.fit(tr_fe, y.iloc[ti], cat_features=cats)
        p = model.predict_proba(transformed[0])[:, 1]
        oof[vi] = p; fold_ids[vi] = fold
        test_p += model.predict_proba(transformed[1])[:, 1] / FOLDS
        if Xe is not None:
            ext_p += model.predict_proba(transformed[2])[:, 1] / FOLDS
        train_auc = roc_auc_score(y.iloc[ti], model.predict_proba(tr_fe)[:, 1])
        m = metrics(y.iloc[vi], p)
        rows.append(dict(fold=fold, train_auc=train_auc, auc_gap=train_auc-m['roc_auc'], **m))
        print(f"Train AUC: {train_auc:.6f} | Val AUC: {m['roc_auc']:.6f} | AP: {m['average_precision']:.6f}", flush=True)
        try:
            scores = model.feature_importances_
            scores = scores / scores.sum() if scores.sum() else scores
            importance.append(pd.DataFrame({'fold': fold, 'feature': names, 'importance': scores}))
        except (AttributeError, ValueError, NotImplementedError) as exc:
            print(f'Feature importance unavailable: {exc}')
    if not np.isfinite(oof).all() or (fold_ids == 0).any():
        raise RuntimeError('Incomplete OOF')
    folds = pd.DataFrame(rows)
    folds.to_csv(out/'fold_metrics.csv', index=False)
    pd.DataFrame({ID: train[ID], TARGET: y, 'fold': fold_ids, 'fraud_probability': oof}).to_csv(out/'oof_predictions.csv', index=False)
    pred = pd.DataFrame({ID: test[ID], TARGET: test_p})
    pred.to_csv(out/'test_predictions.csv', index=False)
    if not np.isfinite(test_p).all() or ((test_p < 0) | (test_p > 1)).any():
        raise ValueError('Invalid test probabilities')
    submission = sample.copy()
    if not test[ID].is_unique or not sample[ID].is_unique or set(test[ID]) != set(sample[ID]):
        raise ValueError('Submission IDs do not match test IDs')
    submission[TARGET] = submission[ID].map(pred.set_index(ID)[TARGET])
    submission.to_csv(out/'submission.csv', index=False)
    summary = dict(experiment=name, groups=','.join(groups), features=tr_fe.shape[1],
                   cv_mean_auc=folds.roc_auc.mean(), cv_std_auc=folds.roc_auc.std(),
                   mean_train_auc=folds.train_auc.mean(), mean_auc_gap=folds.auc_gap.mean())
    summary['delta_baseline'] = summary['cv_mean_auc'] - BASELINE
    summary['delta_xgb_single'] = summary['cv_mean_auc'] - XGB_SINGLE
    summary['n_estimators'] = n_estimators
    summary.update({f'oof_{k}': v for k,v in metrics(y, oof).items()})
    if external is not None:
        ext = pd.DataFrame({'fraud_probability': ext_p})
        if ID in external: ext[ID] = external[ID]
        if TARGET in external:
            ext[TARGET] = external[TARGET]
            summary.update({f'external_{k}': v for k,v in metrics(external[TARGET], ext_p).items()})
        ext.to_csv(out/'external_predictions.csv', index=False)
    if importance:
        imp = pd.concat(importance, ignore_index=True)
        imp.to_csv(out/'feature_importance_by_fold.csv', index=False)
        # A feature absent from a fold is assigned zero importance in that fold.
        imp.pivot_table(index='feature', columns='fold', values='importance', fill_value=0).reindex(columns=range(1,FOLDS+1), fill_value=0).mean(axis=1).sort_values(ascending=False).rename('importance').to_csv(out/'feature_importance.csv')
    pd.DataFrame([summary]).to_csv(out/'summary.csv', index=False)
    print(pd.Series(summary).to_string())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--groups', nargs='+', choices=GROUPS)
    parser.add_argument('--ablation', action='store_true')
    parser.add_argument('--name', default=None)
    parser.add_argument('--external', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'catboost')
    parser.add_argument('--n-estimators', type=int, default=1500)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.n_estimators < 1 or args.jobs < 1: parser.error('Positive --n-estimators and --jobs required')
    if args.ablation and (args.groups or args.name): parser.error('--ablation cannot be combined with --groups or --name')
    train = pd.read_csv(ROOT/'data'/'train.csv'); test = pd.read_csv(ROOT/'data'/'test.csv')
    sample = pd.read_csv(ROOT/'data'/'sample_submission.csv')
    external = pd.read_csv(args.external) if args.external else None
    if set(train[TARGET].unique()) != {0,1} or not train[ID].is_unique:
        raise ValueError('Invalid training labels or IDs')
    groups = list(dict.fromkeys(args.groups or []))
    jobs = [('baseline', []), ('digits', ['digits']), ('target', ['target']), ('target_frequency', ['target', 'frequency'])] if args.ablation else [(args.name or ('_'.join(groups) if groups else 'baseline'), groups)]
    for name, selected in jobs:
        run(name, selected, train, test, sample, external, args.output, args.n_estimators, args.jobs)
        summaries = [pd.read_csv(p) for p in args.output.glob('*/summary.csv')]
        combined = pd.concat(summaries, ignore_index=True).sort_values('cv_mean_auc', ascending=False)
        combined.to_csv(args.output/'ablation_results.csv', index=False)
        print('\n========== ABLATION RESULTS ==========')
        print(combined[['experiment','features','cv_mean_auc','delta_baseline','oof_average_precision']].to_string(index=False))


if __name__ == '__main__':
    main()
