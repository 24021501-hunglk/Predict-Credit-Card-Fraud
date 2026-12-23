"""TFLM V4: sequential feature, smoothing and regularization experiments.
Run from src/ alongside target_first_linear_v3.py and its dependencies.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from target_first_linear_v3 import multi_encode, raw_frames, ROOT, SEED

FEATURE_SETS = {'raw_multi': (64, 128, 256), 'raw_full': (24, 64, 128, 256)}


def tag(x):
    return format(x, 'g').replace('.', 'p')


def configurations(args):
    if args.phase == 'features':
        return [('raw_full', 'raw_full', 50., .1, 'l2', 0.)]
    if args.phase == 'alpha':
        return [(f'{args.features}_alpha_{tag(a)}', args.features, a, .1, 'l2', 0.)
                for a in (10., 25., 50., 100., 200.)]
    if args.phase == 'c':
        return [(f'{args.features}_alpha_{tag(args.alpha)}_c_{tag(c)}', args.features, args.alpha, c, 'l2', 0.)
                for c in (.001, .01, .1, 1., 10.)]
    return [(f'{args.features}_alpha_{tag(args.alpha)}_c_{tag(args.c)}_{p}_{tag(r)}',
             args.features, args.alpha, args.c, p, r)
            for p, r in [('l2', 0.), ('l1', 1.), ('elasticnet', .5)]]


def run_group(train, test, sample, out, configs, max_iter):
    # All configs in a group share feature set and alpha; reuse fold matrices.
    _, feature_set, alpha, *_ = configs[0]
    assert all(c[1:3] == (feature_set, alpha) for c in configs)
    X = train.drop(columns=['id', 'is_fraud'])
    y = train.is_fraud.to_numpy(dtype=int)
    Xt = test[X.columns]
    folds = np.zeros(len(y), dtype=int)
    state = {c[0]: dict(oof=np.full(len(y), np.nan), pred=np.zeros(len(test)), rows=[]) for c in configs}
    for f, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        started = time.perf_counter()
        Xtr, others = X.iloc[ti], [X.iloc[vi], Xt]
        mats, names = multi_encode(Xtr, y[ti], others, FEATURE_SETS[feature_set], alpha)
        scaler = StandardScaler()
        mats = [scaler.fit_transform(mats[0]), *[scaler.transform(m) for m in mats[1:]]]
        raw, raw_names = raw_frames(Xtr, others)
        a, b, d = [sparse.hstack([sparse.csr_matrix(m), sparse.csr_matrix(r)], format='csr') for m, r in zip(mats, raw)]
        nfeatures = len(names) + len(raw_names)
        del mats, raw
        feature_seconds = time.perf_counter() - started
        for name, _, _, c, penalty, ratio in configs:
            started = time.perf_counter()
            kwargs = dict(C=c, solver='lbfgs' if penalty == 'l2' else 'saga', max_iter=max_iter, random_state=SEED)
            if penalty != 'l2':
                kwargs['penalty'] = penalty
                if penalty == 'elasticnet': kwargs['l1_ratio'] = ratio
            model = LogisticRegression(**kwargs)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(a, y[ti])
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            p = model.predict_proba(b)[:, 1]
            s = state[name]
            s['oof'][vi] = p
            s['pred'] += model.predict_proba(d)[:, 1] / 5
            tr = roc_auc_score(y[ti], model.predict_proba(a)[:, 1])
            va = roc_auc_score(y[vi], p)
            s['rows'].append(dict(fold=f, train_auc=tr, val_auc=va, auc_gap=tr-va,
                average_precision=average_precision_score(y[vi], p), features=nfeatures,
                converged=converged, iterations=int(model.n_iter_.max()),
                feature_seconds=feature_seconds, model_seconds=time.perf_counter()-started))
            print(f'{name} | Fold {f}/5 | Train {tr:.6f} | Val {va:.6f} | converged={converged}', flush=True)
        folds[vi] = f
        del a, b, d
    results = []
    for name, _, _, c, penalty, ratio in configs:
        s = state[name]; oof, pred = s['oof'], s['pred']
        if not all(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in (oof, pred)):
            raise ValueError('Invalid predictions')
        m = pd.DataFrame(s['rows'])
        summary = dict(experiment=name, feature_set=feature_set, bins='+'.join(map(str, FEATURE_SETS[feature_set])),
            features=int(m.features.max()), alpha=alpha, C=c, penalty=penalty, l1_ratio=ratio,
            cv_mean_auc=m.val_auc.mean(), cv_std_auc=m.val_auc.std(), cv_mean_train_auc=m.train_auc.mean(),
            cv_mean_gap=m.auc_gap.mean(), oof_roc_auc=roc_auc_score(y,oof),
            oof_average_precision=average_precision_score(y,oof), delta_v3=m.val_auc.mean()-.947774,
            converged_folds=int(m.converged.sum()), feature_seconds=m.feature_seconds.sum(), model_seconds=m.model_seconds.sum())
        path=out/name; path.mkdir(parents=True, exist_ok=True)
        m.to_csv(path/'fold_metrics.csv', index=False)
        pd.DataFrame([summary]).to_csv(path/'summary.csv', index=False)
        pd.DataFrame(dict(id=train.id,is_fraud=y,fold=folds,fraud_probability=oof)).to_csv(path/'oof_predictions.csv',index=False)
        pd.DataFrame(dict(id=test.id,is_fraud=pred)).to_csv(path/'test_predictions.csv',index=False)
        sub=sample.copy(); sub['is_fraud']=sub.id.map(pd.Series(pred,index=test.id))
        if sub.is_fraud.isna().any(): raise ValueError('Submission ID mismatch')
        sub.to_csv(path/'submission.csv',index=False)
        results.append(summary)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path)
    p.add_argument('--phase',choices=['features','alpha','c','penalty'],default='features')
    p.add_argument('--features',choices=FEATURE_SETS,default='raw_multi')
    p.add_argument('--alpha',type=float,default=50.)
    p.add_argument('--c',type=float,default=.1)
    p.add_argument('--max-iter',type=int,default=1000)
    args=p.parse_args()
    if not all(np.isfinite(x) and x>0 for x in (args.alpha,args.c)) or args.max_iter<1: p.error('Positive finite parameters required')
    train,test,sample=[pd.read_csv(args.root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
    for x in (train,test,sample):
        if x.id.isna().any() or not x.id.is_unique: raise ValueError('Invalid IDs')
    if set(test.id)!=set(sample.id) or set(train.is_fraud.unique())!={0,1}: raise ValueError('Invalid labels or sample IDs')
    out=args.output or args.root/'results/target_first_linear_v4'; out.mkdir(parents=True,exist_ok=True)
    configs=configurations(args); groups={}
    for config in configs: groups.setdefault(config[1:3],[]).append(config)
    rows=[]
    for group in groups.values():
        rows.extend(run_group(train,test,sample,out,group,args.max_iter))
        table=pd.DataFrame(rows).sort_values('cv_mean_auc',ascending=False)
        table.to_csv(out/f'{args.phase}_results.csv',index=False)
    print('\nPHASE RESULTS\n',table.to_string(index=False))
    print('Select only converged candidates. Reused CV folds: exploratory selection, not nested CV.')

if __name__=='__main__': main()
