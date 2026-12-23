"""Nested stacking; run alongside the existing model scripts in src/."""
import argparse
import hashlib
import json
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODELS = ('xgb_digits', 'lgbm_digits', 'tflm_v3', 'tflm_v4')


def base_predict(name, x, y, others):
    if name in ('xgb_digits', 'lgbm_digits'):
        from feature_engineering import engineer_fold
        a, b = engineer_fold(x, y, others, ['digits'], seed=SEED)
        if name == 'xgb_digits':
            from xgboost_v5 import build_model
            model = build_model(x, a)
        else:
            from lightgbm_model import build_model, prepare_frames
            a, b, _ = prepare_frames(a, b)
            model = build_model()
    else:
        from target_first_linear_v3 import multi_encode, raw_frames
        bins, alpha = ((64, 128, 256), 50) if name == 'tflm_v3' else ((24, 64, 128, 256), 100)
        mats, _ = multi_encode(x, y, others, bins, alpha)
        scaler = StandardScaler()
        mats = [scaler.fit_transform(mats[0]), *[scaler.transform(m) for m in mats[1:]]]
        raw, _ = raw_frames(x, others)
        a, *b = [sparse.hstack([sparse.csr_matrix(m), sparse.csr_matrix(r)], format='csr') for m, r in zip(mats, raw)]
        del mats, raw
        model = LogisticRegression(C=.1, solver='lbfgs', max_iter=1000, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(a, y)
    return [model.predict_proba(m)[:, 1] for m in b]


def check(p, n):
    if p.shape != (n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid predictions')


def rank(a):
    return pd.DataFrame(a).rank(method='average', pct=True).to_numpy()


def logit(a):
    a = np.clip(a, 1e-7, 1-1e-7)
    return np.log(a / (1-a))


def greedy(y, folds, a):
    def score(p):
        return np.mean([roc_auc_score(y[folds == f], p[folds == f]) for f in np.unique(folds)])
    start = np.argmax([score(a[:, j]) for j in range(a.shape[1])])
    counts = np.eye(a.shape[1])[start]; total = a[:, start].copy()
    best = score(total)
    for _ in range(10):
        scores = [score((total + a[:, j]) / (counts.sum()+1)) for j in range(a.shape[1])]
        j = int(np.argmax(scores))
        if scores[j] <= best + 1e-9:
            break
        counts[j] += 1; total += a[:, j]; best = scores[j]
    return counts / counts.sum()


def meta_predictions(y, folds, a, outer, test, names):
    # Use the same transform on each inner held-out batch and each prediction batch.
    r = np.empty_like(a)
    for f in np.unique(folds):
        r[folds == f] = rank(a[folds == f])
    w = greedy(y, folds, r)
    models = {}
    for key, transform, features in [('stack_probability', lambda x: x, a), ('stack_logit', logit, logit(a))]:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, solver='lbfgs', max_iter=1000, random_state=SEED))
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            m.fit(features, y)
        models[key] = (m, transform)
    def predict(batch):
        rr = rank(batch)
        result = {'probability_equal': batch.mean(axis=1), 'rank_equal': rr.mean(axis=1), 'rank_greedy': rr @ w}
        if 'lgbm_digits' in names and 'tflm_v4' in names:
            result['rank_v4_pair'] = rr[:, [names.index('lgbm_digits'), names.index('tflm_v4')]].mean(axis=1)
        for j, name in enumerate(names):
            result['single_'+name] = batch[:, j]
        for key, (m, transform) in models.items():
            result[key] = m.predict_proba(transform(batch))[:, 1]
        return result
    def average(batches):
        results = [predict(b) for b in batches]
        return {key: np.mean([p[key] for p in results], axis=0) for key in results[0]}
    return average(outer), average(test), dict(zip(names, w.tolist()))


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def fingerprint(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--inner-folds', type=int, choices=[3, 5], default=3)
    parser.add_argument('--max-outer-folds', type=int, choices=range(1,6), default=5)
    args = parser.parse_args()
    names = list(dict.fromkeys(args.models)); k = args.inner_folds
    out = args.output or args.root/'results/honest_stack'; out.mkdir(parents=True, exist_ok=True)
    paths = [args.root/'data'/f'{n}.csv' for n in ('train','test','sample_submission')]
    train, test, sample = [pd.read_csv(p) for p in paths]
    for df in (train,test,sample):
        if df.id.isna().any() or not df.id.is_unique:
            raise ValueError('Invalid IDs')
    if set(train.is_fraud.unique()) != {0,1} or set(test.id) != set(sample.id):
        raise ValueError('Invalid labels or test IDs')
    x = train.drop(columns=['id','is_fraud']); y = train.is_fraud.to_numpy(dtype=int); xt = test[x.columns]
    # Protect resume against data/config/source changes. Do not hash output files.
    sources = sorted(Path(__file__).resolve().parent.glob('*.py'))
    signature = dict(models=names, inner_folds=k, outer_folds=5, seed=SEED, fingerprint=fingerprint(paths+sources))
    manifest = out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError('Checkpoint configuration changed; use a new --output directory')
    else:
        if list(out.glob('base_*.npz')):
            raise ValueError('Checkpoints without manifest')
        manifest.write_text(json.dumps(signature, indent=2))
    oof = {}; test_parts = {}; rows = []; weights = []; fold_ids = np.zeros(len(y), int)
    for f, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x,y),1):
        if f > args.max_outer_folds: break
        print(f'\nOUTER {f}/5', flush=True)
        a = np.full((len(ti),len(names)), np.nan)
        outer = np.empty((k,len(vi),len(names))); tests = np.empty((k,len(xt),len(names)))
        inner_ids = np.zeros(len(ti),int)
        for g,(ii,jj) in enumerate(StratifiedKFold(k,shuffle=True,random_state=SEED).split(x.iloc[ti],y[ti]),1):
            inner_ids[jj] = g
            fit, hold = ti[ii], ti[jj]
            for j,name in enumerate(names):
                path = out/f'base_{f}_{g}_{name}.npz'; started = time.perf_counter()
                if path.exists():
                    with np.load(path, allow_pickle=False) as cache:
                        p,q,t = [cache[key] for key in ('inner','outer','test')]
                    action = 'loaded'
                else:
                    print(f'Outer {f}/5 | Inner {g}/{k} | {name} | training...', flush=True)
                    p,q,t = base_predict(name,x.iloc[fit],y[fit],[x.iloc[hold],x.iloc[vi],xt])
                    for values,n in zip((p,q,t),(len(hold),len(vi),len(xt))): check(values,n)
                    atomic_npz(path,inner=p,outer=q,test=t)
                    action = 'saved'
                for values,n in zip((p,q,t),(len(hold),len(vi),len(xt))): check(values,n)
                a[jj,j]=p; outer[g-1,:,j]=q; tests[g-1,:,j]=t
                print(f'Outer {f}/5 | Inner {g}/{k} | {name} | {action} | {time.perf_counter()-started:.1f}s',flush=True)
        if not np.isfinite(a).all() or not inner_ids.all(): raise ValueError('Incomplete inner OOF')
        vp,tp,w = meta_predictions(y[ti],inner_ids,a,outer,tests,names)
        weights.append(dict(fold=f,weights=w)); fold_ids[vi]=f
        for name,p in vp.items():
            check(p,len(vi)); check(tp[name],len(xt))
            oof.setdefault(name,np.full(len(y),np.nan))[vi]=p
            test_parts.setdefault(name,[]).append(tp[name])
            auc=roc_auc_score(y[vi],p)
            rows.append(dict(fold=f,experiment=name,roc_auc=auc,average_precision=average_precision_score(y[vi],p)))
            print(f'Outer {f} | {name} | AUC {auc:.6f}',flush=True)
        pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False)
        (out/'inner_weights.json').write_text(json.dumps(weights,indent=2))
    complete=fold_ids>0; table=[]
    for name,p in oof.items():
        scores=pd.DataFrame(rows).query('experiment == @name').roc_auc
        table.append(dict(experiment=name,completed_folds=len(scores),cv_mean_auc=scores.mean(),cv_std_auc=scores.std(),oof_roc_auc=roc_auc_score(y[complete],p[complete]),oof_average_precision=average_precision_score(y[complete],p[complete])))
        if complete.all():
            pd.DataFrame(dict(id=train.id,is_fraud=y,fold=fold_ids,fraud_probability=p)).to_csv(out/f'oof_{name}.csv',index=False)
            pred=np.mean(test_parts[name],axis=0)
            sub=sample.copy(); sub['is_fraud']=sub.id.map(pd.Series(pred,index=test.id))
            sub.to_csv(out/f'submission_{name}.csv',index=False)
    result=pd.DataFrame(table).sort_values('cv_mean_auc',ascending=False)
    result.to_csv(out/'nested_comparison.csv',index=False)
    print('\nNESTED CV COMPARISON\n',result.to_string(index=False))
    if not complete.all(): print('Partial run; no final submissions. Resume with --max-outer-folds 5.')
    print('Outer estimates conditional on previously selected base configurations. Choosing the best reported method reuses outer scores.')

if __name__=='__main__': main()
