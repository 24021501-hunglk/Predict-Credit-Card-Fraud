"""Leakage-controlled target-first logistic models with five outer folds."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from feature_engineering import digit_keys

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
EXPERIMENTS = ('univariate', 'interactions', 'fine_bins')


def make_keys(fit, frames, bins, interactions):
    """Fit quantile boundaries on the encoding reference only."""
    outputs = [pd.DataFrame(index=x.index) for x in frames]
    for c in fit.columns:
        s = fit[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if numeric and s.nunique() > 30:
            v = pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            edges = np.unique(np.quantile(v, np.linspace(0, 1, bins+1)))[1:-1] if len(v) else []
            for x, out in zip(frames, outputs):
                a = pd.to_numeric(x[c], errors='coerce').to_numpy(dtype=float)
                out[c] = np.where(np.isfinite(a), np.searchsorted(edges, a, side='right'), -1).astype(str)
        else:
            for x, out in zip(frames, outputs):
                out[c] = x[c].astype('string').fillna('<MISSING>')
    for x, out in zip(frames, outputs):
        if 'amount_usd' in x:
            for c, v in digit_keys(x).items():
                out['digit_'+c] = v.astype('string').fillna('<MISSING>')
        if interactions:
            pairs = [('merchant_category','amount_usd'), ('merchant_category','digit_cents'),
                     ('merchant_category','digit_last_two'), ('merchant_category','time_of_day_hour'),
                     ('amount_usd','account_balance_usd'), ('amount_usd','velocity_score'),
                     ('distance_from_home_km','velocity_score'), ('merchant_risk_score','velocity_score'),
                     ('time_of_day_hour','day_of_week'), ('merchant_category','distance_from_home_km')]
            for a,b in pairs:
                if a in out and b in out:
                    out[a+'__'+b] = out[a].astype('string').str.cat(out[b].astype('string'), sep='|')
    return outputs


def encode(fit, y, frames, bins, interactions, alpha):
    keys, *others = make_keys(fit, [fit, *frames], bins, interactions)
    prior = np.clip(np.mean(y), 1e-7, 1-1e-7)
    base = np.log(prior/(1-prior))
    arrays = [np.empty((len(x),len(keys.columns)), dtype=np.float32) for x in others]
    for j,c in enumerate(keys):
        s = pd.DataFrame({'k': keys[c].to_numpy(), 'y':np.asarray(y)}).groupby('k', sort=False)['y'].agg(['sum','count'])
        p = (s['sum']+alpha*prior)/(s['count']+alpha)
        for k,a in zip(others, arrays):
            v = k[c].map(p).fillna(prior).to_numpy(dtype=float).clip(1e-7,1-1e-7)
            a[:,j] = np.log(v/(1-v))-base
    return arrays, list(keys.columns)


def crossfit(X,y,others,bins,interactions,alpha):
    train = None
    for ti,vi in StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y):
        (a,), names = encode(X.iloc[ti],y[ti],[X.iloc[vi]],bins,interactions,alpha)
        if train is None: train = np.empty((len(X),len(names)),dtype=np.float32)
        train[vi] = a
    outputs,names = encode(X,y,others,bins,interactions,alpha)
    return train,outputs,names


def run(train,test,sample,out,experiment,c,alpha):
    X = train.drop(columns=['id','is_fraud']); y = train.is_fraud.to_numpy(dtype=int)
    Xt = test[X.columns]
    bins = 64 if experiment == 'fine_bins' else 24
    interactions = experiment != 'univariate'
    oof=np.full(len(y),np.nan); pred=np.zeros(len(test)); folds=np.zeros(len(y),int); rows=[]; start=time.perf_counter()
    for f,(ti,vi) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y),1):
        t=time.perf_counter()
        a,(b,d),names=crossfit(X.iloc[ti],y[ti],[X.iloc[vi],Xt],bins,interactions,alpha)
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,solver='lbfgs',max_iter=1000,random_state=SEED))
        model.fit(a,y[ti]); p=model.predict_proba(b)[:,1]; oof[vi]=p; folds[vi]=f; pred+=model.predict_proba(d)[:,1]/5
        auc=roc_auc_score(y[vi],p); tr=roc_auc_score(y[ti],model.predict_proba(a)[:,1])
        rows.append(dict(fold=f,train_auc=tr,val_auc=auc,auc_gap=tr-auc,average_precision=average_precision_score(y[vi],p),seconds=time.perf_counter()-t))
        print(f'{experiment} FOLD {f}/5 | Train {tr:.6f} | Val {auc:.6f} | {rows[-1]["seconds"]:.1f}s',flush=True)
    if not all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in (oof,pred)): raise ValueError('Invalid predictions')
    m=pd.DataFrame(rows); summary=dict(experiment=experiment,features=len(names),bins=bins,alpha=alpha,C=c,cv_mean_auc=m.val_auc.mean(),cv_std_auc=m.val_auc.std(),cv_mean_train_auc=m.train_auc.mean(),cv_mean_gap=m.auc_gap.mean(),oof_roc_auc=roc_auc_score(y,oof),oof_average_precision=average_precision_score(y,oof),seconds=time.perf_counter()-start)
    out.mkdir(parents=True,exist_ok=True); m.to_csv(out/'fold_metrics.csv',index=False); pd.DataFrame([summary]).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(dict(id=train.id,is_fraud=y,fold=folds,fraud_probability=oof)).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame(dict(id=test.id,is_fraud=pred)).to_csv(out/'test_predictions.csv',index=False)
    sub=sample.copy(); sub['is_fraud']=sub.id.map(pd.Series(pred,index=test.id)); sub.to_csv(out/'submission.csv',index=False)
    print(pd.DataFrame([summary]).to_string(index=False),flush=True); return summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--output',type=Path); p.add_argument('--experiment',choices=EXPERIMENTS,default='univariate'); p.add_argument('--ablation',action='store_true'); p.add_argument('--c',type=float,default=0.1); p.add_argument('--alpha',type=float,default=50); args=p.parse_args()
    if not all(np.isfinite(v) and v>0 for v in (args.c,args.alpha)): p.error('C and alpha must be finite and positive')
    train,test,sample=[pd.read_csv(args.root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
    for x in (train,test,sample):
        if x.id.isna().any() or not x.id.is_unique: raise ValueError('Invalid IDs')
    if set(test.id)!=set(sample.id) or set(train.is_fraud.unique())!={0,1}: raise ValueError('Invalid labels or sample IDs')
    out=args.output or args.root/'results/target_first_linear'; rows=[]
    for e in EXPERIMENTS if args.ablation else (args.experiment,): rows.append(run(train,test,sample,out/e,e,args.c,args.alpha))
    table=pd.DataFrame(rows).sort_values('cv_mean_auc',ascending=False); table.to_csv(out/('ablation_results.csv' if args.ablation else f'{args.experiment}_results.csv'),index=False); print('\nABLATION RESULTS\n',table.to_string(index=False))

if __name__=='__main__': main()
