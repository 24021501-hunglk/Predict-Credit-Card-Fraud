"""Fold-local statistical features; supervised mappings are cross-fitted."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from feature_engineering import digit_keys, engineer_fold

GROUPS = ('group_stats', 'conditional', 'interactions')


def keys(x):
    d = digit_keys(x)
    k = pd.DataFrame(index=x.index)
    k['merchant'] = x['merchant_category'].astype('string')
    k['hour'] = (pd.to_numeric(x['time_of_day_hour']) // 4).astype('string')
    k['day'] = x['day_of_week'].astype('string')
    for col, step in [('amount_usd', 1), ('distance_from_home_km', 1), ('account_balance_usd', 1)]:
        k[col] = np.floor(np.log1p(pd.to_numeric(x[col]).abs()) / step).astype('string')
    k['cents'] = d['cents'].astype('string')
    k['last_two'] = d['last_two'].astype('string')
    k = k.fillna('<MISSING>')
    for a, b in [('merchant','hour'), ('merchant','amount_usd'), ('merchant','cents'), ('merchant','last_two'), ('hour','day'), ('amount_usd','account_balance_usd'), ('merchant','distance_from_home_km')]:
        k[a+'__'+b] = k[a].str.cat(k[b], sep='|')
    return k


def add_stats(train, outputs, raw, others, k, ko):
    for group in ('merchant', 'hour', 'merchant__hour'):
        for col in ('amount_usd','velocity_score','distance_from_home_km'):
            v = np.log1p(pd.to_numeric(raw[col]).clip(lower=0))
            s = pd.DataFrame({'k':k[group], 'v':v}).groupby('k')['v'].agg(['mean','std','count'])
            prior = v.mean()
            mean = (s['mean']*s['count']+30*prior)/(s['count']+30)
            std = s['std'].where(s['count']>=20, v.std()).fillna(v.std())
            for frame, x, kk in zip([train,*outputs],[raw,*others],[k,*ko]):
                m = kk[group].map(mean).fillna(prior)
                sd = kk[group].map(std).fillna(v.std()).clip(lower=0.01)
                val = np.log1p(pd.to_numeric(x[col]).clip(lower=0))
                prefix = f'v7_{group}_{col}'
                frame[prefix+'_mean'] = m.astype('float32')
                frame[prefix+'_z'] = ((val-m)/sd).astype('float32')


def conditional(k, y, others, seed):
    names = [c for c in k if '__' in c]
    def fit_apply(fit, yy, hold):
        prior = float(np.mean(yy))
        base = np.clip(prior, 1e-7, 1-1e-7)
        out = pd.DataFrame(index=hold.index)
        for c in names:
            s = pd.DataFrame({'k':fit[c].to_numpy(), 'y':yy}).groupby('k')['y'].agg(['sum','count'])
            p = hold[c].map((s['sum']+50*prior)/(s['count']+50)).fillna(prior).clip(1e-7,1-1e-7)
            out['v7_logodds_'+c] = (np.log(p/(1-p))-np.log(base/(1-base))).astype('float32')
        return out
    y = np.asarray(y)
    out = np.empty((len(k),len(names)), dtype='float32')
    for ti,vi in StratifiedKFold(5,shuffle=True,random_state=seed).split(k,y):
        out[vi] = fit_apply(k.iloc[ti],y[ti],k.iloc[vi]).to_numpy()
    return pd.DataFrame(out,index=k.index,columns=['v7_logodds_'+c for c in names]), [fit_apply(k,y,h) for h in others]


def engineer_v7(raw, y, others, groups, seed=42):
    train, outputs = engineer_fold(raw,y,others,['digits'],seed=seed)
    if set(groups)&{'group_stats','conditional'}:
        k, ko = keys(raw), [keys(x) for x in others]
        if 'group_stats' in groups:
            add_stats(train,outputs,raw,others,k,ko)
        if 'conditional' in groups:
            te, te_o = conditional(k,y,ko,seed)
            train = pd.concat([train,te],axis=1)
            outputs = [pd.concat([x,t],axis=1) for x,t in zip(outputs,te_o)]
            for c in [c for c in k if '__' in c]:
                counts = k[c].value_counts(normalize=True)
                for x,kk in zip([train,*outputs],[k,*ko]):
                    x['v7_freq_'+c] = kk[c].map(counts).fillna(0).astype('float32')
    if 'interactions' in groups:
        for x in [train,*outputs]:
            def n(c): return pd.to_numeric(x[c],errors='coerce').astype(float)
            a = n('amount_usd'); b = n('account_balance_usd'); v = n('velocity_score'); r = n('merchant_risk_score'); d = n('distance_from_home_km')
            x['v7_amount_balance'] = a/b.abs().clip(lower=1)
            x['v7_velocity_risk'] = v*r
            x['v7_distance_risk'] = np.log1p(d.clip(lower=0))*r
            x['v7_amount_risk'] = np.log1p(a.clip(lower=0))*r
            x['v7_velocity_per_txn'] = v/(n('txn_count_last_24h').clip(lower=0)+1)
            x['v7_dispute_risk'] = n('prior_disputes')*r
    for x in [train,*outputs]:
        for c in x.columns.difference(raw.columns):
            x[c] = x[c].replace([np.inf,-np.inf],np.nan).astype('float32')
    return train,outputs
