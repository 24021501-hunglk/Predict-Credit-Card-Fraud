"""Exploratory OOF blending, not nested CV or an unbiased stack evaluation."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prediction_analysis import arguments, load_bank, analyze, evaluate


def rank_matrix(df, folds=None):
    if folds is None:
        return df.rank(method='average',pct=True).to_numpy()
    result=np.empty(df.shape)
    for f in np.unique(folds):
        mask=folds==f
        result[mask]=df.loc[mask].rank(method='average',pct=True).to_numpy()
    return result


def greedy(y, folds, matrix, start, steps):
    # Repeated selection allows larger weights on useful models.
    counts=np.zeros(matrix.shape[1]); counts[start]=1
    total=matrix[:,start].copy()
    def score(p):
        return np.mean([roc_auc_score(y[folds==f],p[folds==f]) for f in range(1,6)])
    best=score(total)
    for _ in range(steps):
        trial=[score((total+matrix[:,j])/(counts.sum()+1)) for j in range(matrix.shape[1])]
        j=int(np.argmax(trial))
        if trial[j] <= best+1e-9:
            break
        counts[j]+=1; total+=matrix[:,j]; best=trial[j]
    return counts/counts.sum()


def main():
    parser=arguments()
    parser.add_argument('--greedy-steps',type=int,default=10)
    args=parser.parse_args()
    if args.greedy_steps<0: parser.error('--greedy-steps must be nonnegative')
    out=args.output or args.root/'results/ensemble'
    y,folds,oof,test=load_bank(args.root,list(dict.fromkeys(args.models)))
    table=analyze(y,folds,oof,out)
    names=list(oof.columns); m=len(names)
    start=names.index(table.iloc[0].model)
    anchor=np.eye(m)[start]; equal=np.ones(m)/m
    matrices={'probability':(oof.to_numpy(),test.to_numpy()),'rank':(rank_matrix(oof,folds),rank_matrix(test))}
    rows=[]; candidates={}
    def record(name,kind,w):
        a,b=matrices[kind]; p=a@w; t=b@w
        rows.append(dict(experiment=name,method=kind,models=int(np.count_nonzero(w)),**evaluate(y,folds,p)))
        candidates[name]=(w,p,t,kind)
        print(f'{name}: {rows[-1]["cv_mean_auc"]:.6f}',flush=True)
    for j,n in enumerate(names):
        record('single_'+n,'probability',np.eye(m)[j])
    for kind,(a,b) in matrices.items():
        record(kind+'_equal',kind,equal)
        record(kind+'_anchor_50',kind,(anchor+equal)/2)
        record(kind+'_greedy',kind,greedy(y,folds,a,start,args.greedy_steps))
    result=pd.DataFrame(rows).sort_values('cv_mean_auc',ascending=False,kind='stable')
    result['delta_v5_digits']=result.cv_mean_auc-0.947844
    result.to_csv(out/'ensemble_comparison.csv',index=False)
    for name,(w,p,t,kind) in candidates.items():
        pd.DataFrame({'id':test.index,'is_fraud':t}).to_csv(out/f'submission_{name}.csv',index=False)
    best=result.iloc[0].experiment; w,p,t,kind=candidates[best]
    pd.DataFrame({'id':oof.index,'is_fraud':y,'fold':folds,'fraud_probability':p}).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame({'id':test.index,'is_fraud':t}).to_csv(out/'submission_ensemble.csv',index=False)
    with (out/'best_weights.json').open('w',encoding='utf-8') as f:
        json.dump({'experiment':best,'method':kind,'weights':dict(zip(names,map(float,w))), 'evaluation':'exploratory OOF; selection and evaluation reuse labels; not nested CV'},f,indent=2)
    print('\nENSEMBLE COMPARISON\n',result[['experiment','cv_mean_auc','oof_roc_auc','oof_average_precision','delta_v5_digits']].to_string(index=False))
    print(f'\nBest exploratory candidate: {best}\nSaved to {out}')

if __name__=='__main__': main()
