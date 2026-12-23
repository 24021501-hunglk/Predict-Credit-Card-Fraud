"""Blend two saved ensembles; exploratory OOF comparison, not nested CV."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from prediction_analysis import indexed, align, scores, evaluate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--old', type=Path, default=Path('results/ensemble_all24'))
    parser.add_argument('--new', type=Path, default=Path('results/ensemble_all29'))
    parser.add_argument('--output', type=Path, default=Path('results/conservative_blending'))
    parser.add_argument('--alphas', nargs='+', type=float, default=[0, .1, .25, .5, .75, 1])
    args = parser.parse_args()
    if any(not np.isfinite(a) or not 0 <= a <= 1 for a in args.alphas):
        parser.error('alphas must be between 0 and 1')
    root = args.root
    out = root / args.output
    train = indexed(root/'data/train.csv', ['is_fraud'])
    test = indexed(root/'data/test.csv', [])
    sample = indexed(root/'data/sample_submission.csv', ['is_fraud'])
    align(sample, test.index, 'sample_submission.csv')
    y = train.is_fraud.to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Expected binary labels')
    folds = np.zeros(len(y), dtype=int)
    for f, (_, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y), 1):
        folds[vi] = f

    def load(path):
        path = root / path
        meta = json.loads((path/'best_weights.json').read_text(encoding='utf-8'))
        if meta['method'] != 'rank':
            raise ValueError(f'Expected rank ensemble: {path}')
        a = align(indexed(path/'oof_predictions.csv', ['is_fraud','fold','fraud_probability']), train.index, path)
        b = align(indexed(path/'submission_ensemble.csv', ['is_fraud']), sample.index, path)
        if not np.array_equal(a.is_fraud.to_numpy(), y) or not np.array_equal(a.fold.to_numpy(), folds):
            raise ValueError(f'Label/fold mismatch: {path}')
        w = {k: float(v) for k,v in meta['weights'].items()}
        if not all(np.isfinite(v) and v >= 0 for v in w.values()) or not np.isclose(sum(w.values()),1):
            raise ValueError(f'Invalid weights: {path}')
        return scores(a.fraud_probability,path), scores(b.is_fraud,path), w

    p0,t0,w0 = load(args.old)
    p1,t1,w1 = load(args.new)
    out.mkdir(parents=True, exist_ok=True)
    reference = evaluate(y,folds,p0)
    rows = []
    for i,a in enumerate(sorted(set([0.,1.,*args.alphas]))):
        name = f'blend_{a*100:.10g}'.replace('.','p')
        p = (1-a)*p0 + a*p1
        t = (1-a)*t0 + a*t1
        metrics = evaluate(y,folds,p)
        rows.append(dict(experiment=name,alpha=a,old_weight=1-a,new_weight=a,**metrics,
                         delta_old=metrics['cv_mean_auc']-reference['cv_mean_auc']))
        pd.DataFrame({'id':sample.index,'is_fraud':t}).to_csv(out/f'submission_{name}.csv',index=False)
    table = pd.DataFrame(rows).sort_values('cv_mean_auc',ascending=False,kind='stable')
    table.to_csv(out/'blending_comparison.csv',index=False)
    best = table.iloc[0]
    a = float(best.alpha)
    p = (1-a)*p0+a*p1
    t = (1-a)*t0+a*t1
    weights = {k:(1-a)*w0.get(k,0)+a*w1.get(k,0) for k in sorted(w0.keys()|w1.keys())}
    pd.DataFrame({'id':train.index,'is_fraud':y,'fold':folds,'fraud_probability':p}).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame({'id':sample.index,'is_fraud':t}).to_csv(out/'submission_ensemble.csv',index=False)
    (out/'best_weights.json').write_text(json.dumps(dict(experiment=str(best.experiment),method='rank',alpha=a,weights=weights,evaluation='exploratory OOF; reused labels; not nested CV'),indent=2),encoding='utf-8')
    print('\nCONSERVATIVE BLENDING COMPARISON')
    print(table[['experiment','alpha','cv_mean_auc','cv_std_auc','oof_roc_auc','oof_average_precision','delta_old']].to_string(index=False,float_format=lambda x:f'{x:.8f}'))
    print(f'\nBest exploratory candidate: {best.experiment}\nSaved to {out}')
    print('OOF selection is not independent validation. Rank scores are not calibrated probabilities.')

if __name__ == '__main__':
    main()
