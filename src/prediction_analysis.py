"""Read and validate saved OOF/test predictions; compare prediction diversity."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    # Baseline
    "baseline": "xgboost_cv",

    # XGBoost V4 - Optuna
    "v4": "xgboost_v4",

    # XGBoost V5 - Individual features
    "digits": "xgboost_v5/digits",
    "target": "xgboost_v5/target",
    "frequency": "xgboost_v5/frequency",
    "temporal": "xgboost_v5/temporal",
    "financial": "xgboost_v5/financial",
    "velocity": "xgboost_v5/velocity",
    "risk": "xgboost_v5/risk",

    # XGBoost V5 - Combined features
    "digits_target": "xgboost_v5/digits_target",
    "target_frequency": "xgboost_v5/target_frequency",
    "digits_frequency": "xgboost_v5/digits_frequency",
    "digits_target_frequency": "xgboost_v5/digits_target_frequency",

    # XGBoost V6 - Expected features
    "amount": "xgboost_v6/amount",
    "expected_velocity": "xgboost_v6/velocity",
    "amount_velocity": "xgboost_v6/amount_velocity",
    
    # LightGBM
    "lgbm_baseline": "lightgbm/baseline",
    "lgbm_digits": "lightgbm/digits",
    "lgbm_target": "lightgbm/target",
    "lgbm_target_frequency": "lightgbm/target_frequency",
    
    # CatBoost - NEW
    "cat_baseline": "catboost/baseline",
    "cat_digits": "catboost/digits",
    "cat_target": "catboost/target",
    "cat_target_frequency": "catboost/target_frequency",
    
    # Logistic Regression
    "lr": "logistic_regression",
    "lr_unweighted": "logistic_regression_unweighted",
    
    # Target-first Linear Models
    "tflm_univariate": "target_first_linear/univariate",
    "tflm_interactions": "target_first_linear/interactions",
    "tflm_fine_bins": "target_first_linear/fine_bins",
    
    # Target-first Linear V2
    "tflm_bins_128": "target_first_linear_v2/bins_128",
    "tflm_bins_256": "target_first_linear_v2/bins_256",
    
    # Target-first Linear V3
    "tflm_multi_coarse": "target_first_linear_v3/multi_coarse",
    "tflm_multi_fine": "target_first_linear_v3/multi_fine",
    "tflm_multi_full": "target_first_linear_v3/multi_full",
    "tflm_raw_fine": "target_first_linear_v3/raw_fine",
    "tflm_raw_multi": "target_first_linear_v3/raw_multi",
    
    # Target-first Linear V4
    "tflm_raw_full": "target_first_linear_v4/raw_full",
    "tflm_alpha_100": "target_first_linear_v4/raw_full_alpha_100",
    "tflm_alpha_25": "target_first_linear_v4/raw_full_alpha_25",
    "tflm_c_001": "target_first_linear_v4/raw_full_alpha_100_c_0p01",
    "tflm_c_1": "target_first_linear_v4/raw_full_alpha_100_c_1",
}

def indexed(path, columns):
    df = pd.read_csv(path, usecols=['id', *columns])
    if df.id.isna().any() or not df.id.is_unique:
        raise ValueError(f'Invalid IDs: {path}')
    return df.set_index('id')

def align(df, ids, path):
    if len(df) != len(ids) or not ids.isin(df.index).all():
        raise ValueError(f'ID mismatch: {path}')
    return df.reindex(ids)

def scores(series, path):
    p = series.to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'Invalid predictions: {path}')
    return p

def load_bank(root, names):
    train = indexed(root/'data/train.csv', ['is_fraud'])
    test = indexed(root/'data/test.csv', [])
    sample = indexed(root/'data/sample_submission.csv', ['is_fraud'])
    align(sample, test.index, 'sample_submission.csv')
    y = train.is_fraud.to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Expected binary training labels')
    folds = np.zeros(len(y), dtype=int)
    for f, (_, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y), 1):
        folds[vi] = f
    oof = pd.DataFrame(index=train.index)
    pred = pd.DataFrame(index=sample.index)
    for name in names:
        path = root/'results'/MODELS[name]
        a = align(indexed(path/'oof_predictions.csv', ['is_fraud','fold','fraud_probability']), train.index, path)
        b = align(indexed(path/'test_predictions.csv', ['is_fraud']), sample.index, path)
        if not np.array_equal(a.is_fraud.to_numpy(), y) or not np.array_equal(a.fold.to_numpy(), folds):
            raise ValueError(f'Label/fold mismatch: {path}')
        oof[name] = scores(a.fraud_probability, path)
        pred[name] = scores(b.is_fraud, path)
        print(f'Loaded {name}', flush=True)
    return y, folds, oof, pred

def evaluate(y, folds, p):
    aucs = [roc_auc_score(y[folds == f], p[folds == f]) for f in range(1,6)]
    return dict(cv_mean_auc=np.mean(aucs), cv_std_auc=np.std(aucs, ddof=1),
                oof_roc_auc=roc_auc_score(y,p), oof_average_precision=average_precision_score(y,p),
                **{f'fold_{i}_auc': a for i,a in enumerate(aucs,1)})

def analyze(y, folds, oof, out):
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([dict(model=n, **evaluate(y,folds,oof[n].to_numpy())) for n in oof]).sort_values('cv_mean_auc',ascending=False)
    table.to_csv(out/'model_scores.csv',index=False)
    for method in ('pearson','spearman'):
        oof.corr(method=method).to_csv(out/f'{method}_correlation.csv')
    print('\nMODEL SCORES\n',table[['model','cv_mean_auc','oof_roc_auc','oof_average_precision']].to_string(index=False))
    return table

def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    return p

if __name__ == '__main__':
    args=arguments().parse_args()
    y,folds,oof,pred=load_bank(args.root,list(dict.fromkeys(args.models)))
    analyze(y,folds,oof,args.output or args.root/'results/ensemble')
