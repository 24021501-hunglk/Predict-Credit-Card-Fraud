"""Fold-local, cross-fitted expected-value features for XGBoost V6."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from feature_engineering import row_features

GROUPS = ('amount', 'velocity')
# Conservative context: exclude amount, velocity, balance and potential
# direct velocity proxies. Audit these columns against the data dictionary.
CONTEXT = ('merchant_category', 'card_age_months', 'customer_age',
           'distance_from_home_km', 'time_of_day_hour', 'day_of_week')
TARGETS = {'amount': 'amount_usd', 'velocity': 'velocity_score'}


def context(x):
    cols = [c for c in CONTEXT if c in x.columns]
    if not cols:
        raise ValueError('No regression context columns available')
    out = x[cols].copy()
    for c in cols:
        if c == 'merchant_category':
            out[c] = out[c].astype('string').fillna('<MISSING>').astype(object)
        else:
            out[c] = pd.to_numeric(out[c], errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    return out


def signed_log(a):
    return np.sign(a) * np.log1p(np.abs(a))


def make_regressor(x, seed):
    cats = [c for c in x if c == 'merchant_category']
    nums = [c for c in x if c not in cats]
    processor = ColumnTransformer([
        ('num', 'passthrough', nums),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cats),
    ])
    model = XGBRegressor(objective='reg:squarederror', tree_method='hist',
                         n_estimators=200, max_depth=3, learning_rate=0.08,
                         min_child_weight=10, subsample=0.85,
                         colsample_bytree=0.9, reg_lambda=5,
                         n_jobs=4, random_state=seed, verbosity=0)
    return Pipeline([('preprocessor', processor), ('regressor', model)])


def actual(x, column):
    return pd.to_numeric(x[column], errors='coerce').to_numpy(dtype=float, na_value=np.nan)


def fit_predict(x, z, outputs, seed):
    valid = np.isfinite(z)
    if valid.sum() < 2:
        raise ValueError('Insufficient finite regression targets')
    reg = make_regressor(x, seed)
    reg.fit(x.iloc[np.flatnonzero(valid)], z[valid])
    return [reg.predict(o).astype(float) for o in outputs]


def add_features(frame, raw, group, prediction):
    a = actual(raw, TARGETS[group])
    # Signed inverse supports unexpected negative values without log errors.
    p = np.sign(prediction) * np.expm1(np.abs(prediction))
    if group == 'amount':
        p = np.maximum(p, 0)
    residual = a - p
    values = {f'expected_{group}': p, f'{group}_residual': residual,
              f'{group}_abs_residual': np.abs(residual),
              f'{group}_expected_ratio': a / (np.abs(p) + 1),
              f'{group}_log_residual': signed_log(a) - signed_log(p)}
    for name, value in values.items():
        frame['fe_' + name] = np.where(np.isfinite(value), value, np.nan).astype('float32')


def engineer_fold(X_train, y_train, others, groups, seed=42):
    """Train residuals are OOF; all other residuals use outer-train-only fits."""
    if not set(groups).issubset(GROUPS):
        raise ValueError(f'Unknown groups: {groups}')
    train = row_features(X_train, ['digits'])
    outputs = [row_features(x, ['digits']) for x in others]
    if not groups:
        return train, outputs
    x = context(X_train)
    other_x = [context(o)[x.columns] for o in others]
    inner = KFold(n_splits=3, shuffle=True, random_state=seed)
    for group in dict.fromkeys(groups):
        a = actual(X_train, TARGETS[group])
        z = signed_log(a)
        oof = np.full(len(x), np.nan)
        print(f'  Expected {group}: inner cross-fitting', flush=True)
        for fold, (ti, vi) in enumerate(inner.split(x), 1):
            print(f'    Regression fold {fold}/3', flush=True)
            oof[vi] = fit_predict(x.iloc[ti], z[ti], [x.iloc[vi]], seed)[0]
        if not np.isfinite(oof).all():
            raise RuntimeError('Incomplete regression OOF predictions')
        add_features(train, X_train, group, oof)
        print(f'  Expected {group}: fit full outer training fold', flush=True)
        preds = fit_predict(x, z, other_x, seed)
        for frame, raw, pred in zip(outputs, others, preds):
            add_features(frame, raw, group, pred)
    return train, outputs
