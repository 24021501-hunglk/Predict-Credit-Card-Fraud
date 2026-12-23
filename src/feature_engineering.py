"""Fold-local feature engineering for credit card fraud."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

GROUPS = ('financial', 'digits', 'velocity', 'temporal', 'risk', 'frequency', 'target')


def numeric(x, name):
    return pd.to_numeric(x[name], errors='coerce').astype('float64')


def digit_keys(x):
    amount = numeric(x, 'amount_usd').abs()
    cents = (amount * 100).round()
    integer = np.floor(cents / 100)
    return pd.DataFrame({'cents': cents % 100, 'last_digit': integer % 10,
                         'last_two': integer % 100}, index=x.index)


def row_features(x, groups):
    out = x.copy()
    a = numeric(x, 'amount_usd')
    if 'financial' in groups:
        b = numeric(x, 'account_balance_usd')
        out['fe_log_amount'] = np.log1p(a.clip(lower=0))
        out['fe_log_balance'] = np.sign(b) * np.log1p(b.abs())
        out['fe_amount_balance_ratio'] = a / b.abs().clip(lower=1)
        out['fe_remaining_balance'] = b - a
        out['fe_amount_per_card_month'] = a / (numeric(x, 'card_age_months').clip(lower=0) + 1)
    if 'digits' in groups:
        keys = digit_keys(x)
        integer = np.floor((a.abs() * 100).round() / 100)
        out['fe_amount_integer'] = integer
        for name in keys:
            out['fe_amount_' + name] = keys[name]
        out['fe_amount_is_round'] = (keys['cents'] == 0).where(keys['cents'].notna()).astype(float)
        out['fe_amount_digit_count'] = np.floor(np.log10(integer.clip(lower=1))) + 1
    if 'velocity' in groups:
        v = numeric(x, 'velocity_score')
        n = numeric(x, 'txn_count_last_24h')
        h = numeric(x, 'hours_since_last_txn')
        d = numeric(x, 'distance_from_home_km')
        out['fe_log_velocity'] = np.sign(v) * np.log1p(v.abs())
        out['fe_transaction_frequency'] = n / (h.clip(lower=0) + 1)
        out['fe_amount_velocity'] = a * v
        out['fe_amount_txn_count'] = a * n
        out['fe_distance_velocity'] = d * v
    if 'temporal' in groups:
        h = numeric(x, 'time_of_day_hour')
        d = numeric(x, 'day_of_week')
        for name, values, period in [('hour', h, 24), ('day', d, 7)]:
            out[f'fe_{name}_sin'] = np.sin(2 * np.pi * values / period)
            out[f'fe_{name}_cos'] = np.cos(2 * np.pi * values / period)
        out['fe_is_night'] = ((h < 6) | (h >= 23)).where(h.notna()).astype(float)
    if 'risk' in groups:
        r = numeric(x, 'merchant_risk_score')
        for name in ['amount_usd', 'velocity_score', 'distance_from_home_km', 'prior_disputes', 'cvv_retry_count']:
            out['fe_risk_' + name] = numeric(x, name) * r
    for name in out.columns.difference(x.columns):
        out[name] = out[name].replace([np.inf, -np.inf], np.nan).astype('float32')
    return out


def group_keys(x):
    keys = digit_keys(x)
    merchant = x['merchant_category'].astype('string').fillna('<MISSING>')
    keys['merchant'] = merchant
    keys['merchant_cents'] = merchant.str.cat(keys['cents'].astype('string').fillna('<MISSING>'), sep='|')
    keys['merchant_last_two'] = merchant.str.cat(keys['last_two'].astype('string').fillna('<MISSING>'), sep='|')
    return keys.astype('string').fillna('<MISSING>')


def target_mapping(keys, y, alpha):
    prior = float(np.mean(y))
    maps = {}
    for c in keys:
        stats = pd.DataFrame({'key': keys[c].to_numpy(), 'y': np.asarray(y)}).groupby('key')['y'].agg(['sum', 'count'])
        maps[c] = (stats['sum'] + alpha * prior) / (stats['count'] + alpha)
    return maps, prior


def apply_target(keys, maps, prior):
    return pd.DataFrame({f'fe_te_{c}': keys[c].map(maps[c]).fillna(prior).astype('float32') for c in keys}, index=keys.index)


def engineer_fold(X_train, y_train, others, groups, seed=42, alpha=30):
    """others contains validation/test/external frames; no labels accepted."""
    train = row_features(X_train, groups)
    outputs = [row_features(x, groups) for x in others]
    if not set(groups).intersection({'frequency', 'target'}):
        return train, outputs
    keys = group_keys(X_train)
    other_keys = [group_keys(x) for x in others]
    if 'frequency' in groups:
        for c in keys:
            counts = keys[c].value_counts(normalize=True)
            train[f'fe_freq_{c}'] = keys[c].map(counts).fillna(0).astype('float32')
            for frame, k in zip(outputs, other_keys):
                frame[f'fe_freq_{c}'] = k[c].map(counts).fillna(0).astype('float32')
    if 'target' in groups:
        y = np.asarray(y_train)
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        encoded = np.full((len(train), len(keys.columns)), np.nan, dtype='float32')
        for fit, hold in inner.split(keys, y):
            maps, prior = target_mapping(keys.iloc[fit], y[fit], alpha)
            encoded[hold] = apply_target(keys.iloc[hold], maps, prior).to_numpy()
        if not np.isfinite(encoded).all():
            raise RuntimeError('Incomplete inner target encoding')
        for j, c in enumerate(keys):
            train[f'fe_te_{c}'] = encoded[:, j]
        maps, prior = target_mapping(keys, y, alpha)
        for frame, k in zip(outputs, other_keys):
            values = apply_target(k, maps, prior)
            for c in values:
                frame[c] = values[c]
    return train, outputs
