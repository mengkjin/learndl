"""Signal diagnostics, matched comparison against raw Huatai scores and period statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.proj import Const

__all__ = ['segment', 'diagnose', 'summarize']


def segment(date: int) -> str:
    if date <= 20250422:
        return 'development'
    return 'holdout' if date <= 20261116 else 'post'


def _residual_correlations(signal: pd.Series, vendor: pd.Series, controls: pd.DataFrame) -> tuple[float, float]:
    joint = pd.concat([signal, vendor, controls], axis=1).dropna()
    if len(joint) <= joint.shape[1]:
        return np.nan, np.nan
    y = joint.iloc[:, :2].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(y)), joint.iloc[:, 2:].to_numpy(dtype=float)])
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if (residual.std(0) < 1.e-10).any():
        return np.nan, np.nan
    values = pd.DataFrame(residual)
    return _corr(values), _corr(values, True)


def _corr(pair: pd.DataFrame, ranked: bool = False) -> float:
    if len(pair) < 2 or (pair.nunique() < 2).any():
        return np.nan
    values = pair.rank() if ranked else pair
    return float(values.iloc[:, 0].corr(values.iloc[:, 1]))


def diagnose(scores: pd.DataFrame, risk: pd.DataFrame, returns: dict[int, pd.Series],
             names: list[str]) -> dict[str, dict[str, float]]:
    """Match ranks and Top K on pairwise common support. IC uses each model's own support."""
    industry = risk[list(Const.Factor.RISK.indus)]
    controls = pd.concat([scores['price_volume_nn'], risk['size'], industry], axis=1)
    vendor = scores.vendor
    result = {}
    for name in names:
        signal = scores[name]
        row: dict[str, float] = {'count': int(signal.count())}
        for horizon, forward in returns.items():
            pair = pd.concat([signal, forward], axis=1).dropna()
            row[f'ic{horizon}'] = _corr(pair)
            row[f'rank_ic{horizon}'] = _corr(pair, True)
            row[f'n{horizon}'] = len(pair)
        pair = pd.concat([signal.rename('x'), vendor.rename('y')], axis=1).dropna()
        row['common'] = len(pair)
        if name != 'vendor' and len(pair):
            row['spearman'] = _corr(pair, True)
            row['residual_corr'], row['residual_spearman'] = _residual_correlations(signal, vendor, controls)
            for k in (50, 100, 250):
                if len(pair) < k:
                    continue
                a, b = (pair[col].nlargest(k).index for col in ('x', 'y'))
                row[f'overlap{k}'] = len(a.intersection(b))
                if k == 50:
                    row['size_gap'] = risk['size'].reindex(a).mean() - risk['size'].reindex(b).mean()
                    diff = industry.reindex(a).mean() - industry.reindex(b).mean()
                    row['industry_distance'] = .5 * diff.abs().sum(min_count=1)
                if k == 250:
                    row['vendor50_in_250'] = len(a.intersection(pair.y.nlargest(50).index))
        result[name] = row
    return result


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    """Keep development, holdout and post-discontinuation separate even within a year."""
    rows = []
    for dimension in ('all', 'year', 'market'):
        for (period, name, value), group in daily.groupby(['period', 'signal', dimension], sort=False):
            record = {'period': period, 'signal': name, 'dimension': dimension,
                      'value': str(value), 'days': len(group)}
            measures = group.drop(columns=['date', 'year', 'execution_date']).mean(numeric_only=True)
            record.update({str(key): metric for key, metric in measures.items()})
            for horizon in (10, 20):
                ic = group[f'rank_ic{horizon}'].dropna()
                record[f'rank_icir{horizon}'] = ic.mean() / ic.std() if len(ic) > 1 and ic.std() > 0 else np.nan
                record[f'ic_days{horizon}'] = len(ic)
            net = group['net'].dropna()
            record['trading_days'] = len(net)
            if len(net):
                curve = (1 + net).cumprod()
                record['net_return'] = curve.iloc[-1] - 1.
                record['annual_net'] = curve.iloc[-1] ** (240 / len(net)) - 1.
                record['max_drawdown'] = (curve / curve.cummax().clip(lower=1.) - 1).min()
            rows.append(record)
    return pd.DataFrame(rows)
