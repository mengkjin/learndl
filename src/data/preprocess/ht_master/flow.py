"""Observable active flow and explicitly approximate intraday money-flow features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from src.data.update.custom.min_chars._common import prepare_ret_bars
from src.shared.numeric.ht_master import BANDS, FLOW, PERIODS, SIDES

__all__ = ['money_flow']


def _intraday(raw: pl.DataFrame) -> pd.DataFrame:
    """Estimate signed trades from minute direction. A missing session stays missing."""
    if raw.is_empty():
        return pd.DataFrame()
    bars = prepare_ret_bars(raw).filter((pl.col('amount') > 0) & (pl.col('volume') > 0))
    bars = bars.with_columns(
        (pl.col('amount').rank('ordinal', descending=True).over('secid') <=
         (pl.len().over('secid') * 0.1).ceil()).alias('large'))
    expressions = []
    for name, period in [('open', pl.col('minute') < 30), ('close', pl.col('minute') >= 210)]:
        for kind in ('active', 'large'):
            use = period & pl.col('large') if kind == 'large' else period
            for unit, field in [('amount', 'amount'), ('vol', 'volume')]:
                signed = pl.col(field).cast(pl.Float64) * (2 * pl.col('buy_w') - 1)
                expressions.append(pl.when(period.any()).then(signed.filter(use).sum())
                                   .alias(f'{kind}_{name}_{unit}'))
    return bars.group_by('secid').agg(expressions).to_pandas().set_index('secid')


def money_flow(mf: pd.DataFrame, val: pd.DataFrame, minute: pl.DataFrame,
               day: pd.DataFrame) -> pd.DataFrame:
    """Align by security. Tushare supplies hands and ten thousand CNY, day volume is thousands."""
    ids = day.index
    raw = mf.reindex(ids)
    caps = val.reindex(ids)
    intraday = _intraday(minute).reindex(ids)
    fields: dict[str, pd.Series] = {}
    totals = {'vol': day['volume'] * 1000., 'amount': day['amount'] * 1000.}
    floats = {'vol': caps['float_share'], 'amount': caps['circ_mv']}
    for unit, scale in [('amount', 10000.), ('vol', 100.)]:
        denominator = floats[unit].where(floats[unit] > 0)
        for s in BANDS:
            for side in SIDES:
                name = f'{side}_{s}_{unit}'
                fields[name] = raw[name] * scale
            fields[f'net_{s}_{unit}'] = fields[f'buy_{s}_{unit}'] - fields[f'sell_{s}_{unit}']
            for side in (*SIDES, 'net'):
                name = f'{side}_{s}_{unit}'
                fields[name + '_float'] = fields[name] / denominator
        for kind in ('active', 'large'):
            for period in PERIODS:
                name = f'{kind}_{period}_{unit}'
                if period == 'day':
                    value = (raw[f'net_mf_{unit}'] * scale if kind == 'active' else
                             fields[f'net_lg_{unit}'] + fields[f'net_elg_{unit}'])
                else:
                    value = intraday.get(name, pd.Series(np.nan, index=ids))
                fields[name] = value
                fields[name + '_share'] = value / totals[unit].where(totals[unit] > 0)
                fields[name + '_float'] = value / denominator
    amounts = pd.DataFrame({f'{side}_{s}_mix': fields[f'{side}_{s}_amount']
                            for side in SIDES for s in BANDS})
    total = amounts.sum(axis=1, min_count=8)
    fractions = amounts.div(total.where(total > 0), axis=0)
    fractions['amount_hhi'] = fractions.pow(2).sum(axis=1, min_count=8)
    return pd.concat([fractions, pd.DataFrame(fields)], axis=1).loc[:, list(FLOW)]
