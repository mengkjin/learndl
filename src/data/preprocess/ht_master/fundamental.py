"""Point-in-time accounts, analyst revisions and the technical half of Fundamental64."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader.financial_data import FinData
from src.proj import CALENDAR, DB
from src.shared.numeric.ht_master import FIN, TECH

__all__ = ['accounts', 'revisions', 'technical']


def _history(expr: str, date: int, periods: int) -> pd.DataFrame:
    # Preserve unresolved current observations. Never select the last *non-null* row.
    frame = FinData(expr).get_hist(date, periods).iloc[:, 0].sort_index()
    lag = frame.groupby(level='secid').cumcount(ascending=False)
    return frame.droplevel('end_date').to_frame('v').assign(lag=lag.to_numpy()).pivot(
        columns='lag', values='v').reindex(columns=range(periods))


def _surprise(series: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # Seasonal change vs the eight preceding seasonal changes.
    changes = series - series.shift(-4, axis=1)
    base = changes.loc[:, 1:8]
    diff = changes[0] - base.mean(axis=1)
    return diff / base.std(axis=1).where(base.count(axis=1) >= 4), diff / series[4].abs()


def accounts(date: int, val: pd.DataFrame, analyst: pd.DataFrame) -> pd.DataFrame:
    """All derived expressions go through the BS, IS, CF and INDI disclosure-aware facade."""
    def latest(expr: str) -> pd.Series:
        return FinData(expr).get_latest(date)

    mv = val['total_mv'].where(val['total_mv'] > 0)
    result = {
        'BPLF': latest('equ@acc') / mv, 'EPTTM': latest('npro@ttm') / mv,
        'CFPTTM': latest('ncfo@ttm') / mv,
        'DPTTM': val.get('dv_ttm', pd.Series(np.nan, index=mv.index)) / 100,
    }
    for key, expr in [('SG1Y','sales'), ('EG1Y','npro'), ('CFG1Y','ncfo'), ('OPG1Y','oper_np')]:
        h = _history(expr + '@ttm', date, 5)
        result[key] = (h[0] - h[4]) / h[4].abs()
    roe = _history('npro@qtr / equ@qtr', date, 2)
    result['ROED1Q'] = roe[0] - roe[1]
    for key, expr in [('ROETTM','npro@ttm / equ@ttm'), ('ROATTM','npro@ttm / ta@ttm'),
                      ('ROICTTM','roic@ttm'), ('GPTTM','gp@ttm / sales@ttm'),
                      ('NPTTM','npro@ttm / sales@ttm'), ('ATOTTM','sales@ttm / ta@ttm'),
                      ('CFR','ncfo@ttm / sales@ttm'), ('CD2D','bs@total_cur_liab@acc / liab@acc')]:
        result[key] = latest(expr)
    for key, expr in [('SV5Y','sales@ttm'), ('EV5Y','npro@ttm'), ('CFV5Y','ncfo@ttm'),
                      ('ROEV5Y','npro@ttm / equ@ttm')]:
        h = _history(expr, date, 20)
        result[key] = (h.mean(axis=1) / h.std(axis=1)).where(h[0].notna() & (h.count(axis=1) >= 8))
    result['SUE'], result['UEPERC'] = _surprise(_history('npro@qtr', date, 13))
    result['SUR'], _ = _surprise(_history('sales@qtr', date, 13))
    return pd.concat([pd.DataFrame(result), analyst], axis=1).reindex(index=mv.index, columns=list(FIN))


def revisions(dates: list[int]) -> dict[int, pd.DataFrame]:
    """One annual read. Compare the same FY1 and last report per institution at both endpoints."""
    cols = ['eps', 'roe', 'np']
    names = ['CONEPS', 'CONROE', 'CONNP']
    first = CALENDAR.cd(dates[0], -450)
    reports = DB.loads('analyst', 'report', start=first, end=dates[-1], key_column='asof', vb_level='never')
    if reports.empty:
        return {d: pd.DataFrame(columns=names, dtype=float) for d in dates}
    reports = reports[(reports.quarter == f'{dates[0] // 10000}Q4') &
                      (reports.report_date.astype(int) <= reports['asof'])].copy()
    reports['report_date'] = reports.report_date.astype(int)
    reports = reports.sort_values('report_date', kind='stable')

    def estimates(asof: int) -> pd.DataFrame:
        group = reports[(reports['asof'] <= asof) & reports.report_date.between(CALENDAR.cd(asof, -360), asof)]
        current = group.drop_duplicates(['secid', 'org_name'], keep='last')
        return current.groupby('secid')[cols].mean()

    output = {}
    for d in dates:
        old = estimates(CALENDAR.cd(d, -90))
        pct = (estimates(d) - old) / old.abs()
        pct.columns = names
        output[d] = pct
    return output


def technical(panel: dict[str, pd.DataFrame], candles: pd.DataFrame) -> pd.DataFrame:
    """Adjusted daily panels with dates on rows, ending exactly at the signal close."""
    c, o, h, low, p, v, turn = (panel[k] for k in ('close','open','high','low','vwap','volume','turn_fl'))
    ret = c.tail(61).pct_change(fill_method=None)
    previous = c.iloc[-21:-1].set_axis(c.index[-20:])
    tr = h.tail(20).combine(previous, np.maximum) - low.tail(20).combine(previous, np.minimum)
    weights = turn.tail(60).mul(np.exp2(np.arange(-59, 1) / 30), axis=0).where(ret.tail(60).notna())
    x = ret.tail(20)
    # Center the market on each security's own observed days. A one-bar listing
    # has no estimable slope, without becoming an error or a synthetic zero.
    market = pd.DataFrame(np.broadcast_to(x.mean(axis=1).to_numpy()[:, None], x.shape),
                          index=x.index, columns=x.columns).where(x.notna())
    dx = market - market.mean()
    beta = (dx * (x - x.mean())).sum() / dx.pow(2).sum().replace(0., np.nan)
    residual = x - dx * beta
    values = {
        'RET5D': c.iloc[-1] / c.iloc[-6] - 1, 'RET1M': c.iloc[-1] / c.iloc[-21] - 1,
        'RET12M': c.iloc[-21] / c.iloc[-241] - 1,
        'WRET3M': (ret.tail(60) * weights).sum() / weights.sum(),
        'STD1M': x.std(), 'VSTD1M': v.tail(20).std(), 'ATR1M': tr.mean(),
        'IVR1M': residual.std(), 'TURN1M': turn.tail(20).mean(), 'TSTD1M': turn.tail(20).std(),
        'BTURN1M': turn.tail(20).mean() / turn.tail(480).mean(),
        'STD10D': ret.tail(10).std(), 'VSTD10D': v.tail(10).std(), 'TSTD10D': turn.tail(10).std(),
        'L2H': low.iloc[-1] / h.iloc[-1], 'VWAP2C': p.iloc[-1] / c.iloc[-1],
    }
    for key, variable in zip(('C','O','H','L','VWAP','V','T'), (c,o,h,low,p,v,turn), strict=True):
        values[f'CORR{key}10D'] = ret.tail(10).corrwith(variable.tail(10))
        if key not in ('V','T'):
            values[f'CORRV{key}10D'] = v.tail(10).corrwith(variable.tail(10))
    return pd.concat([pd.DataFrame(values), candles.iloc[:, :9]], axis=1).loc[:, list(TECH)]
