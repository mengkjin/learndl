"""Read-only attribution of consensus factor changes on identical point-in-time inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import cache
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader.analyst import AnalystDataAccess, AnalystVal
from src.data.loader.data_vendor import DATAVENDOR
from src.data.loader.financial_data import strict_financial_history
from src.data.preprocess.factor_sequence.daily import _universe
from src.data.preprocess.factor_sequence.numeric import group_metrics, stock_block
from src.data.preprocess.factor_sequence.schema import BuildConfig
from src.proj import CALENDAR, DB, Logger, PATH
from src.res.factor.calculator.factor_calc import existing_factor_inputs
from src.res.factor.core import StockFactor
from src.res.factor.defs.stock.level0.analyst import adjustment, forecast

__all__ = ['audit_consensus']

_DATES = [20110104, 20121109, 20140918, 20160725, 20180531, 20200407,
          20220215, 20231219, 20240430, 20240506, 20241231, 20250422]
_FIELDS = {'np': 'np', 'op': 'op_pr', 'sales': 'op_rt', 'tp': 'tp', 'eps': 'eps', 'roe': 'roe'}
_RATIOS = {'np': 'etop', 'op': 'optop', 'sales': 'stop', 'tp': 'tptop'}


_REVISIONS = ('rec_npro_3m', 'rec_npro_6m', 'rec_npro_12m', 'rec_npro_6m_anndt')
_CHANNELS = ('etop_est', 'epg_est', 'rec_npro_3m')


def _window(source: pd.DataFrame, date: int) -> pd.DataFrame:
    """Stable physical tie order and independent field-wise last non-null selection."""
    rows = source.loc[source.date.between(CALENDAR.cd(date, -360), date)].copy()
    keys = ['secid', 'org_name', 'quarter']
    rows = rows.dropna(subset=keys).sort_values('date', kind='stable')
    fields = [*_FIELDS.values(), 'min_price', 'max_price']
    rows[fields] = rows.groupby(keys, sort=False)[fields].ffill()
    return rows.drop_duplicates(keys, keep='last').reset_index(drop=True)


def _revisions(source: pd.DataFrame, date: int) -> pd.DataFrame:
    """Rebuild quarterly revision pairs without calling pct_change or weighted_val."""
    current = source.loc[source.quarter == f'{date // 10000}Q4'].dropna(subset=['secid', 'org_name'])
    current = current.sort_values('date', kind='stable')
    groups = ['secid', 'org_name']
    out = {}
    for name, months in zip(_REVISIONS, (3, 6, 12, 6), strict=True):
        rows = current.loc[current.date >= CALENDAR.cd(date, -30 * (months + 6))].copy()
        previous = rows.groupby(groups).np.shift()
        rows['rate'] = rows.np / previous - 1
        rows = rows.loc[rows.rate.notna() & (rows.date >= CALENDAR.cd(date, -30 * months))]
        if name.endswith('_anndt'):
            ann = DATAVENDOR.IS.get_ann_calendar(date, after_days=7, within_days=30 * months + 5)
            rows = rows.loc[pd.MultiIndex.from_frame(rows[['secid', 'date']]).isin(ann.index)]
        rows = rows.drop_duplicates(groups, keep='last')
        age = (pd.Timestamp(str(date)) - pd.to_datetime(rows.date, format='%Y%m%d')).dt.days
        weight = pd.Series(np.exp2(-age / 180), index=rows.index)
        out[name] = (rows.rate * weight).groupby(rows.secid).sum() / weight.groupby(rows.secid).sum()
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def _production(date: int) -> pd.DataFrame:
    """Run all registered calculators, memoizing repeated reads only within this date."""
    reader = object.__new__(AnalystDataAccess)
    reader.__init__()
    annual = cache(reader.get_val_est)
    window = cache(reader.get_trailing_reports)

    def estimate(date: int, year: int, val: AnalystVal, n_month: int = 12, lag_month: int = 0):
        return annual(date, year, val, n_month, lag_month)

    with patch.object(DATAVENDOR, 'ANALYST', reader), patch.object(reader, 'get_val_est', estimate), \
            patch.object(reader, 'get_trailing_reports', window):
        frames = [getattr(module, name)().calc_factor(date).set_index('secid', verify_integrity=True)
                  for module, names in ((forecast, forecast.__all__), (adjustment, _REVISIONS))
                  for name in names]
    return pd.concat(frames, axis=1)


def _weighted(rows: pd.DataFrame, end: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use civil dates and two independent denominators, keeping real zeros."""
    age = (pd.Timestamp(str(end)) - pd.to_datetime(rows.report_date, format='%Y%m%d')).dt.days
    if not age.between(0, 360).all():
        raise ValueError('Report outside the decision window')
    weight = pd.Series(np.exp2(-age / 180), index=rows.index)
    values = rows[list(_FIELDS.values())].rename(columns={v: k for k, v in _FIELDS.items()})
    values[list(_RATIOS)] *= 10_000
    total = values.mul(weight, axis=0).groupby(rows.secid).sum()
    all_weights = weight.groupby(rows.secid).sum()
    observed_weights = values.notna().mul(weight, axis=0).groupby(rows.secid).sum()
    return total.div(all_weights, axis=0), total / observed_weights.where(observed_weights > 0)


def _blend(current: pd.Series, following: pd.Series, month: int, normalize: bool) -> pd.Series:
    current, following = current.align(following)
    a = current.fillna(following)
    b = following.fillna(current)
    return ((12 - month) * a + month * b) / (12 if normalize else 1)


def _growth(current: pd.Series, prior: pd.Series) -> pd.Series:
    return (current - prior) / prior.abs()


def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.secid.isna().any() or frame.secid.duplicated().any():
        raise ValueError('Missing or duplicate security')
    return frame.set_index('secid')


def _financial(date: int, year: int) -> dict[str, pd.Series]:
    result = {}
    with strict_financial_history():
        for name, field in [('np', 'n_income_attr_p'), ('sales', 'revenue')]:
            data = DATAVENDOR.IS.acc(field, date, 2, year_only=True).reset_index()
            annual = data.loc[data.end_date == year * 10000 + 1231]
            result[name] = _indexed(annual)[field]
    return result


def _signals(date: int, annual: dict[tuple[int, int], pd.DataFrame], mv: dict[int, pd.Series],
             financial: dict[str, pd.Series], target: pd.Series, *, normalize: bool, units: bool) -> pd.DataFrame:
    year = date // 10000
    real = year - (1 if date // 100 % 100 >= 5 else 2)

    def ftm(key: str, lag: int = 0):
        end = CALENDAR.cd(date, -30 * lag)
        y = end // 10000
        return _blend(annual[lag, y][key], annual[lag, y + 1][key], end // 100 % 100, normalize)

    def ratio(key: str, lag: int = 0):
        return annual[lag, year][key] * (1 if units else 10_000) / mv[lag]

    out = {'roe_est': ftm('roe'), 'price_potential': target}
    for key, prefix in _RATIOS.items():
        out[f'{prefix}_est'] = ftm(key) / mv[0]
        for lag in (3, 6):
            out[f'{prefix}_est_pct{lag}m'] = _growth(ratio(key), ratio(key, lag))
    for lag in (3, 6):
        out[f'eps_est_pct{lag}m'] = _growth(annual[0, year].eps, annual[lag, year].eps)
        out[f'eps_ftm_pct{lag}m'] = _growth(ftm('eps'), ftm('eps', lag))
    for key, prefix in [('np', 'npro'), ('sales', 'sales')]:
        for n in (1, 2):
            out[f'{prefix}_cagr{n}y_est'] = _growth(annual[0, real + n][key], financial[key]) / n
    out['epg_est'] = ratio('np') * out['npro_cagr1y_est']
    return pd.DataFrame(out, dtype=float).replace([np.inf, -np.inf], np.nan)


def _input_stats(source: pd.DataFrame, latest: pd.DataFrame, val: pd.DataFrame, date: int):
    """Count missing institution fields and check units for the decision year's Q4."""
    quarter = f'{date // 10000}Q4'
    rows = latest.loc[latest.quarter == quarter]
    keys = ['secid', 'org_name']
    raw = source.loc[(source.quarter == quarter) & (source.date >= CALENDAR.cd(date, -360))]
    raw = raw.dropna(subset=keys).sort_values('date', kind='stable')
    recent = raw.drop_duplicates(keys, keep='last').set_index(keys)
    fields = list(_FIELDS.values())
    values = rows.set_index(keys)[fields]
    carried = values.notna() & recent[fields].reindex(values.index).isna()
    groups = rows.groupby('secid')
    sizes = groups.size()
    stats = []
    for key, field in _FIELDS.items():
        count = groups[field].count()
        stats.append(dict(date=date, field=key, reports=len(rows), stocks=len(count),
                          carried=int(carried[field].sum()), mixed=int(((count > 0) & (count < sizes)).sum()),
                          absent=int((count == 0).sum()), median=rows[field].median()))
    joined = rows.join(val[['total_share']], on='secid')
    np_ratio = joined.np * 10_000 / (joined.eps * joined.total_share)
    mv_ratio = val.total_mv / (val.close * val.total_share)
    for label, series in [('np_eps_shares', np_ratio), ('mv_close_shares', mv_ratio)]:
        finite = series.dropna().astype(float)
        finite = finite[np.isfinite(finite)]
        stats.append(dict(date=date, field=label, median=finite.median(), pairs=finite.count(),
                          within_5pct=int(finite.between(.95, 1.05).sum())))
    return stats


def _inputs(date: int):
    source = DB.loads('analyst', 'report', start=CALENDAR.cd(date, -540), end=date, vb_level='never')
    if not source.report_date.astype(int).eq(source.date).all():
        raise ValueError('Report partition and decision dates disagree')
    year = date // 10000
    real = year - (1 if date // 100 % 100 >= 5 else 2)
    legacy, observed, mv = {}, {}, {}
    current = _window(source, date)
    valuation = _indexed(DATAVENDOR.TRADE.get_val(date))
    prices = current[['min_price', 'max_price']].mean(axis=1)
    close = _indexed(DATAVENDOR.TRADE.get_trd(date)).close
    target = (prices.groupby(current.secid).mean() - close) / close
    for lag in (0, 3, 6):
        end = CALENDAR.cd(date, -30 * lag)
        y = end // 10000
        latest = current if not lag else _window(source, end)
        val = valuation if not lag else _indexed(DATAVENDOR.TRADE.get_val(DATAVENDOR.td(end)))
        mv[lag] = val.total_mv
        # Annual revisions keep the decision year, whereas lagged FTM rolls with the window.
        years = {y, y + 1, year}
        if not lag:
            years.add(real + 1)
        for fy in sorted(years):
            rows = latest.loc[latest.quarter == f'{fy}Q4']
            legacy[lag, fy], observed[lag, fy] = _weighted(rows, end)
    stats = _input_stats(source, current, valuation, date)
    return legacy, observed, mv, _financial(date, real), target, stats, _revisions(source, date)


def _compare(before: pd.Series, after: pd.Series):
    """Compare coverage separately from ranks on common finite stocks, breaking ties by secid."""
    pd.testing.assert_index_equal(before.index, after.index)
    both = before.notna() & after.notna()
    a, b = before[both].sort_index(), after[both].sort_index()
    k = (len(a) + 9) // 10
    overlap = a.nlargest(k).index.intersection(b.nlargest(k).index)
    corr = a.rank().corr(b.rank()) if min(a.nunique(), b.nunique()) > 1 else np.nan
    old_head = before.dropna().sort_index().nlargest((before.count() + 9) // 10).index
    new_head = after.dropna().sort_index().nlargest((after.count() + 9) // 10).index
    return dict(head_exits=len(old_head.difference(new_head)), head_entries=len(new_head.difference(old_head)),
                rows=len(before), common=len(a), before=before.count(), after=after.count(),
                lost=int((before.notna() & after.isna()).sum()), gained=int((before.isna() & after.notna()).sum()),
                changed=int((~np.isclose(a, b, atol=1e-10, rtol=1e-10)).sum()),
                changed_over_001=int(((a - b).abs() > .01).sum()),
                median_before=before.median(), median_after=after.median(),
                spearman=corr, top_size=k, top_replaced=k - len(overlap))


def _sequence(frame: pd.DataFrame, date: int, universe: pd.DataFrame) -> pd.DataFrame:
    """Replay the compact FactorSeq value channels, without assuming a previous-day state."""
    names = tuple(n for n in _CHANNELS if n in frame)
    active = universe.index[(universe.list_dt <= date) & (date < universe.delist_dt)]
    raw = frame.loc[:, list(names)].reindex(active).to_numpy(dtype=float)[:, None, :]
    output = stock_block(raw, np.ones(raw.shape[:2], dtype=bool), BuildConfig(factors=names), compact=True)[0]
    width = len(names)
    values = np.where(output[:, 0, 0, width:2 * width], output[:, 0, 0, :width], np.nan)
    return pd.DataFrame(values, index=active, columns=list(names))


def _performance(date: int, universe: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame):
    """Recompute the next session's standard FactorPerf channels where both closes exist."""
    if date >= CALENDAR.update_to():
        return []
    nxt = CALENDAR.td(date, 1).as_int()
    today, following = [_indexed(DB.load('trade', 'adjprice', d, missing_ok=False)).close for d in (date, nxt)]
    returns = (following / today - 1).reindex(universe.index).to_numpy(dtype=float)
    active = (universe.list_dt <= date) & (date < universe.delist_dt)
    out = []
    for name in _CHANNELS:
        row = dict(date=date, return_day=nxt, factor=name)
        for label, frame in [('before', before), ('after', after)]:
            raw = frame[name].reindex(universe.index).where(active).to_numpy(dtype=float)
            metrics = group_metrics(raw, returns, BuildConfig().min_performance)
            row[f'ic_{label}'] = metrics[0]
            row[f'spread_pct_{label}'] = metrics[3] * 100
        out.append(row)
    return out


def _replay(date: int, production: pd.DataFrame, universe: pd.DataFrame):
    legacy, observed, mv, financial, target, stats, revisions = _inputs(date)

    def run(missing: bool, ftm: bool, units: bool):
        out = _signals(date, observed if missing else legacy, mv, financial, target, normalize=ftm, units=units)
        out = pd.concat([out, revisions], axis=1)
        if set(out) != set(production):
            raise AssertionError('Forecast roster changed')
        return out.reindex(index=production.index, columns=production.columns)

    pd.testing.assert_index_equal(production.index, pd.Index(DATAVENDOR.secid(date), name='secid'))
    before = run(False, False, False)
    corrected = run(True, True, True)
    pd.testing.assert_frame_equal(corrected.isna(), production.isna(), obj=f'{date} missingness')
    numeric = production.apply(pd.to_numeric, errors='raise').astype(float)
    pd.testing.assert_frame_equal(corrected, numeric, atol=1e-10, rtol=1e-10, obj=str(date))
    original = _sequence(before, date, universe)
    results = []
    for scenario, args in [('ftm', (False, True, False)), ('units', (False, False, True)),
                           ('missing', (True, False, False)), ('combined', (True, True, True))]:
        after = run(*args)
        for layer, a, b in [('factor', before, after), ('factorseq', original, _sequence(after, date, universe))]:
            for name in a:
                dtype = production[name].dtype if layer == 'factor' else a[name].dtype
                results.append(dict(date=date, layer=layer, scenario=scenario, factor=name,
                                    dtype=str(dtype), **_compare(a[name], b[name])))
    # FactorCategory1Loader loads and normalizes each calculator independently.
    for name in before:
        pair = []
        for frame in (before, numeric):
            norm = StockFactor.normalize_df(frame[[name]].assign(date=date), fill_method='drop')
            pair.append(norm.set_index('secid')[name].reindex(before.index))
        results.append(dict(date=date, layer='normalized', scenario='combined', factor=name,
                            dtype=str(pair[1].dtype), **_compare(pair[0], pair[1])))
    return results, stats, _performance(date, universe, before, corrected)


def audit_consensus(dates: list[int]) -> None:
    """Verify corrected formulas against live calculators before exporting any attribution."""
    if not dates or len(dates) != len(set(dates)):
        raise ValueError('Expected distinct decision dates')
    impacts, inputs, performance = [], [], []
    with patch.object(DB, 'save', side_effect=AssertionError('Read-only replay')), existing_factor_inputs():
        universe = _universe()
        for date in dates:
            if date > CALENDAR.update_to() or DATAVENDOR.td(date) != date:
                raise ValueError(f'Expected an available trading day, got {date}')
            results, stats, metrics = _replay(date, _production(date), universe)
            impacts.extend(results)
            inputs.extend(stats)
            performance.extend(metrics)
            Logger.stdout(f'{date} matched {len(forecast.__all__)} forecasts and {len(_REVISIONS)} revisions')
    folder = PATH.rslt_custom / 'consensus_audit' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(impacts).to_csv(folder / 'impact.csv', index=False)
    pd.DataFrame(inputs).to_csv(folder / 'inputs.csv', index=False)
    pd.DataFrame(performance).to_csv(folder / 'factorperf.csv', index=False)
    Logger.stdout(f'Consensus audit exported to {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dates', nargs='+', type=int, default=_DATES)
    audit_consensus(parser.parse_args().dates)
