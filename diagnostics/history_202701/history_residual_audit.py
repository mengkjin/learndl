"""Read-only holding-window and regression-clock checks on sampled local CNE5 partitions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data.loader import RISK
from src.data.loader.data_vendor import DATAVENDOR
from src.data.util import residual_labels
from src.data.util.prices.listing import build_listing_prices
from src.data.util.residual_labels import ResidualPolicy
from src.proj import CALENDAR, DB, Logger, PATH
from src.res.derived.labels import ClassicLabelsUpdater
from src.res.model.data.operations import DataOperator
from src.shared.numeric.tensor import process_factor

__all__ = ['audit_residuals']

_SIGNALS = (20050104, 20110104, 20181203, 20211027, 20211115, 20230912, 20240430,
            20250214, 20250321, 20250411)
_EVENTS = (7, 18, 600680, 920765, 920821, 302132)
_TOL = 1e-10


def _read(source: str, name: str, date: int, key: str = 'secid') -> pd.DataFrame:
    frame = DB.load(source, name, date, missing_ok=False)
    if frame.empty or frame[key].isna().any() or frame[key].duplicated().any():
        raise ValueError(f'Empty partition or invalid {key} in {source}/{name}/{date}')
    return frame.set_index(key)


def _clock(date: int, residual: pd.Series) -> pd.DataFrame:
    """Recover the observed return implied by previous exposure and today's fitted model."""
    quote = _read('trade', 'day', date)
    out = quote[['volume', 'pctchange', 'status']].reindex(residual.index)
    out['resid'] = residual
    out['has_quote'] = out.index.isin(quote.index)
    out['target'] = out.pctchange.where(out.volume.gt(0), 0.) / 100
    previous = CALENDAR.td(date, -1).as_int()
    out['exposure_date'] = previous
    out['implied'] = np.nan
    out['has_exposure'] = False
    if date != _SIGNALS[0] and not DB.path('models', 'tushare_cne5_exp', previous).exists():
        raise ValueError(f'Missing previous exposure at {previous}')
    if DB.path('models', 'tushare_cne5_exp', previous).exists():
        coef = _read('models', 'tushare_cne5_coef', date, 'factor_name').coef
        exposures = _read('models', 'tushare_cne5_exp', previous)[coef.index]
        if not exposures.index.symmetric_difference(residual.index).empty:
            raise ValueError(f'Exposure/residual keys differ at {date}')
        out['has_exposure'] = True
        out['implied'] = residual + exposures.dot(coef)
    out['error'] = out.implied - out.target
    out['mismatch'] = out.error.abs().gt(_TOL)
    return out.assign(date=date).reset_index()


def _mask(raw: pd.DataFrame, description: pd.DataFrame) -> pd.DataFrame:
    """Independently reconstruct the end-date membership and IPO+21 exclusion."""
    end = int(raw.index[-1])
    listed = description.loc[description.list_dt.between(1, end) & description.delist_dt.gt(end)
                             & description.exchange_name.isin(['SSE', 'SZSE', 'BSE'])]
    listed = listed.drop_duplicates('secid').set_index('secid')
    first = pd.Series(CALENDAR.offset(listed.list_dt.clip(lower=CALENDAR.calendar_start()), 21, 'td'), index=listed.index)
    threshold = first.reindex(raw.columns).fillna(99991231).to_numpy()
    return raw.where(raw.index.to_numpy()[:, None] >= threshold)


def _reference(panel: pd.DataFrame, dates: list[int], prices: pd.Series) -> pd.DataFrame:
    """Retain every price key even if pivot_table would discard all residual observations."""
    if (len(dates) < 2 or not panel.index.equals(pd.Index(dates)) or not panel.index.is_unique
            or not panel.columns.is_unique or not prices.index.is_unique):
        raise ValueError('Missing, out-of-order or duplicate observations')
    values = panel.reindex(columns=prices.index).to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('Infinite residual')
    hold = values[1:]
    count = np.isfinite(hold).sum(axis=0)
    total = np.nansum(hold, axis=0)
    first = values[0]
    old = np.where(np.isfinite(first) | (count > 0), np.nansum(values, axis=0), np.nan)
    return pd.DataFrame(dict(close_return=prices, initial=first, old=old, count_valid=count,
                             partial=np.where(count > 0, total, np.nan),
                             strict=np.where(count == len(hold), total, np.nan)), index=prices.index)


def _compare(a: pd.Series, b: pd.Series) -> dict[str, float]:
    both = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna().sort_index()
    delta = both.a.sub(both.b).abs()
    n = len(both) // 10
    replaced = len(both.a.nlargest(n).index.difference(both.b.nlargest(n).index))
    return dict(common=len(both), changed=int(delta.gt(_TOL).sum()), top_size=n, top_exits=replaced,
                median_bp=float(delta.median() * 10000), rank_corr=float(both.a.rank().corr(both.b.rank())))


def _returns(start: int, end: int, ipo: pd.DataFrame) -> pd.Series:
    p0 = _read('trade', 'adjprice', start).close
    p1 = _read('trade', 'adjprice', end).close
    ref = ipo.loc[ipo.list_dt.between(start, end), 'adj_list_price']
    base = p0.reindex(p0.index.union(ref.index))
    base.loc[ref.index] = ref
    return p1.reindex(base.index) / base.where(base.ne(0)) - 1


def _verify(signal: int, lag: int, n: int, listings: pd.DataFrame, ref: pd.DataFrame) -> int:
    """Compare both calculator policies and isolate the downstream imputation on identical inputs."""
    field = f'res_lag{lag}_{n}'
    feature = field if lag else f'y_lag0@{field}'
    for policy in (ResidualPolicy.LEGACY, ResidualPolicy.HOLDING):
        with patch.object(DATAVENDOR, 'get_list_day_price', return_value=listings):
            result = ClassicLabelsUpdater.calculate(signal, n, bool(lag), residual_policy=policy)
        if result is None or result.secid.isna().any() or result.secid.duplicated().any():
            raise ValueError(f'Missing {field} at {signal}')
        actual = result.set_index('secid').sort_index()
        expected = ref if policy == ResidualPolicy.HOLDING else ref.dropna(subset=['old'])
        expected = expected.sort_index()
        for name, column in [(field, 'strict' if policy == ResidualPolicy.HOLDING else 'old'),
                             (f'rtn_lag{lag}_{n}', 'close_return')]:
            pd.testing.assert_series_equal(actual[name], expected[column], check_names=False,
                                           check_dtype=False, rtol=0., atol=_TOL)
    y = torch.tensor(ref.strict.to_numpy(), dtype=torch.float32).reshape(-1, 1, 1)
    transformed = process_factor(y.clone(), dim=0)
    if transformed is None or not torch.equal(torch.isnan(y), torch.isnan(transformed)):
        raise ValueError(f'Preprocessing changed {field} missing mask at {signal}')
    op = DataOperator.__new__(DataOperator)
    legacy_fills = 0
    for policy in (ResidualPolicy.LEGACY, ResidualPolicy.HOLDING):
        with patch.object(residual_labels, 'ACTIVE_RESIDUAL_POLICY', policy):
            filled = op.fill_y_zero_no_trade(transformed, np.array([signal]), ref.index.to_numpy(), [feature])
        if policy == ResidualPolicy.LEGACY:
            legacy_fills = int((torch.isnan(y) & filled.eq(0)).sum().item())
        else:
            torch.testing.assert_close(filled, transformed, equal_nan=True)
    return legacy_fills


def audit_residuals() -> Path:
    """Compare all mature sample windows without updating labels, prices or model data."""
    cutoff = CALENDAR.updated()
    windows = [(t, lag, n, [CALENDAR.td(t, lag + i).as_int() for i in range(n + 1)])
               for t in _SIGNALS for lag in (0, 1) for n in (5, 10, 20)
               if CALENDAR.td(t, lag + n).as_int() <= cutoff]
    dates = sorted({d for _, _, _, span in windows for d in span})
    ipo = build_listing_prices(rebuild=True, only_listing_dates=dates).set_index('secid')
    description = DB.load('information', 'description', missing_ok=False)
    raw = {d: _read('models', 'tushare_cne5_res', d).resid for d in dates}
    clock = pd.concat([_clock(d, raw[d]) for d in dates], ignore_index=True)
    checks = clock.assign(
        absent=~clock.has_quote, zero_volume=clock.has_quote & ~clock.volume.gt(0),
        suspended_flag=clock.status.eq(0), flat_nonzero=~clock.volume.gt(0) & clock.resid.abs().gt(_TOL),
        abs_error=clock.error.abs(),
    ).groupby(['date', 'exposure_date'], as_index=False).agg(
        rows=('secid', 'size'), compared=('error', 'count'), absent=('absent', 'sum'),
        zero_volume=('zero_volume', 'sum'), suspended_flag=('suspended_flag', 'sum'),
        flat_nonzero=('flat_nonzero', 'sum'), mismatch=('mismatch', 'sum'), max_error=('abs_error', 'max'))
    results, samples = [], []
    for signal, lag, n, span in windows:
        d0, d1 = span[0], span[-1]
        key = f'ret{n}' + ('_lag' if lag else '')
        unmasked = pd.DataFrame({d: raw[d] for d in span}).T
        panel = _mask(unmasked, description)
        visible = panel.dropna(how='all', axis=1)
        pd.testing.assert_frame_equal(visible.sort_index(axis=1), RISK.get_exret(d0, d1).sort_index(axis=1),
                                      check_names=False, check_dtype=False)
        price = _returns(d0, d1, ipo)
        ref = _reference(panel, span, price)
        ref['raw_count'] = unmasked.iloc[1:].reindex(columns=ref.index).count()
        ref['masked_count'] = ref.raw_count - ref.count_valid
        imputed = _verify(signal, lag, n, ipo.loc[ipo.list_dt.between(d0, d1)], ref)
        stored = _read('labels', key, signal)
        existing = stored[f'res_lag{lag}_{n}']
        old_keys = ref.old.dropna().index
        partial = ref.count_valid.between(1, n - 1)
        missing = ref.count_valid.eq(0)
        if imputed != int((ref.strict.isna() & ref.index.isin(raw[d1].index)).sum()):
            raise ValueError(f'Model imputation disagreement at {key}/{signal}')
        partial_change = _compare(ref.old, ref.partial)
        top_size = int(ref.strict.notna().sum()) // 10
        partial_top = ref.partial.sort_index().nlargest(top_size).index
        strict_top = ref.strict.sort_index().nlargest(top_size).index
        metadata = dict(signal=signal, key=key, n=n, lag=lag, start=d0, first=span[1], end=d1)
        results.append(dict(
            **metadata, price_keys=len(price), price_valid=int(price.notna().sum()),
            old_valid=len(old_keys), partial_valid=int(ref.partial.notna().sum()),
            strict_valid=int(ref.strict.notna().sum()), partial_only=int(partial.sum()), empty=int(missing.sum()),
            partial_masked=int((partial & ref.masked_count.gt(0)).sum()),
            partial_raw_incomplete=int((partial & ref.raw_count.lt(n)).sum()),
            empty_no_row=int((missing & ref.raw_count.eq(0)).sum()),
            partial_changed=partial_change['changed'], partial_rank_corr=partial_change['rank_corr'],
            partial_top_exits=partial_change['top_exits'], partial_top_size=partial_change['top_size'],
            additional_exits_if_strict=len(partial_top.difference(strict_top)),
            only_initial=int((missing & ref.initial.notna()).sum()),
            empty_price_valid=int((missing & price.notna()).sum()),
            strict_nan_in_end_risk=int((ref.strict.isna() & ref.index.isin(raw[d1].index)).sum()),
            legacy_fills_on_strict=imputed,
            stored_rows=len(existing), stored_extra=len(existing.index.difference(old_keys)),
            stored_missing=len(old_keys.difference(existing.index)),
            stored_delta=int(existing.sub(ref.old).abs().gt(_TOL).sum()),
            stored_mask_delta=int(existing.reindex(old_keys).isna().sum()),
            strict_no_price=len(ref.strict.dropna().index.difference(price.dropna().index)),
            risk_without_price_key=len(visible.columns.difference(price.index)),
            **_compare(ref.old, ref.strict)))
        events = ref.reindex(ref.index.union(pd.Index(_EVENTS, name='secid')).union(visible.columns))
        events['stored'] = existing
        events['price_key'] = events.index.isin(price.index)
        events['risk_visible'] = events.index.isin(visible.columns)
        watch = events.index.isin(_EVENTS) | events.strict.isna() | events.old.sub(events.stored).abs().gt(_TOL)
        samples.append(events.loc[watch].reset_index().assign(**metadata))
    folder = PATH.rslt_custom / 'history_governance' / 'residuals' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(results).to_csv(folder / 'windows.csv', index=False)
    pd.concat(samples, ignore_index=True).to_csv(folder / 'labels.csv', index=False)
    checks.to_csv(folder / 'clock.csv', index=False)
    clock.loc[clock.mismatch | clock.secid.isin(_EVENTS) | ~clock.volume.gt(0) | clock.status.eq(0)].to_csv(
        folder / 'events.csv', index=False)
    return folder


if __name__ == '__main__':
    Logger.stdout(str(audit_residuals()))
