"""Offline reconciliation of the approved 81-security extract with the existing market loader."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import pandas as pd

from src.data.download.tushare.task.t01_daily import DailyQuote, DailyValuation
from src.proj import CALENDAR, Logger, PATH
from diagnostics.history_202701.history_bse_sources import _LIST, _MAPPING, _SERVER, _read
from diagnostics.history_202701.history_overlap_review import _verified

__all__ = ['audit']

_FROZEN = 'cde87ce86d4771ecdf468cdbf1bf58a43b54b324301be4ddc3283685698420fe'
_KEYS = ('daily', 'daily_basic', 'adj_factor', 'stk_limit', 'suspend_d')


def _extract(folder: Path, key: str, code: str, dates: list[int]) -> tuple[pd.DataFrame, dict]:
    path = folder / key / f'{code}.csv'
    meta = json.loads(path.with_suffix('.json').read_bytes())
    data = path.read_bytes()
    if (sha256(data).hexdigest() != meta['sha'] or meta['key'] != key or meta['symbol'] != code
            or path.is_symlink() or path.parent.is_symlink()):
        raise ValueError(f'Changed source for {key}/{code}')
    frame = pd.read_csv(BytesIO(data), float_precision='round_trip')
    fields = ['ts_code', 'trade_date'] + (['suspend_type'] if key == 'suspend_d' else [])
    if (not set(fields) <= set(frame) or len(frame) != meta['count'] or not frame.ts_code.eq(code).all()
            or not frame.trade_date.isin(dates).all() or frame.duplicated(fields).any()):
        raise ValueError(f'Unexpected keys in {key}/{code}')
    return frame, meta


def _convert(parts: dict[str, pd.DataFrame], date: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse both download transforms without accessing the network or invoking publication."""
    def at(key: str) -> pd.DataFrame:
        frame = parts[key]
        return frame.loc[frame.trade_date.eq(date)].copy()

    api = Mock(spec=['daily', 'daily_basic', 'stk_limit', 'query', 'suspend_d'])
    api.daily.return_value = at('daily')
    api.daily_basic.side_effect = lambda **_: at('daily_basic')
    api.stk_limit.return_value = at('stk_limit')
    api.query.return_value = at('adj_factor')
    status = at('suspend_d')
    api.suspend_d.return_value = status.loc[status.suspend_type.eq('S')]
    if api.stk_limit.return_value.empty or api.daily.return_value.empty:
        raise ValueError(f'No source limits or prices at {date}')
    with (patch.object(DailyQuote, 'api', new_callable=PropertyMock, return_value=api),
          patch.object(DailyValuation, 'api', new_callable=PropertyMock, return_value=api)):
        day = DailyQuote().get_data(date)
        val = DailyValuation().get_data(date)
    return day.set_index('secid').sort_index(), val.set_index('secid').sort_index()


def _validate(q: pd.DataFrame, v: pd.DataFrame, limits: pd.DataFrame) -> None:
    if (q.empty or not q.index.is_unique or not v.index.is_unique or not limits.index.is_unique
            or not q.index.isin(v.index).all() or not q.index.isin(limits.index).all()):
        raise ValueError('Invalid quote, valuation or price-limit axis')
    values = v.reindex(q.index)
    if (not np.isfinite(q.to_numpy(float)).all() or not q.close.eq(values.close).all()
            or not q[['volume', 'amount', 'preclose', 'adjfactor', 'low']].gt(0).all().all()
            or not values[['total_share', 'float_share']].gt(0).all().all()):
        raise ValueError('Invalid price, volume, factor or share capital')
    for field in ('open', 'close', 'vwap'):
        if not q[field].between(q.low, q.high).all():
            raise ValueError(f'Out of range {field}')
    for actual, expected, atol in (
        (q.pctchange, (q.close / q.preclose - 1) * 100, .00005001),
        (q.vwap, q.amount / q.volume, 1e-9),
        (q.turn_fl, q.volume * 1e5 / values.float_share, 1e-10),
        (q.turn_fr, q.volume * 1e5 / values.free_share, 1e-10),
        (q.close, values.total_mv / values.total_share, 1e-7),
        (q.close, values.circ_mv / values.float_share, 1e-6),
    ):
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def _turnover(q: pd.DataFrame, v: pd.DataFrame, prior: pd.DataFrame, date: int) -> pd.DataFrame:
    """Compare the two independent inputs. Keep differences separate from the vendor version."""
    records = []
    for name, field, shares in [('turnover_rate', 'turn_fl', 'float_share'),
                                 ('turnover_rate_f', 'turn_fr', 'free_share')]:
        fresh = v.loc[q.index, name]
        calculated = q[field]
        delta = calculated - fresh
        frame = pd.DataFrame(dict(date=date, field=name, vendor=fresh, calculated=calculated,
                                  shares=v.loc[q.index, shares], volume_shares=q.volume * 1000,
                                  proposed=calculated.round(4), delta_pp=delta,
                                  mismatch=delta.abs().gt(.00005001) | ~np.isfinite(delta)))
        frame['previous'] = prior[name].reindex(q.index) if not prior.empty else np.nan
        records.append(frame.rename_axis('secid').reset_index())
    return pd.concat(records, ignore_index=True)


def _compare(old: pd.DataFrame, new: pd.DataFrame, date: int, key: str) -> pd.DataFrame:
    if not old.index.is_unique or not new.index.is_unique or set(new.columns) != set(old.columns) - {'secid'}:
        raise ValueError(f'Unexpected comparison grid at {key}/{date}')
    index = old.index.union(new.index)
    frame = pd.DataFrame(index=index)
    frame['date'] = date
    frame['table'] = key
    frame['physical'] = old.secid
    frame['action'] = np.select([~index.isin(old.index), ~index.isin(new.index)], ['missing', 'old_only'], default='same')
    common = index.intersection(new.index).intersection(old.index)
    for field in new.columns:
        frame[f'old_{field}'] = old[field]
        frame[f'new_{field}'] = new[field]
        frame[f'change_{field}'] = False
        equal = np.isclose(old.loc[common, field].to_numpy(float), new.loc[common, field].to_numpy(float),
                           rtol=1e-12, atol=1e-10, equal_nan=True)
        frame.loc[common[~equal], f'change_{field}'] = True
        frame.loc[common[~equal], 'action'] = 'review'
    return frame.rename_axis('secid').reset_index()


def _review(grid: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """Produce a field-level review list, never a loadable overlay or automatic overrides."""
    entries = []
    for row in grid.to_dict('records'):
        identity = {k: row[k] for k in ('date', 'secid', 'table', 'physical')}
        if row['action'] in ('missing', 'old_only'):
            reason = 'inspect_new_row' if row['action'] == 'missing' else 'retain_old_row'
            entries.append(dict(**identity, field='*', review=reason))
        elif row['action'] == 'review':
            for k, changed in row.items():
                if not isinstance(k, str) or not k.startswith('change_') or pd.isna(changed) or not changed:
                    continue
                field = k.removeprefix('change_')
                if field in ('dv_ratio', 'dv_ttm'):
                    reason = 'separate_dividend_review'
                elif field == 'status':
                    reason = 'inspect_intraday_suspension'
                elif field == 'adjfactor':
                    reason = 'retain_factor_basis'
                else:
                    reason = 'review_revised_quote'
                entries.append(dict(**identity, field=field, review=reason,
                                    previous=row['old_' + field], vendor=row['new_' + field]))
    for r in turnover.loc[turnover.mismatch].itertuples():
        entries.append(dict(date=r.date, secid=r.secid, table='day_val', field=r.field,
                            review='review_volume_based_turnover', previous=r.previous,
                            vendor=r.vendor, proposed=r.proposed))
    result = pd.DataFrame(entries)
    if result.empty:
        raise ValueError('No differences in the expected BSE evidence')
    identifiers = grid.loc[grid.physical.notna(), ['date', 'secid', 'physical']].drop_duplicates()
    result = result.drop(columns='physical', errors='ignore').merge(
        identifiers, how='left', on=['date', 'secid'], validate='many_to_one')
    if result.physical.isna().any() or result.duplicated(['date', 'secid', 'table', 'field']).any():
        raise ValueError('Missing or duplicate BSE review keys')
    result['physical'] = result.physical.astype(int)
    return result.sort_values(['date', 'secid', 'table', 'field']).assign(approved=False)


def audit() -> Path:
    """Write evidence only. No correction is authorized by a match or an empty source response."""
    base = PATH.rslt_custom / 'history_governance'
    source = base / 'bse_sources'
    folder = base / 'bse_vendor'
    mapping = json.load(_verified(source / 'mapping.json', _MAPPING))
    old = _read(_verified(source / 'server.jsonl', _SERVER), mapping)
    desc = pd.read_csv(_verified(source / 'bse_listing.csv', _LIST)).set_index('secid')
    dates = list(map(int, CALENDAR.range(20211026, 20211119, 'td', until_today=False)))
    inputs, parts = [], {}
    for key in _KEYS:
        frames = []
        for sid in desc.index:
            frame, meta = _extract(folder, key, f'{sid}.BJ', dates)
            inputs.append(meta)
            frames.append(frame)
        part = pd.concat([x for x in frames if not x.empty], ignore_index=True) if any(len(x) for x in frames) else frames[0]
        parts[key] = part.assign(sid=part.ts_code.str[:6].astype(int)) if not part.empty else part.assign(sid=pd.Series(dtype=int))
    manifest = json.dumps(dict(inputs=inputs, original=_SERVER, mapping=_MAPPING, listing=_LIST, approved=False),
                          indent=2).encode()
    if sha256(manifest).hexdigest() != _FROZEN:
        raise ValueError('BSE evidence differs from the frozen review')
    rows, conversions, turnover = [], [], []
    for d in dates:
        if d < 20211115:
            continue
        day, val = _convert({k: v.drop(columns='sid') for k, v in parts.items()}, d)
        lim = parts['stk_limit']
        limits = lim.loc[lim.trade_date.eq(d)].set_index('sid')[['up_limit', 'down_limit']]
        _validate(day, val, limits)
        conversions.append(day.assign(date=d).reset_index())
        turnover.append(_turnover(day, val, old.get(('day_val', d), pd.DataFrame()), d))
        for name, table in (('day', day), ('day_val', val), ('day_limit', limits)):
            if (name, d) in old:
                rows.append(_compare(old[name, d], table, d, name))
    compared = pd.concat(rows, ignore_index=True)
    prices = parts['daily'].sort_values(['sid', 'trade_date']).copy()
    prices['previous_close'] = prices.groupby('sid').close.shift()
    factors = parts['adj_factor'][['sid', 'trade_date', 'adj_factor']]
    prices = prices.merge(factors, on=['sid', 'trade_date'], how='left', validate='one_to_one')
    prices['previous_factor'] = prices.groupby('sid').adj_factor.shift()
    prices['factor_gap_bp'] = (prices.pre_close * prices.adj_factor /
                               (prices.previous_close * prices.previous_factor) - 1) * 1e4
    prices['before_listing'] = prices.trade_date.lt(prices.sid.map(desc.list_dt))
    prices['vwap'] = prices.amount * 10 / prices.vol
    prices['shares'] = (prices.vol * 100).round()
    output = folder / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(exist_ok=False)
    prices.to_csv(output / 'prices.csv', index=False)
    turnover_check = pd.concat(turnover, ignore_index=True)
    turnover_check.to_csv(output / 'turnover.csv', index=False)
    _review(compared, turnover_check).to_csv(output / 'review.csv', index=False)
    pd.concat(conversions).to_csv(output / 'converted.csv', index=False)
    compared.to_csv(output / 'comparison.csv', index=False)
    counts = compared.groupby(['date', 'table', 'action']).size().rename('rows').reset_index()
    counts.to_csv(output / 'totals.csv', index=False)
    grid = pd.MultiIndex.from_product([dates, desc.index], names=['trade_date', 'sid']).to_frame(index=False)
    for key, frame in parts.items():
        grid[key] = grid.set_index(['trade_date', 'sid']).index.isin(frame.set_index(['trade_date', 'sid']).index)
    grid.to_csv(output / 'coverage.csv', index=False)
    (output / 'sources.json').write_bytes(manifest)
    return output


if __name__ == '__main__':
    Logger.stdout(str(audit()))
