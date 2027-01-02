"""Admit BSE quote consumers and refresh both daily risk sources in the isolated replay."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from src.data.containers.data_block import DataBlock
from src.ops.nightly_factor_repair import Repair
from src.proj import CALENDAR, DB, PATH, Const, Load
from src.res.factor.calculator import FactorCalculator
from src.res.factor.defs.stock.level1.behavior import momentum_umr_raw
from src.shared.file_ops import file_sha256, real_tree

from .financial_bse import DAYS as _DAYS, affected_ids
from .financial_pit import _publish

__all__ = ['BSE_BLOCKS', 'expand_groups', 'limit_dates', 'verify_plan', 'check_grids',
           'risk_targets', 'risk_inputs', 'rebuild_risks', 'verify_risks', 'GridRow', 'iter_grids']

_DAILY = 'exposure/daily_risk'
_MARKET = 'market_daily/risk'
BSE_BLOCKS = ('factormarket', 'holding', 'trading', 'hf_momentum', 'hf_liquidity')
_MINUTE = {
    '15min': ('15m', '15mt'),
    '30min': ('30m', '30mcont', '30mt'),
    'min': ('15m_original',),
}
_MONTHS = (1, 2, 3, 6, 12)
# Offsets from each changed source date, in exchange sessions. FF3 also reads t-1 PB and cap.
_WINDOWS = {
    **{f'{stem}{n}m': range(21 * n) for n in _MONTHS for stem in (
        'amt_cv', 'turn_cv', 'turn_', 'illiq_', 'mom_', 'mom_mdr', 'ret_std', 'price_weiskew')},
    **{f'ff_{stem}_{n}m': range(21 * n + 1) for n in _MONTHS for stem in (
        'mom', 'r2', 'alpha', 'resvol', 'resskew', 'reskurt')},
    **{name: range(1) for name in (
        'lncap', 'lncap_free', 'lncap_liq', 'lockedstk', 'price_potential',
        'holding_act_weight', 'holding_rel_weight', 'holding_rel_median')},
    **{name: range(20) for name in (
        'mom_slicevol1m', 'skew_slicevol1m', 'ampl_slicecp1m',
        'inday_amap_orig', 'inday_trend_avg', 'inday_trend_std', 'mom_high_pstd',
        'mom_high_volcv', 'vol_high_std')},
    **{name: range(21) for name in (
        'bsact_neg_1m', 'bsact_pos_1m', 'flow_small', 'flow_medium', 'flow_large',
        'flow_exlarge', 'flow_elsm')},
    'turn_unexpected': range(84),
    'mom_ltampl_v1': range(160),
    'mom_12m_1m': range(21, 273),
}


def expand_groups(groups: dict[str, list[str]]) -> None:
    """Raw UMR consumes the revised daily risk panel. Keep its original full history."""
    raw = set(momentum_umr_raw.__all__)
    if not raw <= set(groups['values']) or set(_WINDOWS).intersection(chain.from_iterable(groups.values())):
        raise ValueError('Unexpected BSE dependencies in financial inventory')
    groups['values'] = sorted(set(groups['values']) - raw)
    groups['components'] = sorted(set(groups['components']) | raw | _WINDOWS.keys())


def _window(name: str, dates: list[int]) -> set[int]:
    start = dates.index(_DAYS[0])
    if start + 1 >= len(dates) or dates[start + 1] != _DAYS[1]:
        raise ValueError('Missing consecutive BSE sessions')
    offsets = _WINDOWS[name]
    return set(dates[start + offsets.start:start + offsets.stop + 1])


def limit_dates(name: str, stored: set[int], expected: set[int]) -> tuple[set[int], set[int]]:
    """Bound only the additional recipes, preserving published off-cycle dates and interior gaps."""
    if name not in _WINDOWS:
        return stored, expected
    allowed = _window(name, list(map(int, CALENDAR.trade_dates())))
    return stored & allowed, expected & allowed


class GridRow(TypedDict):
    factor: str
    date: int
    status: str


def iter_grids(through: int, guard: Callable[..., object]) -> Iterator[GridRow]:
    """Never treat a new raw partition or security as an ordinary numerical difference."""
    from src.data.loader import DATAVENDOR
    from .financial_returns import statistics_dates

    calendar = list(map(int, CALENDAR.trade_dates()))
    rosters: dict[int, set[int]] = {}
    for name in sorted(_WINDOWS):
        guard(item=f'bse/plan/{name}')
        factor = FactorCalculator.get(name)
        stored = set(map(int, factor.stored_dates(start=factor.init_date, end=through)))
        window = _window(name, calendar)
        scheduled = set(chain.from_iterable(statistics_dates(name).values()))
        scheduled.update(map(int, factor.update_calendar.slice(factor.init_date, through)))
        for day in sorted((scheduled | stored) & window):
            guard(item=f'bse/grids/{name}/{day}')
            if day not in stored:
                yield GridRow(factor=name, date=day, status='missing partition')
                continue
            if day not in rosters:
                codes = DATAVENDOR.secid(day)
                rosters[day] = set(map(int, codes))
                if not rosters[day] or len(rosters[day]) != len(codes):
                    raise ValueError(f'Invalid BSE reference roster at {day}')
            ids = factor.load_factor(day)['secid']
            valid = ids.is_unique and not ids.hasnans and set(ids) == rosters[day]
            yield GridRow(factor=name, date=day, status='matched' if valid else 'unreviewed security grid')


def check_grids(through: int, guard: Callable[..., object]) -> None:
    failures = [row for row in iter_grids(through, guard) if row['status'] != 'matched']
    if failures:
        raise ValueError(f'Incomplete BSE factor grids: {len(failures)}, sample={failures[:8]}')


def _frozen(baseline: Path, src: str, key: str, day: int | None = None) -> Path:
    path = baseline / 'data' / DB.DBPath.PathExact(src, key, day).relative_to(PATH.data)
    return real_tree(path)


def verify_plan(plan: dict, baseline: Path, calendar: list[int]) -> None:
    """Reconstruct additional raw obligations from frozen factor files and the trading calendar."""
    names = _WINDOWS.keys() | set(momentum_umr_raw.__all__)
    groups = plan['groups']
    if (not names <= set(groups['components'])
            or any(names.intersection(members) for group, members in groups.items() if group != 'components')):
        raise ValueError('BSE factor missing or scheduled before daily risk publication')
    through = plan['through']
    sessions = [d for d in calendar if Const.Factor.UPDATE.init_date <= d <= through]
    required_days: set[int] = set()
    for name in sorted(names):
        factor = FactorCalculator.get(name)
        window = _window(name, sessions) if name in _WINDOWS else set(sessions)
        folder = _frozen(baseline, 'stock_factor', name, through).parents[1]
        if folder.is_symlink():
            raise ValueError(f'Linked BSE factor {name}')
        stored = {int(p.stem.split('.')[-1]) for p in folder.glob(f'????/{name}.????????.feather')}
        stored = {d for d in stored if factor.init_date <= d <= through}
        expected = stored & window
        if name in _WINDOWS:
            expected.update(d for d in sessions[::factor.update_step] if factor.init_date <= d <= factor.final_date
                            and d in window)
        elif stored and through <= factor.final_date:
            first, last = min(stored), max(stored)
            expected.update(d for d in sessions[::factor.update_step] if first <= d <= last and d in window)
        stats = set(chain.from_iterable(plan['return_stats'].get(name, {}).values())) & window
        if (plan['values'].get(name) != sorted(expected) or not stats <= expected or expected - stored):
            raise ValueError(f'Incomplete BSE raw factor coverage: {name}')
        required_days.update(expected)
    for day in sorted(required_days):
        if not _frozen(baseline, 'trade', 'day_val', day).is_file():
            raise ValueError(f'Incomplete BSE valuation coverage at {day}')


def _bar_source(baseline: Path, key: str, day: int) -> Path | None:
    source = DB.DBPath('trade', key)
    for descriptor in (source, *source.alternatives()):
        path = _frozen(baseline, descriptor.src, key, day)
        if path.is_file():
            if not path.stat().st_size:
                raise ValueError(f'Empty BSE minute input {key}/{day}')
            return path
    return None


def _bars(baseline: Path, key: str, day: int) -> Path:
    path = _bar_source(baseline, key, day)
    if path is None:
        raise ValueError(f'Missing BSE minute input {key}/{day}')
    return path


def _minute_dates(baseline: Path, keys: tuple[str, ...]) -> set[int]:
    selected: set[int] = set()
    for frame in ('fit', 'predict'):
        for key in keys:
            directory = baseline / 'interim' / PATH.datablock.relative_to(PATH.interim) / frame
            for alias in set(DataBlock.data_type_alias(key)):
                path = DataBlock.find_existing_dump_path(directory / f'X_{alias}.mmap')
                if not path.exists():
                    continue
                if path.suffix != '.mmap':
                    raise ValueError(f'Unreviewed minute block {path}')
                dates = Load.mmap(real_tree(path), values=False, index=True)['index']['date']
                if not len(dates) or len(dates) != len(set(dates)):
                    raise ValueError(f'Invalid BSE minute dates {path}')
                selected.update(set(_DAYS).intersection(dates))
    return selected


def _check_minutes(baseline: Path) -> set[Path]:
    paths = set()
    for source, keys in _MINUTE.items():
        for day in sorted(_minute_dates(baseline, keys)):
            path = _bars(baseline, source, day)
            paths.add(path)
            bars = Load.polars(path, key_column=None, missing_ok=False)
            if bars.is_empty() or bars['secid'].null_count():
                raise ValueError(f'Invalid BSE minute keys: {source}/{day}')
            overlap = affected_ids(day).intersection(DB.secid2secid(bars['secid'].unique().to_numpy()))
            if overlap:
                raise ValueError(f'BSE minute block repair required: {keys}/{day} {sorted(overlap)[:5]}')
    return paths


def _market_table(baseline: Path) -> pd.DataFrame:
    prior = Load.pandas(_frozen(baseline, 'market_daily', 'risk'), key_column=None, missing_ok=False)
    if prior.date.isna().any() or not prior.date.is_unique or not set(_DAYS) <= set(prior.date):
        raise ValueError('Incomplete frozen BSE market risk')
    return prior


def risk_targets(baseline: Path) -> dict[str, list[int]]:
    """Reject missing sources or unsupported minute consumers before launching the replay."""
    for day in _DAYS:
        for src, key in (('trade', 'day_moneyflow'), ('exposure', 'daily_risk')):
            path = _frozen(baseline, src, key, day)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f'Missing BSE risk source {path}')
        _bars(baseline, '5min', day)
    _market_table(baseline)
    _check_minutes(baseline)
    return {_DAILY: list(_DAYS), _MARKET: list(_DAYS)}


def risk_inputs(baseline: Path) -> dict[str, str]:
    """Bind original risk tables, direct inputs and full 20-session intraday factor windows."""
    paths = {_frozen(baseline, 'market_daily', 'risk'), *_check_minutes(baseline)}
    for day in _DAYS:
        paths.update((_frozen(baseline, 'trade', 'day_moneyflow', day),
                      _frozen(baseline, 'exposure', 'daily_risk', day), _bars(baseline, '5min', day)))
    frame = Load.pandas(_frozen(baseline, 'information', 'calendar'), key_column=None, missing_ok=False)
    calendar = list(map(int, frame.loc[frame.trade.eq(1), 'calendar']))
    first = calendar.index(_DAYS[0])
    last = calendar.index(_DAYS[1])
    if calendar != sorted(set(calendar)) or first < 19 or last + 19 >= len(calendar) or last != first + 1:
        raise ValueError('Incomplete BSE minute history')
    for day in calendar[first - 19:last + 20]:
        # Eligibility filtering can empty a present min file. Bind both available sources.
        candidates = {_bar_source(baseline, key, day) for key in ('min', '5min')} - {None}
        if not candidates:
            raise ValueError(f'Missing BSE minute inputs at {day}')
        paths.update(p for p in candidates if p is not None)
    return {p.relative_to(baseline / 'data').as_posix(): file_sha256(real_tree(p)) for p in sorted(paths)}


def _merge_market(prior: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    if (list(fresh.date) != list(_DAYS) or set(prior.columns) != set(fresh.columns)
            or not np.isfinite(fresh.drop(columns='date').to_numpy()).all()):
        raise ValueError('Invalid recalculated BSE market risk')
    result = prior.copy()
    columns = [name for name in prior.columns if name != 'date']
    result.loc[result.date.isin(_DAYS), columns] = fresh.set_index('date').loc[
        result.loc[result.date.isin(_DAYS), 'date'], columns].to_numpy()
    return result


def rebuild_risks(baseline: Path, targets: dict[str, list[int]], book: Repair) -> None:
    """Publish the two stock sections and one complete market table before computing raw UMR."""
    if _DAILY not in targets and _MARKET not in targets:
        return
    from src.ops.financial_version_replay import _ADJUSTED_BASE
    from src.res.derived.daily_risk import calc_daily_risk
    from src.res.risk.market_daily import calc_market_daily_risk

    from .financial_price_dependents import _isolated

    guard = _isolated(book)
    if baseline != _ADJUSTED_BASE or any(targets.get(key) != list(_DAYS) for key in (_DAILY, _MARKET)):
        raise ValueError('Unadmitted BSE risk scope')
    done = book.receipts('rebuilt')
    for day in _DAYS:
        item = f'{_DAILY}/{day}'
        if item in done:
            continue
        guard(item=item)
        frame = calc_daily_risk(day)
        quotes = DB.load('trade', 'day', day, missing_ok=False)
        if (frame.empty or frame.secid.hasnans or not frame.secid.is_unique
                or set(frame.secid) != set(quotes.secid) or not np.isfinite(frame.true_range).all()):
            raise ValueError(f'Invalid recalculated BSE daily risk: {day}')
        _publish(book, frame, 'exposure', 'daily_risk', day)
        book.mark('rebuilt', item)
    if _MARKET not in done:
        guard(item=_MARKET)
        fresh = pd.concat([calc_market_daily_risk(day) for day in _DAYS], ignore_index=True)
        _publish(book, _merge_market(_market_table(baseline), fresh), 'market_daily', 'risk', None)
        book.mark('rebuilt', _MARKET)


def verify_risks(baseline: Path, data: Path) -> None:
    """Cross-check turnover against effective quote weights and require untouched market dates."""
    def read(src: str, key: str, day: int | None = None) -> pd.DataFrame:
        path = real_tree(data / DB.DBPath.PathExact(src, key, day).relative_to(PATH.data))
        return Load.pandas(path, key_column=None, missing_ok=False)

    original = _market_table(baseline)
    market = read('market_daily', 'risk')
    revised = market.loc[market.date.isin(_DAYS)].sort_values('date')
    pd.testing.assert_frame_equal(market, _merge_market(original, revised), check_exact=True)
    for day in _DAYS:
        quote = read('trade', 'day', day).set_index('secid')
        val = read('trade', 'day_val', day).set_index('secid')
        risk = read('exposure', 'daily_risk', day).set_index('secid')
        if (any(not table.index.is_unique or table.index.hasnans for table in (quote, val, risk))
                or set(quote.index) != set(risk.index)):
            raise ValueError(f'Unexpected BSE risk keys at {day}')
        turnover = quote.turn_fl / 100
        pd.testing.assert_series_equal(risk.turnover.reindex(quote.index), turnover.rename('turnover'), check_exact=True)
        weights = (val.float_share * quote.preclose).fillna(0)
        actual = revised.loc[revised.date == day, 'market_day_turnover'].item()
        if not np.isclose(actual, turnover.mul(weights).sum() / weights.sum(), rtol=1e-12, atol=1e-14):
            raise ValueError(f'BSE market turnover differs from effective inputs at {day}')
