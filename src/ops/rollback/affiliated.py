"""Recompute affiliated data through the rollback cutoff using daily calculators."""
from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd

from src.ops.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.data.preprocess.alpha158 import read_alpha158_day
from src.data.update.custom.alpha158 import Alpha158Updater
from src.data.update.custom.custom_index import CustomIndex
from src.data.update.custom.daily_risk import DailyRiskUpdater, calc_daily_risk
from src.data.update.custom.market_daily_risk import MarketDailyRiskUpdater
from src.data.update.custom.min_chars._common import min_dates
from src.data.update.custom.min_chars.daily import calc_min_chars
from src.data.update.custom.min_chars.rolling import calc_min_chars_roll
from src.data.update.custom.min_chars.tagged import calc_min_chars_tag
from src.data.update.custom.multi_kline import MultiKlineUpdater, nday_kline
from src.data.update.custom.st import STHistory, STUpdater
from src.data.update.custom.week_rank_loser import WeekRankLoserUpdater, calc_week_rank_loser
from src.data.util.prices.adjusted import atomic_frame
from src.proj import CALENDAR, DB
from src.proj.db.interface.db_path import DBPath
from src.res.factor.core.classes.universe import Universe

from .transaction import RollbackStage

__all__ = ['affiliated_stages', 'st_stage']


def _save(frame: pd.DataFrame, source: str, key: str, date: int | None = None) -> None:
    if frame.empty:
        raise ValueError(f'Incomplete affiliated output {source}/{key} at {date}')
    atomic_frame(frame, DB.path(source, key, date))
    DBPath(source, key).clear_date_cache()


def _dated(
    name: str, source: str, key: str, dates: tuple[int, ...], calculate: Callable[[int], pd.DataFrame],
) -> RollbackStage:
    paths = tuple(DB.path(source, key, date) for date in dates)

    def write() -> None:
        for date in dates:
            frame = calculate(date)
            if 'secid' not in frame and frame.index.name == 'secid':
                frame = frame.reset_index()
            _save(frame, source, key, date)

    def verify() -> None:
        for date in dates:
            frame = DB.load(source, key, date, vb_level='never', missing_ok=False)
            if frame.empty or 'secid' not in frame or not frame['secid'].is_unique:
                raise ValueError(f'Invalid {source}/{key} output at {date}')

    return RollbackStage(name, paths, write, verify)


def st_stage(window: RollbackWindow) -> RollbackStage | None:
    """Refresh existing ST partitions after source restoration and before the risk model."""
    dates = tuple(int(d) for d in CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)
                  if DB.path(STUpdater.DB_SRC, STUpdater.DB_KEY, int(d)).is_file())
    if not dates:
        return None
    history: STHistory | None = None

    def st_day(date: int) -> pd.DataFrame:
        nonlocal history
        if history is None:
            history = STHistory.load(dates[-1])
        return history.day(date)

    return _dated('st-status', STUpdater.DB_SRC, STUpdater.DB_KEY, dates, st_day)


def affiliated_stages(
    window: RollbackWindow, source_outputs: Collection[Path],
) -> tuple[RollbackStage, ...]:
    """Declare the daily, windowed and materialized affiliated outputs in dependency order."""
    dates = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    projected = frozenset(source_outputs)
    stages = [
        _dated(f'bars-{length}day', 'trade', f'{length}day', dates,
               lambda date, n=length: nday_kline(date, n))
        for length in MultiKlineUpdater.DAYS
    ]
    risk_days = tuple(date for date in dates if DB.path('trade', '5min', date, use_alt=True).is_file()
                      or DB.path('trade', '5min', date) in projected)
    market_path = DB.path(MarketDailyRiskUpdater.DB_SRC, MarketDailyRiskUpdater.DB_KEY)
    existing_risk = set(DB.dates(DailyRiskUpdater.DB_SRC, DailyRiskUpdater.DB_KEY, start=dates[0], end=dates[-1]))
    if market_path.is_file():
        existing_risk.update(set(pd.read_feather(market_path, columns=['date'])['date']) & set(dates))
    if missing := existing_risk.difference(risk_days):
        raise FileNotFoundError(f'Cannot rebuild existing daily risk without five-minute bars: {sorted(missing)}')
    if risk_days:
        stages.append(_dated('daily-risk', DailyRiskUpdater.DB_SRC, DailyRiskUpdater.DB_KEY,
                             risk_days, calc_daily_risk))

    def write_market() -> None:
        rows = pd.concat([MarketDailyRiskUpdater.calculate(date) for date in risk_days])
        MarketDailyRiskUpdater.append_result(rows, save=_save)

    def verify_market() -> None:
        frame = pd.read_feather(market_path)
        if not frame['date'].is_unique or not set(risk_days).issubset(frame['date']):
            raise ValueError('Missing rebuilt market risk rows')

    if risk_days:
        stages.append(RollbackStage('market-risk', (market_path,), write_market, verify_market))
    indices = tuple(CustomIndex.iter_custom_indices())
    targets = {index.index_name: tuple(date for date in dates if date >= index.START_DATE) for index in indices}

    def write_indices() -> None:
        DATAVENDOR.clear_all()
        for index in CustomIndex.iter_custom_indices():
            if days := targets[index.index_name]:
                index.update_dates(days)

    def verify_indices() -> None:
        for index in indices:
            if days := targets[index.index_name]:
                table = pd.read_feather(index.target_path)
                selected = table.loc[table['trade_date'].isin(days)]
                if (not selected['trade_date'].is_unique or set(selected['trade_date']) != set(days)
                        or not np.isfinite(selected['pct_chg']).all()):
                    raise ValueError(f'Invalid custom index correction: {index.index_name}')

    index_paths = tuple(index.target_path for index in indices if targets[index.index_name])
    if index_paths:
        stages.append(RollbackStage('custom-indices', index_paths, write_indices, verify_indices))

    alpha_days = tuple(date for date in dates if date >= Alpha158Updater.START_DATE)

    def write_alpha() -> None:
        if tuple(Alpha158Updater.iter_backfill(alpha_days, overwrite=True)) != alpha_days:
            raise RuntimeError('Incomplete Alpha158 recalculation')

    def verify_alpha() -> None:
        for date in alpha_days:
            read_alpha158_day(date)

    if alpha_days:
        outputs = tuple(DB.path(Alpha158Updater.DB_SRC, Alpha158Updater.DB_KEY, date) for date in alpha_days)
        stages.append(RollbackStage('alpha158', outputs, write_alpha, verify_alpha))

    available_minutes = set(min_dates())
    minute_days = tuple(date for date in dates
                        if date in available_minutes or DB.path('trade', 'min', date) in projected)
    if minute_days:
        for key, calculate in (('min_chars', calc_min_chars), ('min_chars_roll', calc_min_chars_roll),
                               ('min_chars_tag', calc_min_chars_tag)):
            stages.append(_dated(key, 'min_chars', key, minute_days, calculate))
    stages.append(_dated('week-rank-loser', WeekRankLoserUpdater.DB_SRC, WeekRankLoserUpdater.DB_KEY,
                         dates, calc_week_rank_loser))
    universe = Universe('top-1000')
    stages.append(_dated('annual-universe', 'universe', universe.name, dates,
                         lambda date: universe.get_universe_df(date, rebuild=True, write_cache=False)))
    return tuple(stages)
