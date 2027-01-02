"""Consensus raw factor coverage and immutable analyst inputs for manual adjusted replay."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from hashlib import file_digest, sha256
from itertools import chain
from pathlib import Path

from src.proj import DB, PATH, Const
from src.res.factor.defs.stock.level0.analyst import forecast

__all__ = ['check_grids', 'FORECASTS', 'planned_dates', 'report_digest', 'verify_plan']

FORECASTS = tuple(name for name in forecast.__all__ if name != 'price_potential')


def planned_dates(through: int, scheduled: Iterable[int], stored: Iterable[int],
                  statistics: Iterable[int], trades: set[int]) -> list[int]:
    """Retain off-cycle values and every date consumed by existing statistics."""
    required = {int(d) for d in chain(scheduled, stored, statistics) if d <= through}
    if not required or not required <= trades:
        raise ValueError(f'Empty consensus plan or missing day_val: {sorted(required - trades)[:5]}')
    return sorted(required)


def report_digest(through: int, baseline: Path | None = None) -> str:
    """Include physical dates, same-day ordering and content, including warm-up history."""
    folder = DB.DBPath.Parent('analyst', 'report')
    if baseline is not None:
        folder = baseline / 'data' / folder.relative_to(PATH.data)
    if folder.is_symlink():
        raise ValueError('Linked analyst input')
    digest = sha256()
    years = set()
    for path in sorted(folder.glob('????/report.????????.feather')):
        day = int(path.stem.split('.')[-1])
        if day > through:
            continue
        if path.is_symlink() or path.parent.is_symlink() or int(path.parent.name) != day // 10000:
            raise ValueError(f'Unexpected analyst input: {path}')
        before = path.stat()
        with path.open('rb') as stream:
            content = file_digest(stream, 'sha256').hexdigest()
        after = path.stat()
        if not before.st_size or (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f'Empty or changed analyst input: {path}')
        years.add(day // 10000)
        digest.update(f'{day} {content}\n'.encode())
    if not years or not set(range(2010, through // 10000 + 1)) <= years:
        raise ValueError('Missing analyst history including the 2010 warm-up')
    return digest.hexdigest()


def verify_plan(plan: dict, baseline: Path, calendar: list[int]) -> None:
    """Reconstruct expectations from the lower layer, never the replay's own claimed dates."""
    through = plan['through']
    sessions = [d for d in calendar if Const.Factor.UPDATE.init_date <= d <= through]
    if len(set(FORECASTS)) != 22 or not set(FORECASTS) <= set(plan['groups']['values']):
        raise ValueError('Missing consensus raw factor')
    trades = {day for day in sessions if (
        baseline / 'data' / DB.DBPath.PathExact('trade', 'day_val', day).relative_to(PATH.data)).is_file()}
    for name in FORECASTS:
        calc = getattr(forecast, name)
        folder = baseline / 'data' / DB.DBPath.Parent('stock_factor', name).relative_to(PATH.data)
        stored = {int(path.stem.split('.')[-1]) for path in folder.glob(f'????/{name}.????????.feather')}
        stats = chain.from_iterable(plan['return_stats'].get(name, {}).values())
        scheduled = (d for d in sessions[::calc.update_step] if calc.init_date <= d <= calc.final_date)
        expected = planned_dates(through, scheduled, stored, stats, trades)
        if plan['values'].get(name) != expected or set(expected) - stored:
            raise ValueError(f'Missing consensus raw history or incomplete receipt: {name}')


def check_grids(through: int, guard: Callable[..., object], policy: dict | None = None) -> None:
    """Check the same mapped security grid required by numerical review before expensive work."""
    from src.data.loader import DATAVENDOR
    from src.ops.maintenance_jobs.financial_returns import statistics_dates
    from .financial_roster import check_scope

    trades = set(map(int, DB.dates('trade', 'day_val').slice(end=through)))
    failures = []
    observed = {}
    for name in FORECASTS:
        factor = getattr(forecast, name)()
        stored = set(map(int, factor.stored_dates(start=factor.init_date, end=through)))
        schedule = factor.update_calendar.slice(factor.init_date, through)
        stats = chain.from_iterable(statistics_dates(name).values())
        for day in planned_dates(through, schedule, stored, stats, trades):
            guard(item=f'consensus/{name}/{day}')
            if day not in stored:
                failures.append((name, day, 'missing partition'))
                continue
            codes = factor.load_factor(day)['secid']
            roster = list(DATAVENDOR.secid(day))
            expected = set(roster)
            if not codes.is_unique or codes.hasnans or not expected or len(expected) != len(roster):
                failures.append((name, day, sorted(expected - set(codes))[:5]))
            elif set(codes) != expected:
                observed[f'{name}/{day}'] = (sorted(expected - set(codes)), sorted(set(codes) - expected))
    if observed and not policy:
        raise ValueError(f'Unreviewed consensus grids: {len(observed)}')
    if failures:
        raise ValueError(f'Unreviewed consensus grids: {len(failures)}, sample={failures[:8]}')
    check_scope(policy or {}, observed)
