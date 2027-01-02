"""Read-only calendar and publication audit for the 22 revised consensus factors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.data import DATAVENDOR, DataBlock
from src.ops.maintenance_jobs.financial_consensus import FORECASTS, planned_dates
from src.ops.maintenance_jobs.financial_returns import statistics_dates
from src.ops.nightly_factor_repair import _factor_groups
from src.proj import CALENDAR, Const, DB, Logger, PATH
from src.res.factor.defs.stock.level0.analyst import forecast

__all__ = ['coverage', 'warmup_gaps', 'audit']

# The frozen 2695b0d9 and db6b6acc manifests share this subset. Do not
# substitute a future expanded roster when measuring historical blind spots.
_LEGACY = {'epg_est', 'sales_cagr1y_est', 'sales_cagr2y_est', 'npro_cagr1y_est', 'npro_cagr2y_est'}


def _local() -> dict[str, set[int]]:
    start = Const.Factor.UPDATE.init_date
    end = int(CALENDAR.updated())
    calendar = list(map(int, CALENDAR.range(start, end, 'td')))
    if not calendar or calendar[-1] != end:
        raise ValueError('Incomplete local session calendar')
    inventory = {'calendar': set(calendar),
                 'day_val': set(map(int, DB.dates('trade', 'day_val').slice(start, end)))}
    for name in FORECASTS:
        factor = getattr(forecast, name)
        if calendar[::factor.update_step] != list(factor.update_calendar.slice(start, end)):
            raise ValueError(f'Local update calendar bounds differ for {name}')
        inventory[name] = set(map(int, factor.stored_dates(start=start, end=end)))
        for period, days in statistics_dates(name).items():
            inventory[f'{period}/{name}'] = set(days)
    for frame in ('fit', 'predict'):
        inventory[frame] = set(map(int, DataBlock.preprocess_dates('forecast', frame)))
    return inventory


def _read(path: Path) -> dict[str, set[int]]:
    data = pd.read_csv(path, dtype=str, usecols=['factor', 'date'])
    if data.isna().any().any() or data.duplicated().any() or not data.date.str.fullmatch(r'\d{8}').all():
        raise ValueError('Invalid or duplicate inventory key')
    pd.to_datetime(data.date, format='%Y%m%d', errors='raise')
    return {str(name): set(map(int, rows.date)) for name, rows in data.groupby('factor')}


def coverage(inventory: dict[str, set[int]]) -> pd.DataFrame:
    """One row per forecast and session. Compare expected schedules, never infer receipt success."""
    if len(FORECASTS) != 22 or set(FORECASTS) != set(forecast.__all__) - {'price_potential'}:
        raise ValueError('Forecast roster changed')
    anchor = Const.Factor.UPDATE.init_date
    days = sorted(d for d in inventory['calendar'] if d >= anchor)
    if not days or days[0] != 20110104:
        raise ValueError('Missing 20110104 calendar anchor')
    sessions = set(days)
    through = days[-1]
    # The local update date often trails the server. Compare the calendar
    # itself without cutting its tail at the workstation's last data day.
    reference = list(map(int, CALENDAR.range(anchor, through, 'td', until_today=False)))
    if reference != days:
        raise ValueError('Calendar mismatch would shift the five-session schedule')
    trades = inventory['day_val']
    if not trades:
        raise ValueError('No day_val dates supplied')
    for key in ('fit', 'predict'):
        if extra := inventory.get(key, set()) - sessions:
            raise ValueError(f'Unexpected forecast {key} dates: {sorted(extra)[:4]}')
    nightly = set(_factor_groups()[0])
    frames = []
    for name in FORECASTS:
        calc = getattr(forecast, name)
        step = calc.update_step
        scheduled = {d for d in days[::step] if calc.init_date <= d <= calc.final_date}
        stored = inventory.get(name, set())
        daily = inventory.get(f'daily/{name}', set())
        weekly = inventory.get(f'weekly/{name}', set())
        prior = inventory.get(f'v4/{name}', set())
        outside = (stored | daily | weekly | prior) - sessions
        if outside:
            raise ValueError(f'{name} dates not in calendar: {sorted(outside)[:4]}')
        required = scheduled | stored | daily | weekly
        # Reproduce db6b6acc: only interior scheduled gaps with day_val
        # can be created. No dates at all for an unpublished factor.
        legacy = set()
        if name in _LEGACY and stored:
            first, last = min(stored), max(stored)
            legacy = stored | {d for d in scheduled & trades if first <= d <= last}
        if required <= trades:
            planned = planned_dates(through, scheduled, stored, daily | weekly, trades)
            if planned != sorted(required):
                raise ValueError(f'Plan does not exactly cover {name}')
        indices = pd.Index(days)
        frame = pd.DataFrame({'factor': name, 'date': days, 'step': step})
        for column, selected in {
            'scheduled': scheduled, 'stored': stored, 'day_val': trades,
            'nightly_untracked': stored if name in nightly else set(),
            'v4_manifest': prior, 'adj_before': legacy,
            'daily_stored': daily, 'weekly_stored': weekly,
            'fit_axis': inventory.get('fit', set()), 'predict_axis': inventory.get('predict', set()),
            'required': required, 'create': required - stored,
            'missing_day_val': required - trades, 'adj_before_gap': required - legacy,
            'stats_without_recalc': (daily | weekly) - legacy,
            'daily_due': required.intersection(days[:-1]), 'weekly_due': required.intersection(days[:-5]),
        }.items():
            frame[column] = indices.isin(selected).astype('int8')
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def warmup_gaps(rows: pd.DataFrame, first_report: int) -> pd.DataFrame:
    """Flag truncated source windows, independently of whether a raw factor exists."""
    first = datetime.strptime(str(first_report), '%Y%m%d')
    result = rows.loc[rows.required.eq(1), ['factor', 'date']].copy()
    lag = result.factor.str.extract(r'_pct([36])m$', expand=False).fillna('0').astype(int)
    start = pd.to_datetime(result.date.astype(str), format='%Y%m%d')
    result['need_from'] = start - pd.to_timedelta((12 + lag) * 30, unit='D')
    result['first_report'] = first_report
    return result.loc[result.need_from.lt(first)]


def _grids(rows: pd.DataFrame, dates: list[int]) -> pd.DataFrame:
    """Compare stored security keys to the current listing snapshot, without repairing them."""
    if set(dates) - set(rows.date) or len(dates) != len(set(dates)):
        raise ValueError('Expected unique dates inside the inventory')
    result = []
    selected = rows.loc[rows.stored.eq(1)].groupby('date').factor.agg(list).to_dict()
    for date in dates:
        expected = pd.Index(DATAVENDOR.secid(date))
        if expected.empty or expected.hasnans or not expected.is_unique:
            raise ValueError(f'Invalid security roster at {date}')
        for name in selected.get(date, []):
            data = DB.load('stock_factor', name, date, missing_ok=False)
            stored = pd.Index(data['secid'])
            if stored.empty or stored.hasnans or not stored.is_unique:
                raise ValueError(f'Invalid {name} partition at {date}')
            result.append(dict(date=date, factor=name, stored=len(stored), expected=len(expected),
                               missing=expected.difference(stored).tolist(), extra=stored.difference(expected).tolist()))
    if not result:
        raise ValueError('No stored partitions at the requested dates')
    return pd.DataFrame(result)


def audit(source: Path | None = None, grid_dates: list[int] | None = None, *,
          all_grids: bool = False, first_report: int | None = None) -> Path:
    """Export the inventory, paired calendar and gap counts under a fresh directory."""
    if source and (grid_dates or all_grids):
        raise ValueError('Do not combine an external inventory with local security grids')
    inventory = _read(source) if source else _local()
    rows = coverage(inventory)
    if all_grids:
        grid_dates = sorted(set(rows.loc[rows.stored.eq(1), 'date']))
    grids = _grids(rows, grid_dates) if grid_dates else None
    folder = PATH.rslt_custom / 'history_governance' / 'consensus'
    output = folder / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    inputs = pd.DataFrame([(name, day) for name, days in sorted(inventory.items()) for day in sorted(days)],
                          columns=['factor', 'date'])
    inputs.to_csv(output / 'inventory.csv', index=False)
    if grids is not None:
        grids.to_csv(output / 'grids.csv', index=False)
    rows.to_csv(output / 'calendar.csv', index=False)
    if first_report is not None:
        warmup_gaps(rows, first_report).to_csv(output / 'warmup.csv', index=False)
    rows.loc[rows.adj_before_gap.eq(1)].to_csv(output / 'gaps.csv', index=False)
    totals = rows.groupby(['factor', 'step'], sort=True).sum().drop(columns='date')
    totals.reset_index().to_csv(output / 'summary.csv', index=False)
    digest = sha256((output / 'inventory.csv').read_bytes()).hexdigest()
    Logger.stdout(f'{output} | inventory SHA256 {digest} | {totals.sum().to_dict()}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inventory', type=Path, help='CSV with factor and date columns from the frozen host')
    group.add_argument('--grid-dates', type=int, nargs='+', help='Check local partition security keys')
    group.add_argument('--all-grids', action='store_true', help='Check all existing local partitions against listings')
    parser.add_argument('--first-report', type=int, help='Earliest report date on the inventory host (YYYYMMDD)')
    args = parser.parse_args()
    audit(args.inventory, args.grid_dates, all_grids=args.all_grids, first_report=args.first_report)
