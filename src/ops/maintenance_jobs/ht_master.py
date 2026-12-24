"""Prepare the frozen Huatai MASTER training panels before idle training."""
from __future__ import annotations

from contextlib import closing
from itertools import groupby
import sqlite3

from src.data.preprocess.ht_master.panels import prepare
from src.ops.maintenance_stages import namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import checkpoint_item
from src.proj import CALENDAR, DB, MACHINE, PATH

__all__ = ['run']

_REVISION = 'ht_master_panels_v1'
_START = 20100104
_END = 20261223


def _panels(ledger: Repair) -> None:
    dates = CALENDAR.range(_START, _END, until_today=False).tolist()
    done = 0
    for month, group in groupby(dates, key=lambda day: day // 100):
        days = list(group)
        checkpoint_item(ledger.guard, str(month))
        if not ledger.read('panels', str(month)):
            ledger.check_space(DB.path('exposure', 'hta158', days[0]).parent,
                               len(days) * (16 << 20), operation=f'Huatai MASTER panels {month}')
            prepare(days[0], days[-1])
            ledger.mark('panels', str(month))
        done += len(days)
        progress(ledger.guard, done, f'{done}/{len(dates)} Huatai MASTER dates prepared')
    ledger.mark('panels', 'complete')


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the registered monthly batches using durable partition and stage receipts."""
    if (DB.max_date('trade', 'day', use_alt=True) or 0) < _END:
        return 'waiting on data', f'Huatai MASTER requires daily quotes through {_END}'
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    revision = namespace(guard, 'panels', _REVISION)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        ledger = Repair(db, guard, disk_reserve_gib() * (1 << 30), revision=revision, scoped=True)
        try:
            finished = stage(guard, 'panels', 'panels', _REVISION,
                             lambda: ledger.read('panels', 'complete'), lambda: _panels(ledger))
        except FileNotFoundError as exc:
            return 'waiting on data', str(exc)
    if not finished:
        return 'waiting on data', 'Huatai MASTER panel preparation pending'
    return 'complete', f'Huatai MASTER panels prepared for {_START} through {_END}'
