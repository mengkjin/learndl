"""Resume audited Tushare history acquisition with one receipt per complete report period."""
from __future__ import annotations

from contextlib import closing
import sqlite3

from src.automation.maintenance_stages import namespace, progress, stage
from src.automation.nightly_factor_repair import Repair
from src.automation.nightly_maintenance import disk_reserve_gib
from src.automation.scheduling.data_maintenance import show_progress
from src.data.download.tushare.basic import TS
from src.data.download.tushare.basic.financial import APIS, fetch_period, publish_period
from src.data.loader import DATAVENDOR
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.proj.db import Load

__all__ = ['run', 'main_business', 'dividends']

_REVISION = 'financial_filings_v1'
# First affected report for each table. Do not infer the end from filenames:
# legacy stores can contain both gaps and malformed future partitions.
_START = {'balance': 20121231, 'cashflow': 20181231, 'income': 20191231, 'indicator': 20211231,
          'mainbz': 20021231, 'dividend': 20141231}
_CORE = ('cashflow', 'income', 'balance', 'indicator')


def _targets():
    today = CALENDAR.today()
    plans: dict[str, list[tuple[str, int]]] = {k: [] for k in ('recent', 'history', 'coverage', 'mainbz', 'dividend')}
    for year in range(today // 10000, min(_START.values()) // 10000 - 1, -1):
        for suffix in (1231, 930, 630, 331):
            day = year * 10000 + suffix
            if day > today:
                continue
            for key, first in _START.items():
                if day < first or (key == 'mainbz' and suffix != 1231):
                    continue
                if key in _CORE:
                    plans['recent' if day >= 20240331 else 'history'].append((key, day))
                    plans['coverage'].append((key, day))
                else:
                    plans[key].append((key, day))
    return plans


def _refresh(ledger, guard, name, targets, verified):
    done = ledger.receipts('periods')
    completed = sum(f'{key}/{day}' in done for key, day in targets)
    show_progress(guard, name, completed, len(targets), 'periods')
    for key, day in targets:
        item = f'{key}/{day}'
        if item in done:
            continue
        guard(stage=name, item=item)
        path = DB.DBPath('financial', key).path_exact(day)
        before = path.stat() if path.exists() else None
        if item in verified and before is not None and verified[item].get('vendor_only'):
            ledger.mark('periods', item, verified[item])
            completed += 1
            continue
        if item in verified and before is not None:
            # Adopt v1 receipts without another request. Remove rows appended
            # by the previous archive policy, never genuine vendor disclosures.
            frame = Load.df(path, key_column=None)
            if '_retained_disclosure' in frame:
                archived = frame.pop('_retained_disclosure').astype('boolean').fillna(False)
                frame = frame.loc[~archived].reset_index(drop=True)
                Logger.info(f'{item}: removing {int(archived.sum())} archived rows from the active snapshot')
                guard(stage=name, item=item)
                if not publish_period(key, day, frame, expected=before):
                    return False
        else:
            api = TS.locked(getattr(TS.api, APIS[key]))
            frame = fetch_period(key, day, api, checkpoint=guard, expected=before)
            ledger.check_space(path.parent, int(frame.memory_usage(deep=True).sum()) * 2, operation=item)
            guard(stage=name, item=item)
            # Do not overwrite a priority update that won the race during acquisition.
            if frame.empty and key == 'dividend' and before is None:
                if path.exists():
                    return False
            elif not publish_period(key, day, frame, expected=before, expect_absent=before is None):
                return False
        ledger.mark('periods', item, {'rows': len(frame), 'securities': int(frame.secid.nunique()) if len(frame) else 0,
                                     'vendor_only': True})
        completed += 1
        show_progress(guard, name, completed, len(targets), 'periods', last_completed=item)
        progress(guard, completed, f'{completed}/{len(targets)} periods verified, {item} {len(frame)} rows')
    ledger.mark('complete', name)
    return True


def _execute(db, guard, reserve, stages=('recent', 'history', 'coverage')):
    verified = {}
    for name in stages:
        version = namespace(guard, name, _REVISION)
        ledger = Repair(db, guard, reserve, revision=version, scoped=True)
        targets = ledger.read('plan', name)
        if targets is None:
            targets = _targets()[name]
            if name in ('mainbz', 'dividend'):
                # The former auxiliary stage shared a database, but had its
                # own generated namespace. Import only its completed items.
                for (key,) in db.execute("SELECT stage FROM checkpoints WHERE item='auxiliary' AND stage LIKE '%/plan'"):
                    verified.update((row[0], {}) for row in db.execute(
                        'SELECT item FROM checkpoints WHERE stage=?', (key.removesuffix('plan') + 'periods',)))
            ledger.mark('plan', name, {'items': targets, 'verified': verified})
        else:
            verified.update(targets.get('verified', {}))
            targets = targets['items']
        if not stage(guard, name, name, _REVISION, lambda: ledger.read('complete', name),
                     lambda: _refresh(ledger, guard, name, targets, verified)):
            return 'waiting on data', f'{name}: period updated during acquisition'
        verified.update(ledger.receipts('periods'))
    return 'complete', 'Audited historical financial reports published'


def _run(guard, stages):
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
            return _execute(db, guard, disk_reserve_gib() * (1 << 30), stages)
    finally:
        for access in (DATAVENDOR.IS, DATAVENDOR.BS, DATAVENDOR.CF, DATAVENDOR.INDI, DATAVENDOR.FINA):
            access.clear_all()


def run(guard, _slot: float) -> tuple[str, str]:
    """Accept completed v1 plans, then fill every intervening quarter."""
    return _run(guard, ('recent', 'history', 'coverage'))


def main_business(guard, _slot: float) -> tuple[str, str]:
    """Isolate annual main-business errors from the core and dividend queues."""
    return _run(guard, ('mainbz',))


def dividends(guard, _slot: float) -> tuple[str, str]:
    """Check every dividend quarter, including absent intermediate partitions."""
    return _run(guard, ('dividend',))
