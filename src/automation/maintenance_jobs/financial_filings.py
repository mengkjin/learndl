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
from src.proj import DB, MACHINE, PATH

__all__ = ['run']

_REVISION = 'financial_filings_v1'
# Verified December 2026. Include periods now spanning two pages even when
# their old snapshot predated new listings, revisions or late disclosures.
_CAPPED = {
    'cashflow': (20181231, 20190630, 20190930, 20191231, 20200630, 20201231, 20211231,
                 20220331, 20220930, 20221231, 20230331, 20230630, 20230930, 20231231),
    'income': (20191231, 20200630, 20200930, 20201231, 20211231, 20221231),
    'balance': (20121231, 20131231, 20141231, 20151231, 20160630, 20161231, 20170630, 20171231,
                20180630, 20180930, 20181231, 20190331, 20191231, 20200630, 20201231, 20210331,
                20210930, 20221231, 20230331, 20230630, 20231231),
    'indicator': (20211231, 20221231),
}
_RECENT = tuple(year * 10000 + suffix for year in range(2024, 2027)
                for suffix in (331, 630, 930, 1231) if (year, suffix) <= (2026, 930))
_AUXILIARY = {
    'mainbz': tuple(year * 10000 + 1231 for year in range(2002, 2026)),
    'dividend': tuple(year * 10000 + suffix for year in range(2014, 2027)
                      for suffix in (630, 1231) if 20141231 <= year * 10000 + suffix <= 20260630
                      and (suffix == 1231 or year >= 2018)),
}


def _targets():
    # The public market DB can cover a shorter interval on a development host.
    periods = {key: set(map(int, DB.dates('financial', key))) for key in (*_CAPPED, *_AUXILIARY)}
    return {
        'recent': [(key, day) for day in reversed(_RECENT) for key in _CAPPED if day in periods[key]],
        'history': sorted(((key, day) for key, dates in _CAPPED.items() for day in dates if day in periods[key]),
                          key=lambda x: -x[1]),
        'auxiliary': [(key, day) for key, dates in _AUXILIARY.items() for day in reversed(dates) if day in periods[key]],
    }


def _refresh(ledger, guard, name, targets):
    done = ledger.receipts('periods')
    completed = sum(f'{key}/{day}' in done for key, day in targets)
    show_progress(guard, name, completed, len(targets), 'periods')
    for key, day in targets:
        item = f'{key}/{day}'
        if item in done:
            continue
        guard(stage=name, item=item)
        path = DB.DBPath('financial', key).path_exact(day)
        before = path.stat()
        api = TS.locked(getattr(TS.api, APIS[key]))
        frame = fetch_period(key, day, api, checkpoint=guard)
        ledger.check_space(path.parent, int(frame.memory_usage(deep=True).sum()) * 2, operation=item)
        guard(stage=name, item=item)
        # A priority update may have published while this worker slept at a page boundary.
        if not publish_period(key, day, frame, expected=before):
            return False
        ledger.mark('periods', item, {'rows': len(frame), 'securities': int(frame.secid.nunique())})
        completed += 1
        show_progress(guard, name, completed, len(targets), 'periods', last_completed=item)
        progress(guard, completed, f'{completed}/{len(targets)} periods verified, {item} {len(frame)} rows')
    ledger.mark('complete', name)
    return True


def _execute(db, guard, reserve):
    for name in ('recent', 'history', 'auxiliary'):
        version = namespace(guard, name, _REVISION)
        ledger = Repair(db, guard, reserve, revision=version, scoped=True)
        targets = ledger.read('plan', name)
        if targets is None:
            targets = _targets()[name]
            if not targets:
                return 'waiting on data', f'{name}: no local financial partitions'
            ledger.mark('plan', name, {'items': targets})
        else:
            targets = targets['items']
        if not stage(guard, name, name, _REVISION, lambda: ledger.read('complete', name),
                     lambda: _refresh(ledger, guard, name, targets)):
            return 'waiting on data', f'{name}: period updated during acquisition'
    return 'complete', 'Audited historical financial reports published'


def run(guard, _slot: float) -> tuple[str, str]:
    """Refresh existing periods only. Daily downloads remain responsible for new disclosures."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    try:
        with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
            return _execute(db, guard, disk_reserve_gib() * (1 << 30))
    finally:
        for access in (DATAVENDOR.IS, DATAVENDOR.BS, DATAVENDOR.CF, DATAVENDOR.INDI, DATAVENDOR.FINA):
            access.clear_all()
