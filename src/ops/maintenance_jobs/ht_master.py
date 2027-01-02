"""Verify published Huatai training panels without writing or rebuilding historical data."""
from __future__ import annotations

from contextlib import closing
from itertools import groupby
import sqlite3

from src.data.preprocess.ht_master.panels import read_panel
from src.ops.history_control import release_id
from src.ops.maintenance_stages import namespace
from src.ops.nightly_factor_repair import Repair
from src.ops.scheduling.data_maintenance import checkpoint_item, show_progress
from src.proj import CALENDAR, DB, PATH
from src.shared.file_ops import file_stat_fingerprint
from src.shared.numeric.ht_master import COLUMNS

from .ht_scope import HT_START, HT_END

__all__ = ['run']


def _stamps(days: list[int]) -> dict:
    return {key: [file_stat_fingerprint(DB.DBPath.PathExact('exposure', key, d)) for d in days] for key in COLUMNS}


def run(guard, _slot: float) -> tuple[str, str]:
    """Only resume the same release's readbacks. The old backfill ledger remains untouched."""
    identity = release_id(PATH.lc_machine)
    if not identity:
        return 'waiting on data', 'Huatai requires a published joint generation'
    dates = CALENDAR.range(HT_START, HT_END, until_today=False).tolist()
    if not dates or dates[0] != HT_START or dates[-1] != HT_END or dates != sorted(set(dates)):
        raise ValueError('Incomplete Huatai trading calendar')
    root = PATH.lc_machine / 'ht_master_verify'
    root.mkdir(parents=True, exist_ok=True)
    revision = namespace(guard, 'verify', 'ht_master_panels_v1')
    done = 0
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        ledger = Repair(db, guard, 0, revision=revision, scoped=True)
        for month, group in groupby(dates, lambda d: d // 100):
            checkpoint_item(guard, str(month))
            days = list(group)
            stamps = _stamps(days)
            if ledger.read(identity, str(month)) != stamps:
                for day in days:
                    checkpoint_item(guard, str(day))
                    for key in COLUMNS:
                        try:
                            read_panel(key, day)
                        except FileNotFoundError:
                            return 'waiting on data', f'Joint publication missing {key}/{day}. Review cutover.'
                if _stamps(days) != stamps:
                    raise ValueError(f'Huatai panels changed during readback of {month}')
                ledger.mark(identity, str(month), stamps)
            done += len(days)
            show_progress(guard, 'verify', done, len(dates), 'dates', last_completed=str(days[-1]))
    if release_id(PATH.lc_machine) != identity:
        raise ValueError('Huatai input release changed during validation')
    return 'complete', f'Verified {len(dates)} Huatai dates across {len(COLUMNS)} panels'
