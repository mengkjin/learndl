"""Read-only calendar reconciliation for the drained contract migration."""
from __future__ import annotations

__all__ = ['reconciliation']

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from .nightly_window import NIGHTLY_ENTRYPOINTS, load_window
from .publication import elapsed_slots


def reconciliation(old: dict, end: float, ledger: Path, current: dict, snapshot: Path, now: float) -> dict:
    """Compare old, active calendar triggers with their canonical scheduler IDs."""
    start = old['observed_at']
    if end < start:
        raise ValueError('Calendar verification time predates the old systemd observation')
    config = old['calendar']
    zone = ZoneInfo(config['timezone'])
    units = {key: text for key, text in old['units'].items()
             if old['states'][key]['ActiveState'] == 'active'}
    slots = {}
    for task, slot, request_slot in elapsed_slots(config, units, start, end):
        slots.setdefault((task, request_slot), set()).add(slot)
    with closing(sqlite3.connect(ledger.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        outcomes = {f'{task}:{minute}': db.execute('SELECT state FROM scheduled WHERE id=?',
                                                   (f'{task}:{minute}',)).fetchone()
                    for task, minute in slots}
    rows = []
    for (task, minute), triggers in slots.items():
        key = f'{task}:{minute}'
        planned = minute * 60
        previous = config['tasks'][task]
        recorded = outcomes[key]
        if recorded:
            status = 'recorded'
        elif not current['tasks'].get(task, {}).get('enabled'):
            status = 'disabled'
        elif _window_closed(previous, planned, now, zone, snapshot):
            status = 'expired'
        else:
            status = 'missing'
        rows.append(dict(id=key, task=task, status=status, recorded_state=recorded[0] if recorded else None,
                         triggers=[datetime.fromtimestamp(slot * 60, zone).isoformat() for slot in sorted(triggers)]))
    return dict(start=datetime.fromtimestamp(start, zone).isoformat(),
                verified_at=datetime.fromtimestamp(end, zone).isoformat(), timezone=config['timezone'], slots=rows)


def _window_closed(task: dict, planned: int, now: float, zone: ZoneInfo, snapshot: Path) -> bool:
    if task['entrypoint'] in NIGHTLY_ENTRYPOINTS:
        return now >= load_window(snapshot, planned).cutoff
    if task.get('window') == 'rcquant_evening':
        local = datetime.fromtimestamp(now, zone)
        return local.date() != datetime.fromtimestamp(planned, zone).date() or (local.hour, local.minute) >= (23, 59)
    return False
