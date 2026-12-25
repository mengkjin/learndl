"""Persist and report the outcome of each Beijing maintenance night."""
from __future__ import annotations

__all__ = ['begin', 'finish', 'observe', 'interrupted']

from contextlib import closing
from datetime import datetime, time, timedelta
import json
import time as clock
from zoneinfo import ZoneInfo

from src.ops.maintenance_logs import NightCapture, night_log
from src.ops.paths import ROOT
from src.ops.scheduling.config import installed_config, schedule_slots
from src.ops.scheduling.nightly_window import load_window

_NIGHT = 'nightly_maintenance'
_BEIJING = ZoneInfo('Asia/Shanghai')


def _day(slot):
    return datetime.fromtimestamp(slot, _BEIJING).date().isoformat()


def _enabled(config):
    return bool(config and config.get('tasks', {}).get(_NIGHT, {}).get('enabled'))


def _plan(db, jobs):
    from src.ops.maintenance_work import _remaining, _states

    states = _states(db, _NIGHT)
    return [key for key in _remaining(jobs, states)]


def _observe(db, now, config, jobs):
    from src.ops.maintenance_work import _event

    day = _day(now)
    local = datetime.fromtimestamp(now, _BEIJING)
    task_enabled = _enabled(config)
    plan = _plan(db, jobs) if task_enabled else []
    slots = set().union(*(schedule_slots(schedule) for schedule in (config or {}).get('schedules', {}).values()
                          if task_enabled and schedule['task'] == _NIGHT))
    state = db.execute('SELECT day, slots, pending, tz, cutoff, grace FROM night_clock').fetchone()
    old_day, old_slots, old_plan, tz, boundary, grace = state or (day, '[]', '[]', 'Asia/Shanghai', '00:00', 10)
    zone = ZoneInfo(tz)
    previous_slots = set(map(tuple, json.loads(old_slots)))
    previous_pending = json.loads(old_plan)
    nightly_config = {}
    if task_enabled:
        from src.ops.scheduling.config import read_yaml

        nightly_config = read_yaml(ROOT / 'configs/automation/nightly.yaml')
    cursor = datetime.fromisoformat(old_day).date()
    while cursor <= local.date():
        current = cursor == local.date()
        known_slots = slots if current else previous_slots
        known_plan = plan if current else previous_pending
        for weekday, minute in sorted(known_slots):
            if (cursor.weekday() + 1) % 7 != weekday:
                continue
            scheduled = datetime.combine(cursor, time(minute // 60, minute % 60), _BEIJING)
            if scheduled.timestamp() > now:
                continue
            if current:
                deadline = load_window(ROOT, scheduled.timestamp()).hard_deadline
            else:
                start = scheduled.astimezone(zone)
                cutoff = datetime.combine(start.date(), time.fromisoformat(boundary), zone)
                deadline = (cutoff + timedelta(days=int(cutoff < start), minutes=grace)).timestamp()
            db.execute('INSERT OR IGNORE INTO maintenance_nights(day,deadline,plan) VALUES (?,?,?)',
                       (cursor.isoformat(), deadline, json.dumps(known_plan)))
        historical = db.execute('SELECT result,plan,run FROM maintenance_nights WHERE day=?',
                                (cursor.isoformat(),)).fetchone()
        if historical and not current:
            if historical[0] == 'complete':
                previous_pending = []
            elif historical[2]:
                previous_pending = json.loads(historical[1])
        cursor += timedelta(days=1)
    db.execute('DELETE FROM night_clock')
    db.execute('INSERT INTO night_clock VALUES (?,?,?,?,?,?)',
               (day, json.dumps(sorted(slots) if task_enabled else []), json.dumps(plan),
                nightly_config.get('timezone', 'Asia/Shanghai'), nightly_config.get('cutoff', '00:00'),
                nightly_config.get('grace_minutes', 10)))
    for date, raw_plan, run, result in db.execute(
        'SELECT day,plan,run,result FROM maintenance_nights WHERE deadline+CASE WHEN run IS NULL THEN 0 ELSE 60 END<=? AND closed=0 ORDER BY day', (now,)
    ).fetchall():
        if result:
            continue
        pending = json.loads(raw_plan)
        if pending:
            status = 'run interrupted' if run else 'window missed'
            detail = ('Run started but recorded no final result. Published count unknown.'
                      if run else 'No run was recorded for this maintenance window.')
            _event(db, _NIGHT, f'{date} {status}', f'{detail}\nPending at window opening: {", ".join(pending)}',
                   True, f'night:{date}:result', log=night_log(run), source='Nightly schedule')
        elif run is None:
            _event(db, _NIGHT, f'{date} no work', 'The recorded maintenance plan was empty for this window.',
                   False, f'night:{date}:result', source='Nightly schedule')
            db.execute("UPDATE maintenance_nights SET result='skipped' WHERE day=?", (date,))
        db.execute('UPDATE maintenance_nights SET closed=1 WHERE day=?', (date,))


def observe(config=None, now=None):
    """Finalize missed windows from the last observed installed schedule."""
    from src.ops.maintenance_work import _db, nightly_jobs
    from src.ops.scheduling.data_maintenance import configured

    config = installed_config() if config is None else config
    if not configured(config):
        return
    current = clock.time() if now is None else now
    jobs = nightly_jobs(load_window(ROOT, current, manual=True).tasks) if _enabled(config) else []
    with closing(_db()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        _observe(db, current, config, jobs)


def begin(slot, deadline, jobs, run, *, manual=False):
    """Record admission before any provider, catalog or checkpoint work."""
    from src.ops.maintenance_work import _db
    from src.ops.scheduling.nightly_window import latest_nightly_slot

    if manual and _day(latest_nightly_slot(slot)) != _day(slot):
        return False
    with closing(_db()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        pending = _plan(db, jobs)
        # Preserve the automatic window and its original plan on manual retries.
        db.execute('''INSERT INTO maintenance_nights(day,deadline,plan,run) VALUES (?,?,?,?)
                      ON CONFLICT(day) DO UPDATE SET run=excluded.run''',
                   (_day(slot), deadline, json.dumps(pending), run))
    return True


def interrupted(slot, detail, *, run_id=None):
    """Report supervised termination against the same nightly notification ID."""
    from src.ops.maintenance_work import _db, _event

    date = _day(slot)
    with closing(_db()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT plan,closed,run FROM maintenance_nights WHERE day=?', (date,)).fetchone()
        if not row:
            return False
        if not row[1] and json.loads(row[0]):
            _event(db, _NIGHT, f'{date} run interrupted', f'{detail}\nPublished count unknown.',
                   True, f'night:{date}:result', log=night_log(run_id or row[2]), source='Nightly supervisor')
            db.execute("UPDATE maintenance_nights SET result='pending',closed=1 WHERE day=?", (date,))
    return True


def finish(db, slot, jobs, outcome, *, previously_complete=False, capture: NightCapture | None = None):
    """Queue one result per maintenance night, plus a later real completion."""
    from src.ops.maintenance_work import _event

    date = _day(slot)
    row = db.execute('SELECT plan,result,closed FROM maintenance_nights WHERE day=?', (date,)).fetchone()
    if row is None:
        return
    plan, previous, closed = row
    pending = _plan(db, jobs)
    db.execute('UPDATE night_clock SET pending=? WHERE day=?', (json.dumps(pending), _day(clock.time())))
    if not json.loads(plan):
        return

    def result(status, detail, key):
        if capture is not None:
            capture.seal()
        _event(db, _NIGHT, f'{date} {status}', detail, True, f'night:{date}:{key}',
               log=capture.segment if capture else None, started=capture.started if capture else None,
               source=capture.source if capture else 'Nightly schedule')

    if not pending:
        if not previously_complete:
            result('complete', outcome, 'complete' if previous == 'pending' or closed else 'result')
        db.execute("UPDATE maintenance_nights SET result='complete',closed=1 WHERE day=?", (date,))
    elif not previous and not closed:
        detail = f'{outcome}\nPending: {", ".join(pending)}\nThe next scheduled attempt resumes from saved receipts.'
        result('incomplete', detail, 'result')
        db.execute("UPDATE maintenance_nights SET result='pending',closed=1 WHERE day=?", (date,))
