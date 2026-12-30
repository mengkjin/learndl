"""Registration at an installation boundary, under the short admission lock."""
from __future__ import annotations

__all__ = [
    'freeze',
    'queued_config',
    'cancel_disabled',
    'catch_up',
    'elapsed_slots',
]

from datetime import datetime
import json
from zoneinfo import ZoneInfo

from .autofix_store import Store, state_dir
from .config import calendar_line, schedule_slots


def freeze(store, key, task, config):
    with store.connect() as db:
        db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',
                   ('schedule-config:' + key, json.dumps({'task': task, 'config': config})))


def queued_config(store, key, current):
    with store.connect(readonly=True) as db:
        row = db.execute('SELECT value FROM metadata WHERE key=?', ('schedule-config:' + key,)).fetchone()
    return json.loads(row[0])['config'] if row else current


def cancel_disabled(config):
    if not state_dir().exists():
        return
    store = Store(state_dir())
    from .calendar_lanes import observation
    for key, task in store.scheduled():
        if not config['tasks'].get(task, {}).get('enabled'):
            store.schedule_state(key, 'cancelled')
            observation(store, key, status='cancelled', reason='task disabled by configuration publication')


def elapsed_slots(config: dict, units: dict[str, str], start: float, end: float):
    """Yield elapsed triggers from the installed config and actual timer definitions."""
    if not config or config.get('scheduler_version', 1) < 3:
        return
    timezone = config['timezone']
    zone = ZoneInfo(timezone)
    timers = {key: set(contents.splitlines()) for key, contents in units.items() if key.endswith('.timer')}
    schedules = [(schedule['task'], schedule_slots(schedule)) for schedule in config['schedules'].values()]
    for slot in range(int(start // 60) + 1, int(end // 60) + 1):
        local = datetime.fromtimestamp(slot * 60, zone)
        point = ((local.weekday() + 1) % 7, local.hour * 60 + local.minute)
        for task, slots in schedules:
            if (not config['tasks'][task]['enabled'] or
                    point not in slots or
                    calendar_line(*point, timezone) not in timers.get(f'learndl-schedule-{task}.timer', ())):
                continue
            if config['tasks'][task].get('window') == 'rcquant_evening':
                request_slot = int(local.replace(hour=21, minute=1, second=0).timestamp() // 60)
            else:
                request_slot = slot
            yield task, slot, request_slot


def catch_up(directory, config, units, start, end):
    """Only elapsed managed calendar triggers; never backfill earlier schedule slots."""
    if not config or config.get('scheduler_version', 1) < 3 or not state_dir().exists():
        return
    store = Store(state_dir())
    from .process_scope import members
    from .run_store import RunStore
    runs = RunStore(directory / 'runs.sqlite').active()
    from .calendar_lanes import observation
    for task, _, request_slot in elapsed_slots(config, units, start, end):
        task_config = config['tasks'][task]
        key = f'{task}:{request_slot}'
        store.enqueue(task, request_slot)
        freeze(store, key, task, config)
        if (key, task) not in store.scheduled():
            continue
        busy = next((run for run in runs if run.get('lock_group') == task_config['lock_group'] and
                     (run['phase'] == 'starting' or members(run))), None)
        if task_config.get('overlap') == 'wait':
            if busy:
                observation(store, key, status='waiting', reason='execution lock occupied', blocked_by=busy['id'])
            continue
        if busy:
            store.schedule_state(key, 'skipped_overlap')
            observation(store, key, status='skipped_overlap', blocked_by=busy['id'])
        else:
            for older, name in store.scheduled():
                if name == task and int(older.rsplit(':', 1)[1]) < request_slot:
                    store.schedule_state(older, 'superseded')
                    observation(store, older, status='superseded', replaced_by=key)
