"""Short calendar registration, independent per-task workers and durable reasons."""
from __future__ import annotations

__all__ = [
    'observation',
    'active',
    'register',
    'eligibility',
    'preferred_request',
    'worker',
]

from datetime import datetime
import json
import os
import time
from zoneinfo import ZoneInfo

import portalocker

from src.ops import patch_admission
from src.ops.console import logger
from src.ops.paths import ROOT

from .config import EntrypointError, require_installed_config, runtime_dir
from .nightly_window import NIGHTLY_ENTRYPOINTS, load_window
from .autofix_store import Store, state_dir
from .process_scope import members
from .run_store import RunStore
from .task_pause import PAUSE_REASON, paused, replay_slots


def observation(store, key, **fields):
    name = 'calendar:' + key
    with store.connect() as db:
        row = db.execute('SELECT value FROM metadata WHERE key=?', (name,)).fetchone()
        value = json.loads(row[0]) if row else {'request_id': key, 'scheduled_at': int(key.rsplit(':', 1)[1]) * 60}
        value.update(fields, observed_at=time.time())
        db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (name, json.dumps(value)))


def active(task):
    group = task['lock_group']
    return next((r for r in RunStore().active() if r.get('lock_group') == group and
                 (r['phase'] == 'starting' or members(r))), None)


def register(task_id):
    config = require_installed_config()
    task = config['tasks'][task_id]
    store = Store(state_dir())
    slot = int(os.environ.get('LEARNDL_SCHEDULE_SLOT', int(time.time() // 60)))
    if task.get('window') == 'rcquant_evening':
        planned = datetime.fromtimestamp(slot*60, ZoneInfo(config['timezone'])).replace(hour=21, minute=1, second=0, microsecond=0)
        slot = int(planned.timestamp() // 60)
    key = f'{task_id}:{slot}'
    with portalocker.Lock(str(store.directory / 'admission.lock'), mode='r+', timeout=10):
        config = require_installed_config()
        task = config['tasks'][task_id]
        if not task['enabled']:
            return 0
        store.enqueue(task_id, slot)
        from .publication import freeze
        freeze(store, key, task_id, config)
        if (key, task_id) not in store.scheduled():
            return 0
        observation(store, key, enqueued_at=time.time(), channel=task['channel'])
        if paused(store.directory, admission_locked=True):
            observation(store, key, status='waiting', reason=PAUSE_REASON)
            return 0
        replay = replay_slots(store)
        if key in replay:
            return 0
        current = active(task)
        if task.get('overlap') == 'wait':
            if current:
                observation(store, key, status='waiting', reason='execution lock occupied', blocked_by=current['id'])
            return 0
        if current:
            store.schedule_state(key, 'skipped_overlap')
            observation(store, key, status='skipped_overlap', blocked_by=current['id'])
        else:
            for older, name in store.scheduled():
                if name == task_id and older != key and older not in replay and int(older.rsplit(':', 1)[1]) < slot:
                    store.schedule_state(older, 'superseded')
                    observation(store, older, status='superseded', replaced_by=key)
    return 0


def eligibility(task_id, key, config, now=None):
    now = time.time() if now is None else now
    planned = int(key.rsplit(':', 1)[1]) * 60
    local = datetime.fromtimestamp(now, ZoneInfo(config['timezone']))
    scheduled = datetime.fromtimestamp(planned, ZoneInfo(config['timezone']))
    task = config['tasks'][task_id]
    if not task['enabled']:
        return 'expired', 'task disabled'
    if task.get('entrypoint') in NIGHTLY_ENTRYPOINTS:
        window = load_window(ROOT, planned)
        if now >= window.cutoff:
            return 'expired', 'nightly maintenance cutoff passed'
        from .data_maintenance import configured
        if configured(config):
            from src.ops.maintenance_work import nightly_idle
            if nightly_idle(window.tasks):
                return 'skipped', 'nightly maintenance worklist is complete'
    if task.get('window') == 'rcquant_evening':
        if scheduled.date() != local.date():
            return 'expired', 'RCQuant request passed its calendar day'
        if (local.hour, local.minute) < (21, 1):
            return 'waiting', 'RCQuant evening window has not opened'
        if local.hour == 23 and local.minute >= 59:
            return 'expired', 'RCQuant download deadline reached'
        from src.data.download.other_source.rcquant.bar_min import daily_update_succeeded_today
        if not daily_update_succeeded_today():
            return 'waiting', 'daily_update has not succeeded today'
    if task_id == 'production_model_update':
        from src.proj import CALENDAR
        if CALENDAR.updated() < CALENDAR.td(CALENDAR.update_to()):
            return 'waiting', 'production training data is not up to date'
    return 'ready', ''


def preferred_request(store, key, task_id, config):
    """Priority only chooses between ready requests sharing the same script lock."""
    own = config['tasks'][task_id]
    ready = []
    for other_key, other_id in store.scheduled():
        other = config['tasks'].get(other_id, {})
        if other.get('lock_group') != own['lock_group'] or not other.get('enabled'):
            continue
        if eligibility(other_id, other_key, config)[0] == 'ready':
            ready.append((-other.get('priority', 0), int(other_key.rsplit(':', 1)[1]), other_key))
    return min(ready)[2] if ready else key


def _finish_before_launch(store, key, status, **details):
    """Serialize terminal queue decisions with pause/resume and new timer slots."""
    with portalocker.Lock(str(store.directory / 'admission.lock'), mode='r+', timeout=10):
        if not any(queued_key == key for queued_key, _ in store.scheduled()):
            return
        if paused(store.directory, admission_locked=True):
            observation(store, key, status='waiting', reason=PAUSE_REASON)
        elif status == 'skipped_overlap' and key in replay_slots(store):
            observation(store, key, status='waiting', reason='execution lock occupied', **details)
        else:
            store.schedule_state(key, status)
            observation(store, key, status=status, **details)


def worker(task_id):
    from .maintenance_gate import permit, MaintenanceBusy
    from .runner import _run
    from .data_maintenance import priority_scope
    config = require_installed_config()
    task = config['tasks'][task_id]
    store = Store(state_dir())
    try:
        with (patch_admission.business_lease(runtime_dir()) as code_fd,
              portalocker.Lock(str(store.directory / f'lane-{task_id}.lock'), timeout=0)):
            for key, name in store.scheduled():
                if name != task_id:
                    continue
                if paused(store.directory):
                    observation(store, key, status='waiting', reason=PAUSE_REASON)
                    break
                from .publication import queued_config
                current_config = require_installed_config()
                if not current_config['tasks'].get(task_id, {}).get('enabled'):
                    store.schedule_state(key, 'cancelled')
                    observation(store, key, status='cancelled', reason='task disabled')
                    continue
                config = queued_config(store, key, current_config)
                task = config['tasks'][task_id]
                # The current admission policy also protects requests frozen
                # before the production lane was installed.
                wait_for_overlap = (current_config['tasks'][task_id].get('overlap') == 'wait'
                                    or key in replay_slots(store))
                status, reason = eligibility(task_id, key, config)
                if status != 'ready':
                    if status in ('expired', 'skipped'):
                        _finish_before_launch(store, key, status, reason=reason)
                    else:
                        observation(store, key, status=status, reason=reason)
                    continue
                preferred = preferred_request(store, key, task_id, current_config)
                if preferred != key:
                    observation(store, key, status='waiting', reason='higher priority ready request', blocked_by=preferred)
                    continue
                import psutil
                if psutil.virtual_memory().available / psutil.virtual_memory().total < .10:
                    observation(store, key, status='waiting', reason='less than 10% system memory available')
                    break
                current = active(task)
                if current:
                    if wait_for_overlap:
                        observation(store, key, status='waiting', reason='execution lock occupied', blocked_by=current['id'])
                    else:
                        _finish_before_launch(store, key, 'skipped_overlap', blocked_by=current['id'])
                    continue
                try:
                    with (priority_scope(task_id, wait=False),
                          permit(blocking=False, task_class=task['channel'], automatic=True)):
                        # Resolve overlap atomically at the underlying script lock too.
                        # Publication may cancel a queue while admission is being acquired.
                        with portalocker.Lock(str(store.directory / 'admission.lock'), mode='r+', timeout=0):
                            if (key, task_id) not in store.scheduled():
                                continue
                            wait_for_overlap = wait_for_overlap or key in replay_slots(store)
                            store.schedule_state(key, 'starting')
                        observation(store, key, status='starting', started_at=time.time(),
                                    delay_seconds=time.time() - int(key.rsplit(':', 1)[1]) * 60)
                        try:
                            result = _run(task_id, code_fd=code_fd, request_id=key, config_snapshot=config)
                        except EntrypointError as exc:
                            store.schedule_state(key, 'failed')
                            observation(store, key, status='failed', reason=str(exc), finished_at=time.time())
                            raise
                        except BaseException:
                            store.schedule_state(key, 'unknown')
                            observation(store, key, status='unknown', reason='launcher outcome requires reconciliation')
                            raise
                        code = result.code
                        status = result.queue_state
                        if code == 76 and status != 'killed':
                            status = 'queued' if wait_for_overlap else 'skipped_overlap'
                        store.schedule_state(key, status)
                        if status == 'queued':
                            observation(store, key, status='waiting',
                                        reason=result.reason or ('readiness changed before launch' if code == 75 else 'execution lock occupied'))
                            break
                        observation(store, key, status=status, reason=result.reason, returncode=code,
                                    finished_at=time.time())
                except MaintenanceBusy as exc:
                    observation(store, key, status='waiting', reason=str(exc))
                # At most one request per worker tick; the next tick re-reads state.
                break
    except patch_admission.CodeBusy as exc:
        logger.info('Calendar task %s waiting: %s', task_id, exc)
    except portalocker.LockException:
        pass
    return 0
