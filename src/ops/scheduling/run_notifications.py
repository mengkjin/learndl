"""Deliver durable run events and recover interrupted operator-stop notifications."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time

import psutil

from src.ops.mail_policy import routine_run
from src.shared.model_update_activity import has_model_update_identity

from .run_store import OPERATOR_STOP_EVENT, RunStore

__all__ = ['deliver_timeout_events']


def _recover_operator_task_events(store: RunStore) -> None:
    """Recover an interrupted Monitor request after its bounded signal wait."""
    now = time.time()
    for run in store.pending_operator_stops():
        if now - run['stop_requested_at'] < 15:
            continue
        try:
            process = psutil.Process(run['pid'])
            exited = process.create_time() != run['process_created'] or process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            exited = True
        except psutil.AccessDenied:
            continue
        store.finish_operator_task(run['id'], now if exited else None)


def _send_operator_stop(sender: Callable[..., bool], event_id: str, event: dict, mail_options: dict) -> bool:
    run = event['run']
    attachments = list(dict.fromkeys(Path(path) for paths in run['operator_crash_logs'].values()
                                     for path in paths if Path(path).is_file()))
    ended = datetime.fromtimestamp(run['finished_at'], timezone.utc).isoformat(timespec='seconds')
    message = (f'Task: {run["task"]}\nPID: {run["pid"]}\n'
               f'Termination confirmed at: {ended}\n{event["detail"]}\n'
               + ('Crash Protector output is attached.' if attachments else 'No Crash Protector output was available.'))
    return sender(f'Task Center - {run["task"]} - Stopped by operator', message,
                  attachments=attachments, confirmation_message='Learndl operator stop alert',
                  queue_on_failure=False, delivery_id=f'watchdog-event:{event_id}', **mail_options)


def deliver_timeout_events(sender: Callable[..., bool], store: RunStore | None = None) -> bool:
    store = store or RunStore()
    from .model_update_notifications import deliver as deliver_model_updates

    _recover_operator_task_events(store)
    success = deliver_model_updates(sender, store)
    with store.connect() as connection:
        rows = connection.execute('SELECT id,body FROM events WHERE sent=0').fetchall()
    for event_id, body in rows:
        event = json.loads(body)
        run = event['run']
        model_update = has_model_update_identity(run)
        if event['kind'] in {'started', 'finished'} and model_update:
            with store.connect() as connection:
                connection.execute('UPDATE events SET sent=-1 WHERE id=?', (event_id,))
            continue
        promotion = run.get('task_kind') == 'model_promotion' or run.get('training_priority') == 'promotion'
        mail_options = ({'recipient': run.get('recipient') or run.get('config', {}).get('recipient')}
                        if run.get('task_kind') == 'rl_experiment' else {})
        if run.get('no_email') and not (model_update and event['kind'] == 'failed'):
            with store.connect() as connection:
                connection.execute('UPDATE events SET sent=-1 WHERE id=?', (event_id,))
            continue
        if event['kind'] == OPERATOR_STOP_EVENT:
            try:
                if not mail_options.get('recipient'):
                    mail_options['archive_only'] = True
                sent = _send_operator_stop(sender, event_id, event, mail_options)
            except Exception:
                sent = False
            if sent:
                with store.connect() as connection:
                    connection.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
            else:
                success = False
            continue
        if run.get('owner') == 'idle_worklist' and event['kind'] == 'configuration_error':
            # Missing schedules have no process/task record or result email.
            try:
                label = 'Model Lifecycle' if promotion else 'Idle Worklist'
                sent = sender(f'Watchdog {label} - configuration error', event['detail'],
                              confirmation_message='Learndl scheduler configuration alert', queue_on_failure=False,
                              delivery_id=f'watchdog-event:{event_id}',
                              **mail_options)
            except Exception:
                sent = False
            if sent:
                with store.connect() as connection:
                    connection.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
            else:
                success = False
            continue
        if run.get('owner') == 'idle_worklist' and event['kind'] == 'finished':
            # Suppress new-policy success mails and errors reported since
            # this event was created; retain the event for audit (sent=-1).
            current = store.get(run['id']) or run
            from .runtime import idle_exit_needs_email
            if not idle_exit_needs_email(store, current):
                with store.connect() as connection:
                    connection.execute('UPDATE events SET sent=-1 WHERE id=?', (event_id,))
                continue
        if run.get('checkpoint_timeout') and event['kind'] == 'terminated':
            from src.ops.tasks.task import TaskDatabase
            from src.ops.maintenance_work import timeout
            try:
                database = TaskDatabase()
                logs = []
                for task_id in store.links(run['id']):
                    if task := database.get_task(task_id):
                        logs.extend(Path(path) for path in task.get_crash_protector())
            except (OSError, sqlite3.Error):
                logs = []
            try:
                timeout(run, run.get('last_checkpoint', {}), crash_logs=list(dict.fromkeys(logs)))
            except (OSError, sqlite3.Error):
                success = False
            else:
                with store.connect() as connection:
                    connection.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
            continue
        if 'nightly_slot' in run and event['kind'] == 'terminated':
            from src.ops.maintenance_nights import interrupted
            if interrupted(run['nightly_slot'], event['detail'], run_id=run['id']):
                with store.connect() as connection:
                    connection.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
                continue
        from src.ops.tasks.task import TaskDatabase
        database = TaskDatabase()
        attachments = []
        for task_id in store.links(run['id']):
            task = database.get_task(task_id)
            if task:
                attachments.extend(Path(path) for path in task.exit_files or [] if Path(path).is_file())
                attachments.extend(Path(path) for path in task.get_crash_protector() if Path(path).is_file())
        from .notification_content import training_event
        current = run
        details, recovery = {}, {}
        if run.get('owner') == 'idle_worklist':
            from .recovery import evidence, recovery_plan
            from .idle_worklist import settings
            current = store.get(run['id']) or run
            details = evidence(store, run['id'])
            if current.get('phase') not in {'queued', 'starting', 'running', 'deferred'}:
                recovery = recovery_plan(store, current, settings())
        title, message, production_batch = training_event(event, promotion, current, details, recovery)
        # Freeze dynamic elapsed/recovery text on the first attempt. A durable
        # delivery ID must refer to the same payload on every subsequent retry.
        if 'delivery_message' not in event:
            event['delivery_message'] = message
            with store.connect() as connection:
                connection.execute('UPDATE events SET body=? WHERE id=?', (json.dumps(event), event_id))
        message = event['delivery_message']
        if not mail_options.get('recipient') and routine_run(event['kind'], run, current, details):
            mail_options['archive_only'] = True
        if sender(title, message,
                  attachments=list(dict.fromkeys(attachments)),
                  confirmation_message='Learndl production training' if production_batch else 'Learndl timeout alert',
                  queue_on_failure=False, delivery_id=f'watchdog-event:{event_id}', **mail_options):
            with store.connect() as connection:
                connection.execute('UPDATE events SET sent=1 WHERE id=?', (event_id,))
        else:
            success = False
    return success
