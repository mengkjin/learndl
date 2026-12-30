"""Supervise run deadlines, reconcile calendar exits and record terminal events."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sqlite3
import time
from typing import TYPE_CHECKING

import psutil

from src.shared.model_update_activity import has_model_update_identity

from . import process_scope
from .run_store import OPERATOR_STOP_EVENT, RunStore, nightly_hard_deadline, timeout_message

if TYPE_CHECKING:
    from src.ops.tasks.task import TaskItem

__all__ = [
    'CalendarExit', 'calendar_exit', 'pin_crash_logs', 'idle_exit_needs_email',
    'termination_requested', 'timeout_due', 'finish_idle_event', 'inspect_timeouts',
]


def pin_crash_logs(store: RunStore, task: TaskItem) -> list[str]:
    """Keep the same inode so writes through the original handle are captured until exit."""
    key = sha256(task.id.encode()).hexdigest()
    folder = store.path.parent / 'operator_stops' / key
    paths = []
    for raw in task.get_crash_protector():
        source = Path(raw)
        link = folder / source.name
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.link(source, link)
        except FileExistsError:
            pass
        except OSError:
            # Captures may already be closing. The exit handler can find any
            # surviving original and retry the link after the process exits.
            continue
        paths.append(str(link))
    return paths


def idle_exit_needs_email(store: RunStore, run: dict) -> bool:
    """Keep legacy no-script-mail runs covered across a rolling code update."""
    if run['phase'] == 'deferred' or run.get('no_email'):
        return False
    from .recovery import evidence
    if run.get('returncode') == 0 and 'term_at' not in run and evidence(store, run['id']).get('script_outcome') == 'skipped':
        return False
    if run.get('task_kind') in {'rl_experiment', 'nn_metrics_ab', 'factor_sequence'}:
        if (evidence(store, run['id']).get('script_notification_handoff')
                or run['phase'] == 'complete' or run.get('returncode') == 0):
            return False
        with store.connect() as connection:
            return connection.execute('SELECT 1 FROM script_mail WHERE run_id=?', (run['id'],)).fetchone() is None
    # Signals, reboot, launcher failure and watchdog termination are distinct
    # from an ordinary Python failure which the script may already have mailed.
    code = run.get('returncode')
    if code is None and 'term_at' not in run:
        from .recovery import exit_reason
        if exit_reason(store, run) == 'maintenance_pause':
            return False
    if 'term_at' in run or code is None or code < 0:
        return True
    if code == 75:
        return False
    if code == 0 or run['phase'] == 'complete':
        if run.get('script_email_enabled'):
            return False
        # Old workers launched training with email=False. Missing metadata must
        # therefore retain their watchdog result mail unless the script sent it.
        with store.connect() as connection:
            receipt = connection.execute("SELECT 1 FROM script_mail WHERE run_id=? AND outcome='success'",
                                         (run['id'],)).fetchone()
        return receipt is None
    with store.connect() as connection:
        receipt = connection.execute("SELECT 1 FROM script_mail WHERE run_id=? AND outcome='error'",
                                     (run['id'],)).fetchone()
    return receipt is None


def termination_requested() -> bool:
    if os.environ.get('LEARNDL_AUTOFIX_ID'):
        from .maintenance_gate import sandbox_request
        request = sandbox_request()
        if not isinstance(request, dict):
            raise RuntimeError('Invalid autofix execution context')
        marker = Path(request['channel']) / 'terminate.json'
        if marker.exists():
            return json.loads(marker.read_text()).get('nonce') == request['nonce']
        return False
    run_id = os.getenv('LEARNDL_MANAGED_RUN')
    return bool(run_id and 'term_at' in RunStore().get(run_id))


def timeout_due(run: dict, now: float) -> bool:
    if 'term_at' in run:
        return True
    deadline = nightly_hard_deadline(run)
    if deadline is not None:
        return now >= deadline
    if run.get('maintenance_head'):
        from .data_maintenance import expired_checkpoint
        return expired_checkpoint(run)
    if limit := run.get('progress_timeout_seconds'):
        last = run['started_at']
        if run.get('log_path'):
            try:
                last = max(last, Path(run['log_path']).stat().st_mtime)
            except FileNotFoundError:
                pass
        return now - last >= limit
    limit = run.get('timeout_seconds')
    return limit is not None and now - run['started_at'] >= limit


def finish_idle_event(store: RunStore, run: dict, detail: str) -> None:
    if run.get('owner') != 'idle_worklist' or run.get('operator_stop'):
        return
    if run.get('returncode') == 75 and 'term_at' not in run:
        run['phase'] = 'deferred'
        store.put(run)
    if run.get('model_update_work_id'):
        from .model_update_notifications import finish
        from .recovery import evidence

        if has_model_update_identity(run):
            finish(store, run, evidence(store, run['id']), detail)
            return
    if not idle_exit_needs_email(store, run):
        return
    # Preserve the outcome context even if a later manual run replaces worklist state.
    try:
        from .worklist_records import WorklistRecord
        state = WorklistRecord(run['task']).read() if run.get('training_priority') != 'promotion' and run.get('task_kind') not in {
            'rl_experiment', 'nn_metrics_ab', 'factor_sequence', 'model_promotion'
        } else None
        if state and state.get('revisions') == run.get('revisions'):
            run['completion'] = state
    except (OSError, ValueError):
        pass
    store.event(run, 'finished', detail)
    if not run.get('script_email_enabled'):
        # Recover legacy completion mail suppressed by the brief prior policy;
        # sent=1 is never reset, so delivered notifications remain deduplicated.
        with store.connect() as connection:
            connection.execute('UPDATE events SET sent=0 WHERE id=? AND sent=-1',
                               (f'{run["id"]}:finished',))


def _finish_production_event(store: RunStore, run: dict, detail: str) -> None:
    if (run.get('task') == 'production_model_update' and not run.get('operator_stop')
            and ('term_at' in run or run.get('returncode') not in (0, 75))):
        # The script writes the same event for a completed batch, even on a
        # model error. INSERT OR IGNORE preserves that report if it exists.
        store.event(run, 'production_finished', detail)


@dataclass(frozen=True, slots=True)
class CalendarExit:
    code: int
    status: str = ''
    reason: str = ''

    @property
    def queue_state(self) -> str:
        """Classify a completed launch for both calendar queue implementations."""
        if self.status == 'killed':
            return 'killed'
        if self.code == 75:
            return 'queued'
        if self.code != 0:
            return 'failed'
        return 'skipped' if self.status == 'skipped' else 'finished'


def _linked_calendar_skip(store: RunStore, run: dict) -> bool | None:
    """Check the terminal recorder row for the exact managed script execution."""
    links = store.links(run['id'])
    if len(links) != 1:
        return False

    from src.ops.tasks.database import TaskDatabase
    from src.ops.tasks.readonly_sqlite import read_rows
    from src.proj.util.script.task_journal import read_journal

    try:
        pending = read_journal(links[0], 'completion')
        matched = read_rows(TaskDatabase.get_db_path(), """
            SELECT 1 FROM task_records
            WHERE task_id = ? AND pid = ? AND start_time >= ? AND end_time >= start_time
              AND status = 'skipped' AND exit_code = 0
        """, (links[0], run.get('pid'), run.get('started_at')), strict=True)
    except (OSError, sqlite3.Error):
        return None
    if matched:
        return True
    return None if pending.get('status') == 'skipped' and pending.get('exit_code') == 0 else False


def calendar_exit(store: RunStore, run: dict) -> CalendarExit:
    """Resolve the script result against the supervisor's observed process exit."""
    from .recovery import calendar_service_allows_skip, evidence

    code = run.get('returncode')
    if 'term_at' in run:
        code = 1 if code is None else code
        return CalendarExit(128 - code if code < 0 else code, 'killed', timeout_message(run))
    if code is not None and code < 0:
        return CalendarExit(128 - code, 'killed' if code in (-2, -9, -15) else '')
    observed = evidence(store, run['id'])
    result = observed.get('calendar_result', {})
    if code is None:
        if (result.get('status') == 'Skipped' and not process_scope.previous_boot(run)
                and not (run.get('operator_stop') or run.get('installation_stop'))
                and observed.get('service_result') in (None, 'success')
                and observed.get('service_exit_code') in (None, 'exited')
                and observed.get('service_exit_status') in (None, '0')
                and observed.get('script_outcome') not in ('error', 'interrupted')):
            linked = _linked_calendar_skip(store, run)
            if linked is None:
                return CalendarExit(1, 'awaiting_calendar_evidence')
            if not linked:
                return CalendarExit(1)
            service_exit = calendar_service_allows_skip(store, run, observed)
            if service_exit is None:
                return CalendarExit(1, 'awaiting_calendar_evidence')
            if service_exit:
                # Reconcile the calendar outcome without inventing an observed return code.
                return CalendarExit(0, 'skipped', result.get('reason', ''))
        return CalendarExit(1)
    status = {(0, 'Success'): 'complete', (0, 'Skipped'): 'skipped',
              (1, 'Error'): 'error', (75, 'Paused'): 'paused'}.get((code, result.get('status')), '')
    return CalendarExit(code, status, result.get('reason', '') if status else '')


def _settle_recovered_skip(store: RunStore, run_id: str, reason: str, now: float) -> None:
    """Accept a recovered skip only while the latest supervisor state is unresolved."""
    with store.connect() as connection:
        connection.execute('BEGIN IMMEDIATE')
        row = connection.execute('SELECT data FROM runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            return
        current = json.loads(row[0])
        stop = connection.execute('SELECT 1 FROM installation_stops WHERE id=?', (run_id,)).fetchone()
        if (stop or current.get('phase') != 'running' or 'term_at' in current
                or current.get('returncode') is not None):
            return  # The next pass will settle the explicit stop or newly observed exit.
        current.update(phase='skipped', finished_at=current.get('finished_at', now))
        if reason:
            current['result_reason'] = reason
        connection.execute('UPDATE runs SET data=? WHERE id=?', (json.dumps(current), run_id))


def inspect_timeouts(store: RunStore | None = None, *, now: float | None = None,
                     run_id: str | None = None) -> dict:
    store = store or RunStore()
    now = time.time() if now is None else now
    checked = 0
    for run in store.active():
        if run_id is not None and run['id'] != run_id:
            continue
        if run['phase'] == 'starting':
            # No child exists until runner has persisted its identity. A
            # crashed launcher before that point cannot be safely signalled.
            if now - run['started_at'] > 60:
                run.update(phase='error', finished_at=now)
                _finish_production_event(store, run, 'Launcher exited before registering a child.')
                store.put(run)
                finish_idle_event(store, run, 'Launcher exited before registering a child.')
            continue
        checked += 1
        if run.get('owner') == 'idle_worklist':
            store.event(run, 'started', 'Automatic schedule process started.')
        try:
            processes = process_scope.members(run)
            if not processes:
                if run.get('returncode') is None:
                    if run.get('runner_pid') and not process_scope.previous_boot(run):
                        try:
                            runner = psutil.Process(run['runner_pid'])
                            if abs(runner.create_time() - run['runner_created']) < .01 and runner.status() != psutil.STATUS_ZOMBIE:
                                continue  # Let the live runner persist the actual exit code.
                        except psutil.NoSuchProcess:
                            pass
                    # The runner may have committed its exit before disappearing.
                    run = store.get(run['id'])
                    if run.get('phase') not in {'running', 'terminating', 'finalizing'}:
                        continue
                result = calendar_exit(store, run) if run.get('schedule_config') else None
                if result and result.status == 'awaiting_calendar_evidence':
                    continue
                if result and result.status == 'skipped' and run.get('returncode') is None:
                    _settle_recovered_skip(store, run['id'], result.reason, now)
                    continue
                timed_out = 'term_at' in run
                phase = (result.status if result else '') or ('complete' if run.get('returncode') == 0 else 'error')
                run.update(phase='finalizing' if timed_out else phase, finished_at=run.get('finished_at', now))
                if result and result.reason:
                    run['result_reason'] = result.reason
                detail = timeout_message(run) if timed_out else (
                    f'Process exited without a batch summary. Return code: {run.get("returncode", "unavailable")}.')
                _finish_production_event(store, run, detail)
                store.put(run)
                if timed_out:
                    from src.ops.tasks.task import TaskDatabase
                    database = TaskDatabase()
                    operator_logs = run.get('operator_crash_pins', {}).copy()
                    for task_id in store.links(run['id']):
                        task = database.get_task(task_id)
                        if task is None or (task.pid != run['pid'] and not task.is_running):
                            continue
                        updates = {
                            'status': 'killed', 'end_time': run['finished_at'], 'exit_code': -9 if run.get('kill_at') else -15,
                            'exit_error': timeout_message(run),
                        }
                        if run.get('operator_stop'):
                            paths = list(dict.fromkeys([*operator_logs.get(task_id, []), *pin_crash_logs(store, task)]))
                            operator_logs[task_id] = paths
                            updates['exit_files'] = list(dict.fromkeys([*paths, *(task.exit_files or [])]))
                        database.update_task(task_id, backend_updated=True, **updates)
                    run['phase'] = 'killed'
                    if run.get('operator_stop'):
                        run['operator_crash_logs'] = operator_logs
                        store.event(run, OPERATOR_STOP_EVENT, timeout_message(run))
                    elif run.get('owner') != 'idle_worklist' and run.get('task') != 'production_model_update':
                        store.event(run, 'terminated', timeout_message(run)+'; verified session processes have exited.')
                    store.put(run)
                finish_idle_event(store, run, f'Process finished: {run["phase"]}; returncode={run.get("returncode", "unavailable (abnormal exit)")}.')
                continue
            if not timeout_due(run, now):
                continue
            if 'term_at' not in run:
                if run.get('maintenance_head'):
                    from .data_maintenance import record_timeout, timeout_checkpoint
                    run['checkpoint_timeout'] = True
                    run['last_checkpoint'] = timeout_checkpoint(run['id'])
                run.update(phase='terminating', term_at=now)
                store.put(run)  # Persist intent before sending any signal.
                if run.get('checkpoint_timeout'):
                    try:
                        record_timeout(run)
                    except OSError:
                        # RunStore is the fallback quarantine authority. UI
                        # state and notification delivery must not delay signals.
                        pass
            deadline = nightly_hard_deadline(run)
            hard_timeout = deadline is not None and now >= deadline
            if not hard_timeout and now - run['term_at'] < 30:
                process_scope.signal_members(run, processes, signal.SIGTERM)
            else:
                run['kill_at'] = run.get('kill_at', now)
                store.put(run)
                process_scope.signal_members(run, processes, signal.SIGKILL)
                if now - run['kill_at'] >= 60:
                    store.event(run, 'failed', 'SIGKILL sent but processes are still present; will retry.')
        except (psutil.Error, OSError, RuntimeError) as exc:
            if timeout_due(run, now):
                store.event(run, 'failed', f'Timeout termination could not be verified/completed: {exc}')
    if run_id is not None:
        return {'checked_runs': checked}
    # Repair event persistence after a crash between storing state and inserting mail.
    for run in store.owned('idle_worklist'):
        if run.get('pid'):
            store.event(dict(run, phase='running'), 'started', 'Automatic schedule process started.')
        if run['phase'] in {'complete', 'error', 'killed', 'deferred'} and run.get('started_at'):
            finish_idle_event(store, run, f'Process finished: {run["phase"]}; returncode={run.get("returncode", "unavailable (abnormal exit)")}.')
    return {'checked_runs': checked}
