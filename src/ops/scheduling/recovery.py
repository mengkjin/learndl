"""Bounded abnormal-exit recovery with optional, identity-bound OOM diagnostics."""
from __future__ import annotations

__all__ = [
    'RECOVERABLE_EXITS',
    'evidence',
    'record',
    'stop_post',
    'child_progress',
    'script_result',
    'record_calendar_result',
    'calendar_service_unit',
    'calendar_service_allows_skip',
    'exit_reason',
    'recovery_plan',
    'validate_recovery_request',
]

import json
import os
import re
import subprocess
import time

import psutil

from .process_scope import boot_id
from .run_store import RunStore

RECOVERABLE_EXITS = {'oom', 'unknown_exit', 'native_crash', 'reboot'}
_CALENDAR_STOP_GRACE = 120


def evidence(store: RunStore, run_id: str) -> dict:
    with store.connect() as connection:
        row = connection.execute('SELECT data FROM run_evidence WHERE run_id=?', (run_id,)).fetchone()
    return json.loads(row[0]) if row else {}


def record(store: RunStore, run_id: str, **values) -> None:
    # Separate from runs so watchdog/launcher snapshots cannot erase child results.
    with store.connect() as connection:
        connection.execute('BEGIN IMMEDIATE')
        row = connection.execute('SELECT data FROM run_evidence WHERE run_id=?', (run_id,)).fetchone()
        data = json.loads(row[0]) if row else {}
        data.update(values)
        connection.execute('INSERT INTO run_evidence VALUES (?,?) ON CONFLICT(run_id) DO UPDATE SET data=excluded.data',
                           (run_id, json.dumps(data)))


def stop_post(store: RunStore | None = None) -> None:
    """ExecStopPost receives systemd's result for this exact service invocation."""
    invocation = os.environ.get('INVOCATION_ID')
    if not invocation:
        return
    store = store or RunStore()
    current_boot = boot_id()
    values = dict(service_result=os.environ.get('SERVICE_RESULT', 'unknown'),
                  service_exit_code=os.environ.get('EXIT_CODE'), service_exit_status=os.environ.get('EXIT_STATUS'),
                  stop_observed_at=time.time())
    for run in store.owned('idle_worklist'):
        if run.get('invocation_id') != invocation or run.get('boot_id') != current_boot:
            continue
        record(store, run['id'], **values)


def child_progress(run_id: str, training: dict, store: RunStore | None = None) -> None:
    store = store or RunStore()
    run = store.get(run_id)
    if run.get('owner') != 'idle_worklist' or run.get('pid') != os.getpid():
        return
    values = {'training_status': training['status'], 'training_run_id': training['run_id']}
    if training.get('model_path'):
        values['model_path'] = training['model_path']
    record(store, run_id, **values)


def script_result(status: str) -> None:
    """Persist normal script outcomes before SMTP, including setup exceptions."""
    run_id = os.environ.get('LEARNDL_MANAGED_RUN')
    if not run_id or status not in {'Success', 'Error', 'Skipped'}:
        return
    store = RunStore()
    run = store.get(run_id)
    if run.get('owner') == 'idle_worklist' and run.get('pid') == os.getpid():
        record(store, run_id, script_outcome=status.lower())


def record_calendar_result(task: str, status: str, reason: str) -> None:
    """Bind explicit results to the launched calendar script, before sending mail."""
    run_id = os.environ.get('LEARNDL_MANAGED_RUN')
    if not run_id:
        return
    store = RunStore()
    run = store.get(run_id)
    if (run.get('pid') == os.getpid() and run.get('phase') == 'running'
            and run.get('schedule_config', {}).get('entrypoint') == task and 'term_at' not in run):
        record(store, run_id, calendar_result={'status': status, 'reason': reason})


def calendar_service_unit(cgroup: str | None) -> str | None:
    """Identify the actual service launching this run, including deferred work."""
    name = cgroup.rsplit('/', 1)[-1] if cgroup else ''
    if name == 'learndl-deferred.service' or re.fullmatch(r'learndl-(?:schedule|lane)-[a-z][a-z0-9_]*\.service', name):
        return name
    return None


def calendar_service_allows_skip(store: RunStore, run: dict, observed: dict) -> bool | None:
    """Check the exact service invocation, or await its stop observer while it is still active."""
    scope = run.get('calendar_service_unit') or run.get('cgroup')
    unit = calendar_service_unit(scope)
    invocation = run.get('invocation_id')
    if unit is None:
        return not (scope or invocation or run.get('schedule_config', {}).get('backend') == 'systemd')
    current_boot = boot_id()
    runner = run.get('runner_pid')
    if (not current_boot or run.get('boot_id') != current_boot or type(runner) is not int or runner <= 0
            or not isinstance(invocation, str) or not re.fullmatch(r'[0-9a-f]{32}', invocation)):
        return False

    identity = {'Id': unit, 'InvocationID': invocation}
    stop = observed.get('calendar_stop_post')
    receipt = observed.get('calendar_service_exit')
    if stop is None and receipt is None:
        fields = (*identity, 'ExecMainPID', 'ActiveState', 'SubState', 'Result', 'ExecMainCode', 'ExecMainStatus',
                  'ExecMainExitTimestampMonotonic')
        try:
            result = subprocess.run(['systemctl', '--system', 'show', '--no-pager',
                                     '--property=' + ','.join(fields), '--', unit],
                                    capture_output=True, text=True, timeout=2)
        except (OSError, subprocess.SubprocessError):
            result = None
        # A minute tick can replace systemctl's current invocation during this read.
        stop = evidence(store, run['id']).get('calendar_stop_post')
        if result is not None and not result.returncode:
            receipt = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            receipt['boot_id'] = current_boot
    if stop is not None:
        return (isinstance(stop, dict) and stop.get('boot_id') == current_boot
                and all(stop.get(key) == value for key, value in identity.items())
                and stop.get('service_result') == 'success' and stop.get('service_exit_code') == 'exited'
                and stop.get('service_exit_status') == '0')
    if not isinstance(receipt, dict):
        now = time.time()
        waiting = observed.get('calendar_service_wait_since')
        if waiting is None:
            record(store, run['id'], calendar_service_wait_since=now)
            return None
        return None if now - waiting < _CALENDAR_STOP_GRACE else False
    if receipt.get('boot_id') != current_boot or any(receipt.get(key) != value for key, value in identity.items()):
        return False
    if receipt.get('ActiveState') in ('activating', 'active', 'deactivating'):
        return None
    exited = receipt.get('ExecMainExitTimestampMonotonic', '')
    if (receipt.get('ExecMainPID') != str(runner) or receipt.get('ActiveState') not in ('inactive', 'failed')
            or not isinstance(exited, str) or not exited.isdecimal() or int(exited) <= 0):
        return False
    if 'calendar_service_exit' not in observed:
        record(store, run['id'], calendar_service_exit=receipt)
    return (receipt.get('ActiveState') == 'inactive' and receipt.get('SubState') == 'dead'
            and receipt.get('Result') == 'success' and receipt.get('ExecMainCode') == str(os.CLD_EXITED)
            and receipt.get('ExecMainStatus') == '0')


def exit_reason(store: RunStore, run: dict) -> str:
    data = evidence(store, run['id'])
    if 'term_at' in run:
        return 'watchdog_timeout'
    code = run.get('returncode')
    # Explicit INT/TERM always wins, including after an earlier child error.
    if code in (-2, -15, 130, 143) or (
            data.get('service_exit_code') == 'killed' and
            data.get('service_exit_status') in ('TERM', 'INT', 'SIGTERM', 'SIGINT', '15', '2')) or (
            data.get('service_exit_code') == 'exited' and data.get('service_exit_status') in ('130', '143')):
        return 'interrupted'
    if data.get('script_outcome') == 'waiting_for_model_input' or (
            data.get('input_issues') and data.get('script_outcome') in ('blocked', 'deferred', 'superseded')):
        return 'model_inputs_blocked'
    if data.get('script_outcome') == 'error' or data.get('training_status') == 'failed':
        return 'script_error'
    if data.get('script_outcome') == 'skipped' and run.get('returncode') == 0:
        return 'skipped'
    if data.get('script_outcome') == 'success' or data.get('training_status') == 'success' or run.get('returncode') == 0:
        return 'success'
    if data.get('script_outcome') == 'interrupted' or data.get('training_status') == 'interrupted':
        return 'interrupted'
    if code in (None, 75) and data.get('script_outcome') == 'maintenance_paused':
        return 'maintenance_pause'
    if code is not None and code > 0:
        return 'script_error'
    if run.get('boot_id') and run['boot_id'] != boot_id():
        return 'reboot'
    if code is not None and code < 0 and code != -9:
        return 'native_crash'
    if data.get('service_result') == 'oom-kill':
        return 'oom'
    return 'unknown_exit'


def _non_production_update(run: dict) -> bool:
    kind = run.get('task_kind')
    return kind == 'non_production_model_update' or (
        kind == 'maintenance_resume' and run.get('training_priority') == 'non_production')


def _recoverable_exit(run: dict, reason: str) -> bool:
    return reason in RECOVERABLE_EXITS or (_non_production_update(run) and reason == 'script_error')


def recovery_plan(store: RunStore, run: dict, options: dict, *, now: float | None = None) -> dict:
    if run.get('suppress_auto_recovery') or run.get('installation_stop'):
        return dict(retry=False, recovery_status='Stopped for installation; manual recovery required')
    if run.get('task_kind') == 'rl_experiment':
        return dict(retry=False, recovery_status='RL attempts require a committed configuration/rerun_mark change or a new explicit resume request')
    if (run.get('task_kind') == 'maintenance_resume' and not run.get('revisions')
            and run.get('training_priority') != 'promotion' and not _non_production_update(run)):
        return dict(retry=False, recovery_status='Standalone training requires manual recovery after an abnormal exit')
    now = time.time() if now is None else now
    reason = exit_reason(store, run)
    count = int(run.get('retry_index', 0))
    result = {'exit_reason': reason, 'retry': False, 'attempted_retries': count,
              'max_retries': options.get('recovery_max_retries', 3)}
    if not _recoverable_exit(run, reason):
        return dict(result, recovery_status='exit is not eligible for automatic recovery')
    if not options.get('recovery_enabled', True):
        return dict(result, recovery_status='abnormal-exit recovery disabled')
    if count >= options.get('recovery_max_retries', 3):
        return dict(result, recovery_status='retry limit reached')
    previous = evidence(store, run['id']).get('recovery', {})
    due = previous.get('retry_not_before')
    if due is None:
        due = run.get('finished_at', now) + options.get('recovery_delay_seconds', 900)
    result.update(parent_run_id=run['id'], retry_index=count + 1, retry_not_before=due)
    if now < due:
        return dict(result, recovery_status='cooldown')
    try:
        memory = psutil.virtual_memory()
        available = memory.available / memory.total * 100
    except (OSError, ValueError, ZeroDivisionError):
        return dict(result, recovery_status='system memory unavailable')
    if available < options.get('recovery_min_available_memory_percent', 20):
        return dict(result, recovery_status='system memory busy')
    return dict(result, retry=True, recovery_status='ready')


def validate_recovery_request(store: RunStore, request: dict, task: str, version: str) -> None:
    """Validate retry identity; directory discovery belongs to the trainer."""
    parent = store.get(request.get('parent_run_id', ''))
    if (request.get('pid') != os.getpid() or request.get('task') != task or request.get('version') != version
            or parent.get('suppress_auto_recovery') or parent.get('installation_stop')
            or parent.get('task') != task or parent.get('version') != version
            or not _recoverable_exit(parent, exit_reason(store, parent))):
        raise RuntimeError('Abnormal-exit recovery identity/configuration changed')


if __name__ == '__main__':
    stop_post()
