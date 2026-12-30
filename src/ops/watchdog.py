"""System watchdog and extensible short-maintenance runner.

The systemd timer invokes this module once per minute. Individual jobs keep
their own intervals in the durable watchdog state, so adding a small periodic
maintenance operation does not require another cron entry, shell script, or
systemd unit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol, TYPE_CHECKING
from uuid import uuid4

from src.ops.tasks.task import TaskDatabase, TaskItem
from src.shared.model_update_activity import AutomaticUpdateWaiting
from src.proj import MACHINE, PATH, Logger
from src.proj.util.script.script_lock import ScriptLock

if TYPE_CHECKING:
    from src.ops.tasks.output import OutputStore

__all__ = [
    'WatchdogJob', 'JobResult', 'default_jobs', 'run_watchdog', 'main',
    'STATE_VERSION', 'TASK_LIFECYCLE_INTERVAL', 'UNIT_PROBE_INTERVAL', 'MONITOR_CACHE_INTERVAL',
    'MAX_CACHE_SOURCES_PER_RUN', 'MAX_CACHE_SECONDS_PER_RUN',
]

STATE_VERSION = 2
TASK_LIFECYCLE_INTERVAL = 60
UNIT_PROBE_INTERVAL = 60
MONITOR_CACHE_INTERVAL = 15 * 60
MAX_CACHE_SOURCES_PER_RUN = 20
MAX_CACHE_SECONDS_PER_RUN = 20
_UNIT_NAME = re.compile(r'^[A-Za-z0-9_.@:-]+$')


class _TaskRepository(Protocol):
    def reconcile_stopped_tasks(self) -> dict[str, dict[str, Any]]: ...
    def get_task(self, task_id: str) -> TaskItem | None: ...
    def get_killed_tasks_since(self, since: float) -> list[TaskItem]: ...
    def recovered_crash_logs_due(self) -> list[tuple[str, Path]]: ...
    def prune_recovered_crash_logs(self, *, cached_paths: set[Path]) -> list[Path]: ...


@dataclass(frozen=True)
class JobResult:
    """Bounded, JSON-safe result returned by one watchdog job."""

    stats: dict[str, object] = field(default_factory=dict)
    pending_tasks: frozenset[str] = frozenset()
    unit_failures: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class WatchdogJob:
    """A small idempotent task scheduled by the one-minute watchdog runner."""

    name: str
    interval_seconds: int
    runner: Callable[['_WatchdogContext'], JobResult]


@dataclass
class _WatchdogContext:
    task_db: _TaskRepository
    cache: OutputStore
    units: Sequence[str]
    previous_check: float
    unit_checker: Callable[[str], tuple[bool, str]]
    maintenance: dict[str, Any] = field(default_factory=dict)
    idle_dispatch_result: JobResult | None = None


def _default_state_path() -> Path:
    return PATH.runtime / 'task_watchdog' / 'state.json'


def _load_state(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        value = {}
    state = value if isinstance(value, dict) else {}
    alerts = state.get('alerts')
    if not isinstance(alerts, dict):
        alerts = {
            'pending_tasks': state.pop('pending_tasks', []),
            'unit_alerted': state.pop('unit_alerted', {}),
            'last_check_unix': state.pop('last_check_unix', None),
        }
    alerts.setdefault('pending_tasks', [])
    alerts.setdefault('unit_alerted', {})
    state['alerts'] = alerts
    state['jobs'] = state.get('jobs') if isinstance(state.get('jobs'), dict) else {}
    state['version'] = STATE_VERSION
    return state


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def _unit_names(values: Sequence[str] | None = None) -> list[str]:
    if values is None:
        values = re.split(r'[\s,]+', os.getenv('LEARNDL_WATCHDOG_UNITS', ''))
    names = list(dict.fromkeys(value.strip() for value in values if value.strip()))
    invalid = [name for name in names if not _UNIT_NAME.fullmatch(name)]
    if invalid:
        raise ValueError(f'Invalid systemd unit name(s): {invalid}')
    return names


def _check_unit(unit: str) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            ['systemctl', 'is-active', unit], capture_output=True, text=True,
            timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f'check failed: {exc!r}'
    status = result.stdout.strip() or result.stderr.strip() or f'exit {result.returncode}'
    return result.returncode == 0 and status == 'active', status


def _run_task_lifecycle(context: _WatchdogContext) -> JobResult:
    """Reconcile stale records and alert only on unexpected termination.

    ``BackendTaskRecorder`` owns normal Python exception handling: it records
    those runs as ``error`` and the script's existing error-email path reports
    them.  Including ``error`` here would turn one application failure into a
    second watchdog email.  The watchdog is therefore deliberately limited to
    lifecycle loss (``killed``), where no orderly recorder completion occurred.
    """
    changed = context.task_db.reconcile_stopped_tasks()
    pending = {
        task_id for task_id, update in changed.items()
        if update.get('status') == 'killed'
    }
    pending.update(task.id for task in context.task_db.get_killed_tasks_since(context.previous_check))
    # CLI reconstructions have their own durable outbox for both exceptions and
    # external kills. Do not send a second generic killed-task email.
    pending = {task_id for task_id in pending
               if (task := context.task_db.get_task(task_id)) is None or task.source not in {'cli-reconstruct', 'autofix'}}
    from src.ops.scheduling.run_store import timeout_task_ids
    pending.difference_update(timeout_task_ids())
    return JobResult(
        stats={'reconciled_count': len(changed), 'reconciled_task_ids': sorted(changed)},
        pending_tasks=frozenset(pending),
    )


def _run_cuda_health(context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.cuda_health import observe
    return JobResult(stats=observe())


def _run_unit_probe(context: _WatchdogContext) -> JobResult:
    failures: list[tuple[str, str]] = []
    for unit in context.units:
        active, status = context.unit_checker(unit)
        if not active:
            failures.append((unit, status))
    return JobResult(stats={'checked_units': len(context.units)}, unit_failures=tuple(failures))


def _run_task_monitor_cache(context: _WatchdogContext) -> JobResult:
    due = context.task_db.recovered_crash_logs_due()
    started_at = time.monotonic()
    cached_paths: set[Path] = set()
    failures: list[str] = []
    handled = 0
    for task_id, path in due:
        options = context.maintenance.get('jobs', {}).get('task_monitor_cache', {})
        if handled >= options.get('max_sources', MAX_CACHE_SOURCES_PER_RUN) or time.monotonic() - started_at >= options.get('max_seconds', MAX_CACHE_SECONDS_PER_RUN):
            break
        handled += 1
        try:
            if context.cache.ensure_both(task_id, path):
                cached_paths.add(path)
            else:
                failures.append(str(path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f'{path}: {exc}')
    removed = context.task_db.prune_recovered_crash_logs(cached_paths=cached_paths)
    cleanup = context.cache.cleanup()
    return JobResult(stats={
        'due_crash_logs': len(due),
        'handled_crash_logs': handled,
        'deferred_crash_logs': max(0, len(due) - handled),
        'prewarmed_crash_logs': len(cached_paths),
        'removed_crash_logs': len(removed),
        'cache_failures': failures,
        'cache_cleanup': cleanup,
    })


def _run_email_outbox(context: _WatchdogContext) -> JobResult:
    from src.proj.util.web.emailer import Email
    from src.ops.artifact_exchange.mail_spool import deliver_pending

    if MACHINE.cuda_server and MACHINE.updatable:
        from src.ops.scheduling.model_update_health import (
            inspect_health, read_health, refresh_dependencies,
        )
        from src.ops.scheduling.config import installed_config
        from src.ops.scheduling.model_update_notifications import model_update_warnings

        try:
            health = read_health()
            if health.get('weekly_error') and time.time() - health.get('weekly_attempt_at', 0) >= 3600:
                refresh_dependencies(weekly=True)
            if time.time() - health.get('drift_checked_at', 0) >= 300:
                try:
                    inspect_health(refresh_alerts=True)
                except AutomaticUpdateWaiting as exc:
                    Logger.warning(str(exc))
            health = read_health()
            if config := installed_config():
                model_update_warnings(health, host=config['host'], timezone=config['timezone'])
        except Exception as exc:
            Logger.warning(f'Model update warning inspection failed: {exc}')
    try:
        stats = Email.retry_pending()
    finally:
        archive = deliver_pending(PATH.email_outbox)
    return JobResult(stats=stats | {'mail_archive': archive})


def _run_task_timeouts(context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.runtime import inspect_timeouts
    return JobResult(stats=inspect_timeouts())


def _run_autofix(context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.autofix import tick, deliver
    from src.ops.scheduling.maintenance_gate import configured
    from src.proj.util.web.emailer import Email
    try:
        if not configured():
            return JobResult(stats={'status': 'not installed; run scheduling plan/apply'})
        stats = tick()
        from src.ops.scheduling.priority import enabled
        if not enabled():
            stats['notifications_delivered'] = deliver(Email.send)
    except Exception as exc:
        from src.ops.scheduling.autofix import control_failure
        from src.ops.scheduling.priority import enabled
        if enabled():
            from src.ops.scheduling.watchdog_notices import control_error
            control_error(exc)
        else:
            control_failure(exc, Email.send)
        raise
    return JobResult(stats=stats)


def _run_idle_worklist(context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.idle_worklist import dispatch
    # Both job names feed one arbiter; never scan/dispatch twice in one tick.
    if context.idle_dispatch_result is None:
        context.idle_dispatch_result = JobResult(stats=dispatch(context.maintenance['jobs'].get('idle_worklist', {})))
    return context.idle_dispatch_result


def _run_git_auto_update(context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.git_update import check_and_update
    return JobResult(stats=check_and_update(context.maintenance['jobs'].get('git_auto_update', {})))


def _run_cli_recovery(context: _WatchdogContext) -> JobResult:
    from src.ops.cli_recovery import tick
    return JobResult(stats=tick())


def _run_baidu_backup(_context: _WatchdogContext) -> JobResult:
    from src.ops.scheduling.backup_service import backup_status

    stats = backup_status()
    remote = stats.get('remote', {})
    failure = stats.get('error') if stats.get('failures', 0) >= 3 else None
    if remote.get('credential_expires_soon'):
        failure = 'Baidu Backup OAuth credential expires within 24 hours'
    return JobResult(stats=stats, unit_failures=(('learndl-baidu-backup.service', failure),) if failure else ())


def default_jobs(maintenance: dict | None = None) -> tuple[WatchdogJob, ...]:
    """Return the registry; future short maintenance belongs here."""
    defaults = (
        WatchdogJob('email_outbox', 60, _run_email_outbox),
        WatchdogJob('task_timeouts', TASK_LIFECYCLE_INTERVAL, _run_task_timeouts),
        WatchdogJob('task_lifecycle', TASK_LIFECYCLE_INTERVAL, _run_task_lifecycle),
        WatchdogJob('cuda_health', 60, _run_cuda_health),
        WatchdogJob('systemd_unit_probe', UNIT_PROBE_INTERVAL, _run_unit_probe),
        WatchdogJob('task_monitor_cache', MONITOR_CACHE_INTERVAL, _run_task_monitor_cache),
        WatchdogJob('cli_recovery', UNIT_PROBE_INTERVAL, _run_cli_recovery),
    )
    if maintenance is None:
        return defaults
    registry = {job.name: job.runner for job in defaults}
    registry['git_auto_update'] = _run_git_auto_update
    registry['autofix'] = _run_autofix
    registry['baidu_backup'] = _run_baidu_backup
    registry['idle_worklist'] = _run_idle_worklist
    registry['non_production_model_update'] = _run_idle_worklist
    registry['rl_experiment'] = _run_idle_worklist
    options = dict(maintenance['jobs'])
    # A code update can precede reinstalling the scheduling snapshot. Recovery
    # is still opt-in through Hub registration; preserve an explicit disable.
    if options:  # An explicitly empty registry continues to mean "disable all".
        if MACHINE.cuda_server:
            options.setdefault('cuda_health', {'enabled': True, 'interval_seconds': 60})
        options.setdefault('email_outbox', {'enabled': True, 'interval_seconds': 60})
        options.setdefault('cli_recovery', {'enabled': True, 'interval_seconds': UNIT_PROBE_INTERVAL})
    return tuple(WatchdogJob(name, options[name]['interval_seconds'], registry[name])
                 for name in registry if options.get(name, {}).get('enabled', False))


def _job_due(job_state: dict[str, Any], interval_seconds: int, now: float) -> bool:
    try:
        last_success = float(job_state.get('last_attempt_completed_at', job_state.get('last_success_at', 0)))
    except (TypeError, ValueError):
        return True
    return now - last_success >= interval_seconds


def _record_job(
    state: dict[str, Any], job: WatchdogJob, *, started_at: float, result: JobResult | None,
    finished_at: float, error: Exception | None = None,
) -> None:
    job_state = state['jobs'].setdefault(job.name, {})
    job_state.update({
        'last_started_at': started_at,
        'last_finished_at': finished_at,
        'duration_seconds': max(0.0, finished_at - started_at),
    })
    if error is None and result is not None:
        job_state.update({'last_success_at': finished_at, 'last_error': None, 'stats': result.stats})
    elif error is not None:
        job_state['last_error'] = f'{type(error).__name__}: {error}'


def _task_description(task_id: str, task: TaskItem | None) -> tuple[str, list[Path]]:
    if task is None:
        return f'Task {task_id}: record unavailable', []
    lines = [
        f'Task: {task_id}',
        f'Script: {task.script}',
        f'Command: {task.cmd}',
        f'PID: {task.pid}',
        f'Status: {task.status}',
        f'Started: {datetime.fromtimestamp(task.start_time).astimezone().isoformat() if task.start_time else "unknown"}',
        f'Error: {task.exit_error or "none recorded"}',
    ]
    attachments = [Path(path) for path in task.exit_files or [] if Path(path).is_file()]
    return '\n'.join(lines), attachments


def _alert_batches(alerts: dict) -> list[dict]:
    batches = alerts.setdefault('delivery_batches', [])
    # Existing installations may have one frozen batch with partial SMTP receipts.
    if batch := alerts.pop('delivery_batch', None):
        batches.insert(0, batch)
    return batches


def _reset_unit_alert(alerts: dict, unit: str) -> None:
    alerts['unit_alerted'][unit] = False
    generations = alerts.setdefault('unit_generations', {})
    generation = generations.get(unit, 0)
    pending = alerts.get('pending_units', [])
    if (any(batch['units'].get(unit) == generation for batch in _alert_batches(alerts))
            or any(event['unit'] == unit and event['generation'] == generation for event in pending)):
        generations[unit] = generation + 1


def _remember_unit_failures(alerts: dict, failures: Sequence[tuple[str, str]]) -> None:
    pending = alerts.setdefault('pending_units', [])
    seen = {(event['unit'], event['generation']) for event in pending}
    for batch in _alert_batches(alerts):
        seen.update(batch['units'].items())
    for unit, status in failures:
        generation = alerts.get('unit_generations', {}).get(unit, 0)
        if not alerts['unit_alerted'].get(unit, False) and (unit, generation) not in seen:
            pending.append({'unit': unit, 'status': status, 'generation': generation})
            seen.add((unit, generation))


def _freeze_alert_batch(task_db: _TaskRepository, pending_tasks: set[str], new_unit_failures: list[dict],
                        state_path: Path) -> dict:
    sections: list[str] = []
    attachments: list[Path] = []
    for task_id in sorted(pending_tasks):
        description, task_attachments = _task_description(task_id, task_db.get_task(task_id))
        sections.append(description)
        attachments.extend(task_attachments)
    for event in new_unit_failures:
        sections.append(f'Systemd unit: {event["unit"]}\nStatus: {event["status"]}')
    body = '\n\n'.join([
        'The Learndl watchdog detected services or scripts that stopped unexpectedly.',
        *sections,
        f'Watchdog host: {MACHINE.name}',
        f'Watchdog state: {state_path}',
    ])
    batch_id = uuid4().hex
    parent = state_path.parent / 'alert-attachments'
    parent.mkdir(parents=True, exist_ok=True)
    frozen = []
    with TemporaryDirectory(dir=parent, prefix='.stage-') as directory:
        stage = Path(directory) / batch_id
        stage.mkdir()
        for index, source in enumerate(dict.fromkeys(attachments)):
            target = stage / str(index) / source.name
            target.parent.mkdir()
            try:
                shutil.copyfile(source, target)
            except OSError as error:
                body += f'\nWarning: Attachment skipped: {source} ({error})'
            else:
                frozen.append(str(parent / batch_id / target.relative_to(stage)))
        stage.rename(parent / batch_id)
    return {
        'id': batch_id, 'title': f'Watchdog Alert - {len(pending_tasks) + len(new_unit_failures)} Learndl failure(s)',
        'body': body, 'attachments': frozen, 'tasks': sorted(pending_tasks),
        'units': {event['unit']: event['generation'] for event in new_unit_failures},
    }


def _deliver_alert_batch(batch: dict, email_sender: Callable[..., bool] | None, *, attempt_smtp: bool) -> bool:
    """Retain each notification independently and resume SMTP with its original delivery ID."""
    from src.proj.util.web.emailer import Email
    from src.proj.util.web.mail_notifications import publisher_wants_mail

    key = 'watchdog-alert:' + batch['id']
    attachments = [Path(path) for path in batch['attachments']]
    if email_sender is not None and email_sender != Email.send:
        return attempt_smtp and email_sender(
            batch['title'], batch['body'], attachments=attachments, queue_on_failure=False,
            confirmation_message='Learndl watchdog alert', delivery_id=key)

    if not batch.get('retained') and not (MACHINE.emailable or publisher_wants_mail()):
        return False
    smtp = batch.setdefault('smtp_required', MACHINE.emailable)
    message = None
    if not batch.get('retained'):
        message = Email.message(batch['title'], batch['body'], attachments=attachments,
                                local_only=not (smtp and MACHINE.emailable))
        batch['retained'] = bool(Email.retain_notification(message, notification_id=key, smtp=smtp))
    if smtp and not batch.get('smtp_sent') and attempt_smtp and MACHINE.emailable:
        if message is None:
            message = Email.message(batch['title'], batch['body'], attachments=attachments)
        batch['smtp_sent'] = Email.send_with_smtplib(
            message, confirmation_message='Learndl watchdog alert', delivery_id=key, archive=False)
    if batch.get('retained') and smtp and 'smtp_sent' in batch and (attempt_smtp or message is not None):
        Email.record_notification_smtp(key, 'sent' if batch['smtp_sent'] else 'pending')
    return bool(batch.get('retained') and (not smtp or batch.get('smtp_sent')))


def _deliver_alerts(
    *, task_db: _TaskRepository, state: dict[str, Any], unit_failures: Sequence[tuple[str, str]],
    state_path: Path, email_sender: Callable[..., bool] | None,
) -> bool:
    alerts = state['alerts']
    pending_tasks = set(str(value) for value in alerts.get('pending_tasks', []))
    from src.ops.scheduling.run_store import timeout_task_ids
    pending_tasks.difference_update(timeout_task_ids())
    already_alerted = set(alerts.get('task_alerted', []))
    pending_tasks.difference_update(already_alerted)
    pending_tasks = {task_id for task_id in pending_tasks
                     if (task := task_db.get_task(task_id)) is None or task.status == 'killed'}
    unit_alerted = {str(key): bool(value) for key, value in alerts.get('unit_alerted', {}).items()}
    for unit, _ in unit_failures:
        unit_alerted.setdefault(unit, False)
    alerts.update({'pending_tasks': sorted(pending_tasks), 'unit_alerted': unit_alerted})
    _remember_unit_failures(alerts, unit_failures)
    batches = _alert_batches(alerts)
    new_tasks = pending_tasks.difference(task for batch in batches for task in batch['tasks'])
    if new_tasks or alerts['pending_units']:
        batches.append(_freeze_alert_batch(task_db, new_tasks, alerts['pending_units'], state_path))
        alerts['pending_units'] = []
    _save_state(state_path, state)
    if not batches:
        return True

    # Bound SMTP work to one batch per pass. Every batch can enter the archive spool
    # immediately, even during a prolonged SMTP outage.
    smtp_available = True
    finished = []
    for batch in batches.copy():
        attempt_smtp = smtp_available and batch.get('smtp_required', True) and not batch.get('smtp_sent')
        try:
            delivered = _deliver_alert_batch(batch, email_sender, attempt_smtp=attempt_smtp)
        except Exception as exc:
            Logger.error(f"Watchdog alert {batch['id']} delivery failed: {exc}")
            delivered = False
        if attempt_smtp and batch.get('smtp_required', True):
            smtp_available = False
            if not delivered:
                batches.remove(batch)
                batches.append(batch)
        if delivered:
            for unit, generation in batch['units'].items():
                if alerts.get('unit_generations', {}).get(unit, 0) == generation:
                    unit_alerted[unit] = True
            already_alerted.update(batch['tasks'])
            pending_tasks.difference_update(batch['tasks'])
            alerts.update(pending_tasks=sorted(pending_tasks), task_alerted=sorted(already_alerted))
            batches.remove(batch)
            finished.append(batch['id'])
    _save_state(state_path, state)
    for identity in finished:
        if re.fullmatch('[0-9a-f]{32}', identity):
            shutil.rmtree(state_path.parent / 'alert-attachments' / identity, ignore_errors=True)
    return not batches


def run_watchdog(
    *, task_db: _TaskRepository | None = None, cache: OutputStore | None = None,
    units: Sequence[str] | None = None, state_path: Path | None = None,
    email_sender: Callable[..., bool] | None = None,
    unit_checker: Callable[[str], tuple[bool, str]] = _check_unit,
    jobs: Sequence[WatchdogJob] | None = None, now: float | None = None,
) -> bool:
    """Run due watchdog jobs, persist health, then deliver aggregated alerts."""
    task_db = task_db or TaskDatabase()
    if cache is None:
        from src.ops.tasks.output import OutputStore

        cache = OutputStore()
    state_path = state_path or _default_state_path()
    state = _load_state(state_path)
    check_time = time.time() if now is None else now
    alerts = state['alerts']
    from src.ops.scheduling.config import installed_config
    config = installed_config()
    maintenance = config['watchdog'] if config else {}
    parallel = bool(config and config.get('scheduler_version', 1) >= 2 and jobs is None)
    if units is None and config:
        units = maintenance['units']
    try:
        lifecycle_state = state['jobs'].get('task_lifecycle', {})
        previous_check = float(lifecycle_state.get('scan_through', lifecycle_state.get('last_success_at', alerts.get('last_check_unix', check_time - 600))))
    except (TypeError, ValueError):
        previous_check = check_time - 600
    context = _WatchdogContext(task_db, cache, _unit_names(units), previous_check, unit_checker, maintenance)
    pending_tasks = set(str(value) for value in alerts.get('pending_tasks', []))
    unit_failures: list[tuple[str, str]] = []
    job_errors: list[str] = []
    unit_probe_ran = False

    selected_jobs = tuple(jobs if jobs is not None else default_jobs(maintenance if config else None))
    if jobs is None:
        from src.ops.scheduling.task_pause import retire_cuda_pause
        retire_cuda_pause()
    if parallel:
        from src.ops.scheduling.priority import git_due
        from src.ops.scheduling.autofix_store import Store, state_dir
        from src.ops.scheduling.auxiliary import NAMES
        git_job = next((job for job in selected_jobs if job.name == 'git_auto_update'),
                       WatchdogJob('git_auto_update', 60, _run_git_auto_update))
        checkout_attempted = False
        try:
            if config and config.get('scheduler_version', 1) < 3 and git_due(Store(state_dir())):
                result = git_job.runner(context)
                checkout_attempted = bool(result.stats.get('checkout_attempted'))
                _record_job(state, git_job, started_at=check_time, finished_at=time.time(), result=result)
                _save_state(state_path, state)
                if result.stats.get('checkout_attempted'):
                    return result.stats.get('status') == 'updated'
                if result.stats.get('status') in {'error', 'blocked'}:
                    job_errors.append(f'git_auto_update: {result.stats.get("reason", "unknown failure")}')
                    state['jobs']['git_auto_update']['last_error'] = job_errors[-1]
        except Exception as exc:
            if checkout_attempted:
                return False
            _record_job(state, git_job, started_at=check_time, finished_at=time.time(), result=None, error=exc)
            job_errors.append(f'git_auto_update: {type(exc).__name__}: {exc}')
        selected_jobs = tuple(job for job in selected_jobs if job.name not in {*NAMES, 'git_auto_update'})
    for job in selected_jobs:
        if job.name == 'git_auto_update':
            continue  # Updating code must be the very last operation in this process.
        job_state = state['jobs'].setdefault(job.name, {})
        if not _job_due(job_state, job.interval_seconds, check_time):
            continue
        started_at = time.time() if now is None else check_time
        try:
            result = job.runner(context)
        except Exception as exc:
            _record_job(
                state, job, started_at=started_at, finished_at=time.time() if now is None else check_time,
                result=None, error=exc,
            )
            job_errors.append(f'{job.name}: {type(exc).__name__}: {exc}')
            continue
        _record_job(
            state, job, started_at=started_at, finished_at=time.time() if now is None else check_time,
            result=result,
        )
        if job.name == 'task_lifecycle':
            state['jobs'][job.name]['scan_through'] = started_at
        pending_tasks.update(result.pending_tasks)
        unit_failures.extend(result.unit_failures)
        if job.name == 'baidu_backup' and not result.unit_failures:
            if alerts['unit_alerted'].get('learndl-baidu-backup.service'):
                _reset_unit_alert(alerts, 'learndl-baidu-backup.service')
        unit_probe_ran = unit_probe_ran or job.name == 'systemd_unit_probe'

    unit_alerted = {str(key): bool(value) for key, value in alerts.get('unit_alerted', {}).items()}
    alerts['unit_alerted'] = unit_alerted
    if unit_probe_ran:
        failed_units = {unit for unit, _ in unit_failures}
        for unit in context.units:
            if unit not in failed_units:
                _reset_unit_alert(alerts, unit)
    alerts.update({
        'pending_tasks': sorted(pending_tasks),
        'unit_alerted': unit_alerted,
        'last_check': datetime.now().astimezone().isoformat(timespec='seconds'),
        'last_check_unix': check_time,
    })
    state.update({'last_run_at': check_time, 'last_job_errors': job_errors})
    _save_state(state_path, state)
    if parallel:
        from src.ops.scheduling.watchdog_notices import publish
        publish(state, unit_failures, unit_probe_ran)
        # The helper owns receipts; only newly discovered events need publishing.
        state['alerts']['pending_tasks'] = []
        _save_state(state_path, state)
        return not job_errors
    delivered = _deliver_alerts(
        task_db=task_db, state=state, unit_failures=unit_failures,
        state_path=state_path, email_sender=email_sender,
    )
    from src.ops.scheduling.run_notifications import deliver_timeout_events
    if email_sender is None:
        from src.proj.util.web.emailer import Email
        email_sender = Email.send
    from src.ops.scheduling.cuda_health import deliver as deliver_cuda
    cuda_delivered = deliver_cuda(email_sender) if MACHINE.cuda_server else True
    timeout_delivered = deliver_timeout_events(email_sender)
    from src.ops.scheduling.install_request import deliver as deliver_installation_alerts
    deliver_installation_alerts(email_sender)
    from src.ops.tasks.interactive import maintain
    from src.ops.cli_recovery import deliver as deliver_cli_alerts
    interactive_delivered = maintain(task_db, email_sender)
    cli_delivered = deliver_cli_alerts(email_sender)
    from src.ops.scheduling.upgrade_notifications import deliver_update_emails
    git_mail_delivered = deliver_update_emails(email_sender)
    for job in selected_jobs:
        if job.name != 'git_auto_update' or not _job_due(state['jobs'].get(job.name, {}), job.interval_seconds, check_time):
            continue
        started_at = time.time() if now is None else check_time
        try:
            result = job.runner(context)
            error = None
        except Exception as exc:
            result, error = None, exc
        _record_job(state, job, started_at=started_at, finished_at=time.time() if now is None else check_time,
                    result=result, error=error)
        # Failures of this optional network job obey its configured interval too.
        state['jobs'][job.name]['last_attempt_completed_at'] = time.time() if now is None else check_time
        if error is not None or (result and result.stats.get('status') == 'error'):
            reason = str(error) if error is not None else str(result.stats.get('reason') if result is not None else 'unknown failure')
            state['jobs'][job.name]['last_error'] = reason
            job_errors.append(f'{job.name}: {reason}')
        state['last_job_errors'] = job_errors
        _save_state(state_path, state)
        if result is not None and result.stats.get('notification_id'):
            sent = deliver_update_emails(email_sender, notice_id=str(result.stats['notification_id']))
            git_mail_delivered = git_mail_delivered and sent
    return delivered and cuda_delivered and timeout_delivered and git_mail_delivered and interactive_delivered and cli_delivered and not job_errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Learndl watchdog and due short-maintenance jobs')
    parser.add_argument('--unit', action='append', default=None, help='Expected active systemd unit (repeatable)')
    parser.add_argument('--state-path', type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        with ScriptLock('learndl_watchdog', timeout=1, wait_time=2):
            return 0 if run_watchdog(units=args.unit, state_path=args.state_path) else 1
    except (BlockingIOError, TimeoutError):
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
