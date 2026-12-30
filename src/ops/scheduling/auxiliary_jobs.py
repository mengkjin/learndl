"""Dispatch auxiliary jobs and record the outcome of each bounded local worker."""
from __future__ import annotations

import time

import portalocker

from .config import require_installed_config, runtime_dir

__all__ = ['worker']


def worker(name: str):
    if name == 'remote_reports':
        from src.ops.remote_operations.reports import worker as reports_worker

        return reports_worker()
    if name == 'remote_monitor':
        from src.ops.tasks.remote import publish_once
        return publish_once()
    from .priority import enabled
    if not enabled():
        return 0
    from src.ops.watchdog import (_WatchdogContext, _load_state, _save_state,
                                  _run_cli_recovery, _run_task_monitor_cache, _run_email_outbox)
    from src.ops.tasks.output import OutputStore
    from src.ops.tasks.task import TaskDatabase
    from src.proj.util.web.emailer import Email
    directory = runtime_dir() / 'auxiliary'
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(str(directory / f'{name}.lock'), timeout=0):
            path = directory / f'{name}.json'
            state = _load_state(path)
            config = require_installed_config()['watchdog']
            options = config['jobs'].get(name, {})
            now = time.time()
            due = options.get('enabled', False) and now >= state.get('last_job_attempt', 0) + options.get('interval_seconds', 60)
            if not due and name != 'email_outbox':
                return 0
            state.update(status='running', last_attempt=now)
            _save_state(path, state)
            context = _WatchdogContext(TaskDatabase(), OutputStore(), [], now, lambda _: (True, ''), config)
            errors = []
            try:
                if due:
                    state['last_job_attempt'] = now
                    _save_state(path, state)
                    result = {'email_outbox': _run_email_outbox, 'cli_recovery': _run_cli_recovery,
                              'task_monitor_cache': _run_task_monitor_cache}[name](context)
                    state['stats'] = result.stats
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
            if name == 'email_outbox':
                from .watchdog_delivery import deliver

                try:
                    deliver(context, Email.send)
                except Exception as exc:
                    errors.append(f'{type(exc).__name__}: {exc}')
                if not due:
                    from src.ops.artifact_exchange.mail_spool import deliver_pending
                    from src.proj import PATH

                    try:
                        state.setdefault('stats', {})['mail_archive'] = deliver_pending(PATH.email_outbox)
                    except Exception as exc:
                        errors.append(f'Mail archive: {type(exc).__name__}: {exc}')
            state.update(status='error' if errors else 'complete', error='; '.join(errors) or None,
                         finished_at=time.time())
            state['last_error'] = state['error']
            if not errors:
                state['last_success_at'] = state['finished_at']
            _save_state(path, state)
            return int(bool(errors))
    except portalocker.LockException:
        return 0
