"""Installed outside the checkout. Standard library only until code is locked.

Run as a file, never with -m: package imports must occur after flock. Both the
bootstrap and its settings are copied by the explicit scheduling installer.
"""
from __future__ import annotations

__all__ = [
    'INSTALL_GIT_CHECK',
    'pending_install_git_check',
    'code_pending',
    'wait_for_code',
    'calendar_stop_post',
    'main',
]
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import re
import runpy
import sqlite3
import sys
import time


INSTALL_GIT_CHECK = 'post_install_git_check'


def pending_install_git_check(directory):
    """Return the install ID that has first use of the next idle training slot."""
    with sqlite3.connect((directory / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        row = db.execute('SELECT value FROM metadata WHERE key=?', (INSTALL_GIT_CHECK,)).fetchone()
    if row:
        check = json.loads(row[0])
        if check['requested_at'] <= time.time() < check['expires_at']:
            return check['installation_id']
    return None


def code_pending(directory, *, ignore_reservation=False, allow_verified_checkout=False):
    with sqlite3.connect((directory / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='scheduling_git'").fetchone()
    if row is None:
        raise RuntimeError('Missing scheduling priority state')
    state = json.loads(row[0])
    if state.get('phase') not in {'idle', 'draining', 'checkout', 'blocked'}:
        raise RuntimeError('Invalid scheduling priority state')
    if allow_verified_checkout and state.get('version_verified') is True:
        return False
    settings_path = directory / 'worker-settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    installed_path = Path(settings['runtime']) / 'installed.json' if settings.get('runtime') else None
    version = json.loads(installed_path.read_text()).get('scheduler_version', 1) if installed_path else 1
    if version >= 3:
        with sqlite3.connect((directory / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='channel_maintenance'").fetchone()
        if row is None:
            raise RuntimeError('Missing channel maintenance state')
        reservation = json.loads(row[0])
        if not ignore_reservation and reservation.get('owner') == 'git' and reservation['phase'] == 'running':
            return True
        return state['phase'] in {'checkout', 'blocked'}
    return state['phase'] != 'idle'


def wait_for_code(directory, kind):
    try:
        if kind == 'training' and pending_install_git_check(directory):
            return True
        installation_path = directory.parent / 'installation/current.json'
        if installation_path.exists():
            installation = json.loads(installation_path.read_text())
            if installation.get('phase') in {'draining', 'installing', 'repair_required'} and installation.get('groups') is None:
                # The notification worker also detects a dead installer and records repair_required.
                if kind != 'email_outbox':
                    return True
        settings_path = directory / 'worker-settings.json'
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        transaction = Path(settings['runtime']) / 'transaction.json' if settings.get('runtime') else None
        if transaction and transaction.exists() and kind != 'email_outbox':
            if json.loads(transaction.read_text()).get('phase') != 'complete':
                return True
        return code_pending(directory, ignore_reservation=kind == 'watchdog',
                            allow_verified_checkout=kind in {'watchdog', 'email_outbox'})
    except (OSError, ValueError, sqlite3.Error, RuntimeError):
        # The independent control-failure outbox must survive ledger loss.
        # This exception applies only to mail, still under the physical code
        # read lock; every data/repair launcher continues to fail closed.
        if kind == 'email_outbox':
            return False
        raise


def calendar_stop_post(runtime: Path, unit: str, boot: str) -> None:
    """Persist systemd's result without importing code from a mutable checkout."""
    invocation = os.environ.get('INVOCATION_ID', '')
    path = runtime / 'runs.sqlite'
    if not boot or not re.fullmatch(r'[0-9a-f]{32}', invocation) or not path.is_file():
        return
    receipt = json.dumps(dict(Id=unit, InvocationID=invocation, boot_id=boot,
                              service_result=os.environ.get('SERVICE_RESULT', 'unknown'),
                              service_exit_code=os.environ.get('EXIT_CODE'), service_exit_status=os.environ.get('EXIT_STATUS'),
                              stop_observed_at=time.time()))
    with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=5)) as db, db:
        db.execute('''
            INSERT INTO run_evidence(run_id, data)
            SELECT id, json_object('calendar_stop_post', json(?)) FROM runs
            WHERE json_extract(data, '$.phase') IN ('running', 'terminating', 'finalizing')
                AND json_extract(data, '$.returncode') IS NULL
                AND json_extract(data, '$.calendar_service_unit') = ?
                AND json_extract(data, '$.invocation_id') = ? AND json_extract(data, '$.boot_id') = ?
            ON CONFLICT(run_id) DO UPDATE SET data=json_set(run_evidence.data, '$.calendar_stop_post', json(?))
        ''', (receipt, unit, invocation, boot, receipt))


def main():
    directory = Path(__file__).resolve().parent
    settings = json.loads((directory / 'worker-settings.json').read_text())
    kind, *args = sys.argv[1:]
    runtime = Path(settings['runtime'])
    if kind == 'calendar-stop':
        unit, = args
        calendar_stop_post(runtime, unit, Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        return 0
    if kind == 'calendar':
        os.environ['LEARNDL_SCHEDULE_SLOT'] = str(int(time.time() // 60))
    targets = {
        'continuous_maintenance': ('src.ops.scheduling.runner', ['continuous_maintenance']),
        'watchdog': ('src.ops.watchdog', []),
        'autofix': ('src.ops.scheduling.autofix', ['worker']),
        'deferred': ('src.ops.scheduling.runner', ['deferred']),
        'calendar': ('src.ops.scheduling.runner', ['run', *args]),
        'lane': ('src.ops.scheduling.runner', ['lane', *args]),
        'training': ('src.ops.scheduling.idle_worklist', ['worker']),
        'email_outbox': ('src.ops.scheduling.auxiliary', ['email_outbox']),
        'cli_recovery': ('src.ops.scheduling.auxiliary', ['cli_recovery']),
        'remote_monitor': ('src.ops.scheduling.auxiliary', ['remote_monitor']),
        'remote_reports': ('src.ops.scheduling.auxiliary', ['remote_reports']),
        'task_monitor_cache': ('src.ops.scheduling.auxiliary', ['task_monitor_cache']),
    }
    module, arguments = targets[kind]
    config = json.loads((runtime / 'installed.json').read_text())
    modern = config.get('scheduler_version', 1) >= 2
    if kind == 'calendar' and modern:
        if len(args) != 1 or args[0] not in config['tasks']:
            raise ValueError('Unknown installed calendar task')
        if config.get('scheduler_version', 1) >= 3 and config['tasks'][args[0]].get('window') == 'rcquant_evening':
            from datetime import datetime
            from zoneinfo import ZoneInfo
            planned = datetime.now(ZoneInfo(config['timezone'])).replace(hour=21, minute=1, second=0, microsecond=0)
            os.environ['LEARNDL_SCHEDULE_SLOT'] = str(int(planned.timestamp() // 60))
        # Persist before even waiting for a code lease: a timer firing during
        # checkout must survive launcher death or a partially updated tree.
        with (directory / 'admission.lock').open('r+') as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            config = json.loads((runtime / 'installed.json').read_text())
            if not config['tasks'].get(args[0], {}).get('enabled'):
                return 0
            with sqlite3.connect((directory / 'ledger.sqlite').as_uri() + '?mode=rw', uri=True) as db:
                db.execute('INSERT OR IGNORE INTO scheduled VALUES (?,?,?,?)',
                           (args[0] + ':' + os.environ['LEARNDL_SCHEDULE_SLOT'], args[0], 'queued', time.time()))
                db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',
                           ('schedule-config:' + args[0] + ':' + os.environ['LEARNDL_SCHEDULE_SLOT'],
                            json.dumps({'task': args[0], 'config': config})))
    auxiliary = kind in {'email_outbox', 'cli_recovery', 'task_monitor_cache', 'remote_monitor', 'remote_reports'}
    if auxiliary and not modern:
        return 0
    # Check before taking SH as well: otherwise synchronized helper timers can
    # repeatedly steal a short read lease from an already waiting Git writer.
    if modern and wait_for_code(directory, kind):
        return 0
    with (runtime / 'git_update.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if modern and wait_for_code(directory, kind):
            return 0
        os.chdir(settings['root'])
        sys.path.insert(0, settings['root'])
        config = json.loads((runtime / 'installed.json').read_text())
        # Watchdog must finalize completed runs so a pending patch can acquire
        # maintenance access. Its business dispatchers have their own read lease.
        if kind not in {'watchdog', 'email_outbox'} and {'version_patch', 'version_autofix'} & config.keys():
            from src.ops.console import logger
            from src.ops.patch_admission import activation, admission_reason
            if activation(config) and (reason := admission_reason(Path(settings['root']), runtime.parent)):
                logger.error('%s', reason)
                return 0
        sys.argv = [module, *arguments]
        runpy.run_module(module, run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
