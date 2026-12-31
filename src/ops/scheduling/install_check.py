"""Reconcile installation requirements and explicitly authorized business retiming."""
from __future__ import annotations

import copy
from contextvars import ContextVar
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import uuid

import portalocker

from src.shared.file_ops import atomic_json

from src.ops.console import logger
from src.ops.paths import ROOT, config_directory
from src.ops import patch_admission
from . import installer, install_flow, install_request
from .config import installed_config, load_config, runtime_dir, schedule_slots
from .install_impact import generation, publish, safe_parameters
from .install_state import render_changes
from . import retiming_privileged as privileged
from .upgrade_mail_store import UpgradeMailStore

__all__ = ['RETIMING', 'privileged_command', 'check', 'authorize', 'installation_summary', 'change_digest',
           'authorized', 'clear_episode', 'context', 'notify', 'online_parameters', 'permission',
           'permission_directory', 'publish_parameters', 'retiming_tasks', 'snapshot']

RETIMING: ContextVar[bool] = ContextVar('authorized_retiming', default=False)


def permission_directory():
    return privileged.BASE / str(os.getuid())


def permission():
    path = permission_directory() / 'policy.json'
    if not path.exists():
        return None
    for item in (privileged.BASE, path.parent, path, path.parent / 'helper.py'):
        if item.is_symlink() or item.stat().st_uid != 0 or item.stat().st_mode & 0o022:
            raise ValueError('Unsafe retiming permission; authorize again')
    return json.loads(path.read_text())


def privileged_command(argv):
    request = {'argv': argv}
    if argv[:2] == ['sudo', 'install']:
        request['content'] = Path(argv[-2]).read_bytes().decode('utf-8')
    helper = permission_directory() / 'helper.py'
    result = subprocess.run(['sudo', '-n', '/usr/bin/python3', '-I', str(helper)],
                            input=json.dumps(request), text=True, capture_output=True, timeout=130)
    if result.returncode:
        raise RuntimeError(result.stderr or 'Authorized timer operation failed')
    return result.stdout


def context():
    path = runtime_dir() / 'installation-context.json'
    if path.exists():
        return json.loads(path.read_text())
    config = installed_config() or {}
    return {'host': config.get('host', socket.gethostname().split('.')[0]),
            'config_dir': str(config_directory(None, root=ROOT))}


def snapshot():
    directory = runtime_dir()
    location = context()
    plan = installer.build_plan(load_config(Path(location['config_dir']), location['host']), ROOT, Path(sys.executable))
    old = installed_config()
    if old and old.get('autofix_initialized'):
        plan['config']['autofix_initialized'] = True
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    actual = {name: (installer.UNIT_DIR / name).read_text() if (installer.UNIT_DIR / name).exists() else ''
              for name in set(plan['units']) | set(manifest.get('units', {}))}
    changes = render_changes(plan['differences'])
    return location, plan, old, manifest, actual, changes


def retiming_tasks(old, new):
    """Every effective configuration difference must be a time on an existing schedule."""
    if not old or old == new:
        return set()
    before, after = copy.deepcopy(old), copy.deepcopy(new)
    old_schedules, new_schedules = before.pop('schedules'), after.pop('schedules')
    if before != after or old_schedules.keys() != new_schedules.keys():
        return set()
    changed = set()
    for key, schedule in new_schedules.items():
        previous = old_schedules[key]
        if schedule == previous:
            continue
        task = schedule['task']
        if task != previous['task'] or not old['tasks'][task]['enabled']:
            return set()
        allowed = {'days', 'times', 'every_minutes'}
        if {k: v for k, v in schedule.items() if k not in allowed} != {
                k: v for k, v in previous.items() if k not in allowed}:
            return set()
        if not schedule_slots(schedule) or not schedule_slots(previous):
            return set()
        changed.add(task)
    return changed


def authorized(snapshot_data, grant):
    location, plan, old, manifest, actual, changes = snapshot_data
    tasks = retiming_tasks(old, plan['config'])
    if not grant or not tasks or not tasks.issubset(grant['tasks']):
        return False
    timers = {'learndl-schedule-' + task + '.timer' for task in tasks}
    if not timers.issubset(grant['timers']) or not timers.issubset(plan['units']):
        return False
    if any(old['tasks'][task] != grant.get('task_definitions', {}).get(task) for task in tasks):
        return False
    if grant['host'] != location['host'] or grant['config_dir'] != location['config_dir'] or grant['timezone'] != old['timezone']:
        return False
    if plan['impact']['mode'] != 'config' or plan['conflicts'] or plan['global_conflicts']:
        return False
    if set(plan['units']) != set(manifest['units']) or actual != manifest['units']:
        return False
    permitted = {'installed.json'} | timers
    if not set(changes).issubset(permitted):
        return False
    for name in set(changes) - {'installed.json'}:
        if name not in grant['timers'] or privileged.envelope(plan['units'][name]) != grant['timers'][name]['envelope']:
            return False
    return True


def _head() -> str:
    return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                          text=True, capture_output=True, timeout=10).stdout.strip()


def clear_episode():
    with UpgradeMailStore().connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS installation_check_state (id INTEGER PRIMARY KEY, digest TEXT)')
        db.execute('DELETE FROM installation_check_state')
    atomic_json(runtime_dir() / 'installation-check.json',
                {'event': 'current', 'revision': _head(), 'checked_at': time.time()})


def notify(event, changes, location, *, applied=False, checked_at=None):
    """One outbox entry per observed episode, irrespective of unrelated Git commits."""
    directory = runtime_dir()
    path = directory / 'installation-check.json'
    digest = hashlib.sha256(json.dumps([event, changes], sort_keys=True).encode()).hexdigest()
    command = 'bash runs/install_schedules.sh '
    host = ' --host ' + shlex.quote(location['host']) + ' --config-dir ' + shlex.quote(location['config_dir'])
    head = _head()
    body = (f'Host: {location["host"]}\nCommit: {head}\nStatus: {event}\n'
            f'Timezone: {(installed_config() or {}).get("timezone", "unknown")}\n\n' +
            '\n\n'.join(f'{name}\n{diff}' for name, diff in sorted(changes.items())))
    if not applied:
        body += '\n\nPreview:\n' + command + 'plan' + host + ' --diff\nAuthorize installation:\n' + command + 'defer' + host
        if 'blocked' in event.lower() or 'failed' in event.lower():
            body += '\nInspect patch state:\n.venv/bin/python -m src.ops.version_patch status'
        body += '\nInspect installation state:\n' + command + 'pending' + host
        if 'transaction' in event or 'manual recovery' in event:
            body += '\nInspect before explicit rollback:\n' + command + 'status' + host
            body += '\nRestore the saved installation after inspection:\n' + command + 'rollback' + host
    key = 'installation-check-' + uuid.uuid4().hex
    data = {'kind': 'installation_check', 'subject': f'Watchdog installation - {event} - {location["host"]}', 'body': body}
    # The mail deduplication key includes the event. Authorization binds the actual changes separately.
    observation = {'digest': digest, 'event': event, 'checked_at': time.time() if checked_at is None else checked_at,
                   'revision': head, 'change_digest': change_digest(changes), 'changes': sorted(changes)}
    with UpgradeMailStore().connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS installation_check_state (id INTEGER PRIMARY KEY, digest TEXT)')
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute('SELECT digest FROM installation_check_state WHERE id=1').fetchone()
        if previous and previous[0] == digest:
            last = json.loads(path.read_text()) if path.exists() else {}
            if last.get('digest') == digest and last.get('notice_id'):
                observation['notice_id'] = last['notice_id']
        else:
            db.execute('INSERT OR REPLACE INTO installation_check_state VALUES (1, ?)', (digest,))
            UpgradeMailStore.insert(db, key, data)
            observation['notice_id'] = key
    atomic_json(path, observation)


def online_parameters(data):
    _, plan, old, manifest, actual, changes = data
    if (plan['impact']['mode'] == 'config' and set(changes) == {'installed.json'}
            and plan['units'] == manifest.get('units') == actual
            and plan.get('desktop_autostart') == manifest.get('desktop_autostart')):
        return safe_parameters(old, plan['config'])
    return {}


def publish_parameters(directory, data, parameters):
    _, plan, _, _, _, _ = data
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    config = plan['config']
    target = generation(config)
    # Record intent before switching the pointer. The pointer identifies which
    # recorded generation became active even if the worker exits after publish.
    path = directory / 'parameter-publications' / f'{time.time_ns()}-{target}.json'
    record = {'head': head, 'generation': target, 'parameters': parameters}
    atomic_json(path, dict(record, status='pending'))
    try:
        publish(directory, config)
    except Exception as exc:
        atomic_json(path, dict(record, status='failed', error=str(exc)))
        raise
    atomic_json(path, dict(record, status='verified'))


def _decision(data, directory):
    """Classify a single read-only snapshot for both the Git notice and reconciliation."""
    if not data[-1]:
        return 'current', {}, None
    transaction = directory / 'transaction.json'
    if ((transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete')
            or install_request.current().get('phase') in install_request.ACTIVE):
        return 'blocked by installation transaction', {}, None
    parameters = online_parameters(data)
    if not parameters and not authorized(data, permission()):
        return 'authorization required', {}, None
    if patch_admission.needs_migration(ROOT, directory.parent):
        return 'blocked by version patch', {}, None
    failure_path = directory / 'automatic-retiming-failure.json'
    if failure_path.exists():
        failure = json.loads(failure_path.read_text())
        if failure.get('fingerprint') == change_digest(data[-1]):
            return 'automatic retiming failed; manual recovery required', {}, failure['error']
    return ('automatic parameter publication' if parameters else 'authorized retiming'), parameters, None


def change_digest(changes: dict[str, str]) -> str:
    """Identify the same rendered installation differences at inspection and authorization."""
    return hashlib.sha256(json.dumps(changes, sort_keys=True).encode()).hexdigest()


def installation_summary() -> str:
    data = snapshot()
    event, _, _ = _decision(data, runtime_dir())
    changes = data[1]['differences']
    names = []
    for name, change in sorted(changes.items()):
        if name == 'installed.json' and isinstance(change['actual'], dict) and isinstance(change['expected'], dict):
            old, new = change['actual'], change['expected']
            fields = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
            names.append('installed.json (' + ', '.join(fields) + ')')
        else:
            names.append(name)
    return 'Watchdog installation: ' + event + ('. ' + ', '.join(names) if names else '')


def check():
    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(directory / 'installation-check.lock'), timeout=0):
        report = partial(notify, checked_at=time.time())
        location = context()
        try:
            with patch_admission.code_lease(directory, shared=True):
                data = snapshot()
                location, plan, old, manifest, actual, changes = data
                event, parameters, error = _decision(data, directory)
                if event == 'current':
                    clear_episode()
                    return
                if event not in {'automatic parameter publication', 'authorized retiming'}:
                    report(event, dict(changes, error=error) if error else changes, location)
                    return
                # The existing installer owns publication, catch-up and rollback.
                with install_flow.admission(plan=plan):
                    fresh = snapshot()
                    if fresh[-1] != changes:
                        return
                    if parameters:
                        if (online_parameters(fresh) != parameters or
                                install_request.current().get('phase') in install_request.ACTIVE):
                            return
                        publish_parameters(directory, fresh, parameters)
                        clear_episode()
                        return
                    if not authorized(fresh, permission()):
                        return
                    approval = {'plan': plan, **location}
                    token = RETIMING.set(True)
                    try:
                        install_flow.transact(approval)
                    except Exception as exc:
                        error = f'{type(exc).__name__}: {exc}'
                        atomic_json(directory / 'automatic-retiming-failure.json',
                                    {'fingerprint': change_digest(changes), 'error': error})
                        report('automatic retiming failed; manual recovery required', dict(changes, error=error), location)
                        return
                    finally:
                        RETIMING.reset(token)
                report('retiming completed', changes, location, applied=True)
        except (patch_admission.CodeBusy, portalocker.exceptions.LockException, install_flow.MaintenanceBusy):
            return
        except Exception as exc:
            logger.error('Installation check failed: %s', exc)
            report('check or retiming failed', {'error': f'{type(exc).__name__}: {exc}'}, location)


def authorize(action, host, config_dir):
    if sys.platform != 'linux' or os.getuid() == 0:
        raise ValueError('Run as the ordinary service user on Linux')
    directory = runtime_dir()
    location = {'host': host, 'config_dir': str(config_directory(config_dir, root=ROOT))}
    payload = dict(location, action=action, uid=os.getuid(), tasks=[], task_definitions={}, timers={}, timezone='')
    with install_flow.admission(plan={'impact': {'mode': 'config', 'groups': []}}):
        if action == 'authorize':
            data = snapshot()
            _, plan, old, manifest, actual, changes = data
            if changes or context() != location:
                raise ValueError('Complete an installation for this host/config directory before authorizing retiming')
            payload['timezone'] = old['timezone']
            for task, config in old['tasks'].items():
                name = 'learndl-schedule-' + task + '.timer'
                if config['enabled'] and name in actual:
                    payload['tasks'].append(task)
                    payload['task_definitions'][task] = config
                    payload['timers'][name] = {'envelope': privileged.envelope(actual[name])}
        logger.info(json.dumps(payload, indent=2))
        if input('Authorize these retiming permissions? [y/N] ').strip().lower() not in {'y', 'yes'}:
            return 0
        source = Path(privileged.__file__).read_text()
        frozen = source.rsplit("if __name__ == '__main__':", 1)[0]
        frozen += '\nsetup(json.loads(sys.stdin.read()), ' + repr(source) + ')\n'
        subprocess.run(['sudo', '/usr/bin/python3', '-I', '-c', frozen], input=json.dumps(payload), text=True, check=True)
        atomic_json(directory / 'installation-context.json', location)
    logger.info('Retiming permission %s complete', action)
    return 0


if __name__ == '__main__':
    if sys.argv[1:] != ['--summary']:
        raise SystemExit('Usage: python -m src.ops.scheduling.install_check --summary')
    logger.info(installation_summary())
