"""Plan and install project schedules with systemd and operator-managed external triggers."""
from __future__ import annotations

__all__ = [
    'PREFIX',
    'UNIT_DIR',
    'desktop_path',
    'desktop_entry',
    'command',
    'timer_state',
    'normalize_args',
    'unit_quote',
    'service',
    'protected_service',
    'unit_path',
    'next_times',
    'build_plan',
    'inspect_plan',
    'validate_unit',
    'apply_plan',
    'verify_ledgers',
    'main',
]

import argparse
import hashlib
import grp
import json
import os
import pwd
import re
import shlex
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import portalocker
import psutil

from src.shared.file_ops import atomic_bytes, atomic_json

from .config import calendar_line, entrypoint_pattern, resolve_entrypoint, load_config, runtime_dir, schedule_slots
from src.ops.paths import ROOT, config_directory

from src.ops.console import logger

PREFIX = 'learndl-schedule-'
UNIT_DIR = Path('/etc/systemd/system')


def desktop_path() -> Path:
    from src.proj import PATH
    name = hashlib.sha256(str(PATH.main.resolve()).encode()).hexdigest()[:12]
    return Path.home() / '.config' / 'autostart' / f'learndl-cli-{name}.desktop'


def desktop_entry(root: Path, python: Path) -> str:
    def quote(value: str) -> str:
        if any(c in value for c in '\n\r\0'):
            raise ValueError('Invalid desktop argument')
        for char in ('\\', '"', '`', '$'):
            value = value.replace(char, '\\' + char)
        return '"' + value.replace('%', '%%') + '"'
    argv = [str(python), str(root / 'src/ops/cli_recovery.py'), 'login',
            '--state', str(runtime_dir().parent / 'cli_recovery/state.json')]
    return ('[Desktop Entry]\nType=Application\nName=Learndl CLI recovery\n'
            'Comment=Refresh the desktop session for an opted-in Learndl menu\n'
            'Terminal=false\nExec=' + ' '.join(quote(arg) for arg in argv) + '\n')


def command(argv: list[str], *, input_text: str | None = None) -> str:
    from .install_check import RETIMING, privileged_command
    if argv and argv[0] == 'sudo' and RETIMING.get():
        return privileged_command(argv)
    if argv and argv[0] == 'sudo' and os.environ.get('LEARNDL_INSTALL_BROKER'):
        from .install_flow import broker_command
        return broker_command(argv)
    result = subprocess.run(argv, input=input_text, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {shlex.join(argv)}\n'
                           f'{result.stderr.strip()}\n{result.stdout.strip()}'.rstrip())
    return result.stdout


def timer_state(name: str) -> dict[str, str]:
    try:
        result = subprocess.run(['systemctl', 'show', name, '--property=ActiveState', '--property=UnitFileState'],
                                text=True, capture_output=True, timeout=5)
    except FileNotFoundError:
        return {}  # Offline planning can run on a host without systemd.
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def normalize_args(args: list[str]) -> list[str]:
    normalized = []
    for arg in args:
        normalized.extend(arg.split('=', 1) if arg.startswith('--') and '=' in arg else [arg])
    return normalized


def unit_quote(value: str) -> str:
    if any(c in value for c in '\n\r\0'):
        raise ValueError('Invalid unit argument')
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%').replace('$', '$$') + '"'


def service(root: Path, python: Path, module: str, args: list[str]) -> str:
    user = pwd.getpwuid(os.getuid())
    executable = ' '.join(unit_quote(str(v)) for v in [python, '-m', module, *args])
    return (f'[Unit]\nDescription=Learndl managed task\nAfter=network-online.target\n'
            f'[Service]\nType=oneshot\nUser={user.pw_name}\nWorkingDirectory={unit_path(root)}\n'
            f'Environment={unit_quote("HOME=" + user.pw_dir)}\nEnvironment={unit_quote("PYTHONPATH=" + str(root))}\n'
            f'ExecStart={executable}\nTimeoutStartSec=infinity\nTimeoutStopSec=30s\nKillMode=control-group\n'
            'NoNewPrivileges=true\nUMask=0077\n')


def protected_service(root, python, kind, args=()):
    from .autofix_store import state_dir
    value = service(root, python, 'placeholder', [])
    command_line = ' '.join(unit_quote(str(v)) for v in
                            [python, state_dir() / 'worker_bootstrap.py', kind, *args])
    return re.sub(r'^ExecStart=.*$', lambda _: 'ExecStart=' + command_line, value, flags=re.MULTILINE)


def _stop_observer(python: Path, unit: str | None = None) -> str:
    if unit is None:
        args = (python, '-m', 'src.ops.scheduling.recovery')
        directive = 'ExecStopPost='
    else:
        from .autofix_store import state_dir

        args = (python, state_dir() / 'worker_bootstrap.py', 'calendar-stop', unit)
        directive = 'ExecStopPost=-'
    return directive + ' '.join(unit_quote(str(value)) for value in args) + '\n'


def unit_path(path: Path) -> str:
    """WorkingDirectory is a path directive, not a shell/ExecStart argument."""
    value = str(path)
    if not path.is_absolute() or any(c in value for c in '\n\r\0') or value.endswith('\\') or value != value.strip():
        raise ValueError('Unsupported working directory')
    return value.replace('%', '%%')


def next_times(slots: set, timezone: str) -> list[str]:
    current = datetime.now(ZoneInfo(timezone)).replace(second=0, microsecond=0) + timedelta(minutes=1)
    result = []
    for _ in range(7 * 1440):
        if ((current.weekday() + 1) % 7, current.hour * 60 + current.minute) in slots:
            result.append(current.isoformat())
            if len(result) == 3:
                break
        current += timedelta(minutes=1)
    return result


def build_plan(config: dict, root: Path, python: Path, *, inspect: bool = True) -> dict:
    """Build the desired registration, optionally comparing it with the local installation."""
    # CLI, Git worker and Monitor can enter the same venv through different
    # launcher names. Keep the venv path in ExecStart (resolve would escape it).
    canonical = python.with_name('python')
    if (re.fullmatch(r'python3(?:\.\d+)?', python.name) and canonical.is_file()
            and python.is_file() and canonical.samefile(python)):
        python = canonical
    config = dict(config, scheduler_version=3, version_patch=True, training_maintenance=True, rollback_admission=1)
    declaration = root / 'configs' / 'automation' / 'process_contracts.json'
    if declaration.is_file():
        contracts = json.loads(declaration.read_text())
        if (not isinstance(contracts, dict)
                or any(type(version) is not int or version < 1 for version in contracts.values())):
            raise ValueError('Invalid process contract declaration')
        config['process_contracts'] = contracts

    for name in {task['entrypoint'] for task in config['tasks'].values() if task['enabled']}:
        resolve_entrypoint(name, root)
    # Maintenance continuations may resume either standard training entrypoint.
    research_entries = ['train_model', 'schedule_model']
    jobs = config['watchdog']['jobs']
    if jobs.get('idle_worklist', {}).get('enabled'):
        research_entries.append('factor_sequence_verify')
    if jobs.get('rl_experiment', {}).get('enabled'):
        research_entries.extend(('train_rl_experiment', 'resume_rl_experiment'))
    for name in research_entries:
        resolve_entrypoint(name, root)
    desired: dict[str, set] = {key: set() for key in config['tasks']}
    for schedule in config['schedules'].values():
        desired[schedule['task']].update(schedule_slots(schedule))
    units = {}
    report = {}
    for key, task in config['tasks'].items():
        wanted = desired[key] if task['enabled'] else set()
        managed = wanted if task['backend'] == 'systemd' else set()
        report[key] = {'managed_slots': len(managed), 'backend': task['backend'],
                       'next': next_times(managed, config['timezone']), 'timeout_seconds': task['timeout_seconds']}
        if wanted:
            lane = 'learndl-lane-' + key
            units[lane + '.service'] = protected_service(root, python, 'lane', [key]) + _stop_observer(python, lane + '.service')
            units[lane + '.timer'] = ('[Unit]\nDescription=Learndl independent data lane\n[Timer]\n'
                'OnCalendar=*-*-* *:*:00\nAccuracySec=1s\nPersistent=false\n[Install]\nWantedBy=timers.target\n')
        name = PREFIX + key
        if managed:
            units[name + '.service'] = protected_service(root, python, 'calendar', [key]) + _stop_observer(python, name + '.service')
            calendars = '\n'.join(calendar_line(day, minute, config['timezone']) for day, minute in sorted(managed))
            units[name + '.timer'] = f'[Unit]\nDescription=Learndl schedule {key}\n[Timer]\n{calendars}\nAccuracySec=1s\nPersistent=false\n[Install]\nWantedBy=timers.target\n'
    if config['watchdog']['jobs'].get('autofix', {}).get('enabled'):
        units['learndl-autofix.service'] = protected_service(root, python, 'autofix') + 'RestrictAddressFamilies=AF_INET AF_INET6\n'
        units['learndl-autofix.timer'] = ('[Unit]\nDescription=Learndl autofix and deferred task worker\n[Timer]\n'
            'OnBootSec=90s\nOnUnitInactiveSec=60s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n')
    # Installation admission also queues calendar slots when autofix is disabled.
    units['learndl-deferred.service'] = protected_service(root, python, 'deferred') + _stop_observer(python, 'learndl-deferred.service')
    units['learndl-deferred.timer'] = ('[Unit]\nDescription=Learndl deferred calendar tasks\n[Timer]\n'
        'OnBootSec=90s\nOnUnitInactiveSec=60s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n')
    # Independent helper timers do not await SMTP/cache/desktop work in watchdog.
    from .auxiliary import NAMES
    for job in NAMES:
        if job != 'email_outbox' and not config['watchdog']['jobs'].get(job, {}).get('enabled'):
            continue
        name = 'learndl-aux-' + job.replace('_', '-')
        limit = max(60, config['watchdog']['jobs'].get(job, {}).get('max_seconds', 20) + 30) if job == 'task_monitor_cache' else 120
        units[name + '.service'] = protected_service(root, python, job).replace('TimeoutStartSec=infinity', f'TimeoutStartSec={limit}s')
        if job == 'remote_reports':
            units[name + '.service'] += 'Nice=10\nMemoryMax=1G\nEnvironment=OMP_NUM_THREADS=1\n'
        interval = config['watchdog']['jobs'][job]['interval_seconds'] if job in ('remote_monitor', 'remote_reports') else 60
        units[name + '.timer'] = ('[Unit]\nDescription=Learndl auxiliary worker\n[Timer]\n'
            f'OnBootSec=90s\nOnUnitInactiveSec={interval}s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n')
    if jobs.get('continuous_maintenance', {}).get('enabled'):
        name = 'learndl-aux-continuous-maintenance'
        units[name + '.service'] = protected_service(root, python, 'continuous_maintenance')
        interval = jobs['continuous_maintenance']['interval_seconds']
        units[name + '.timer'] = ('[Unit]\nDescription=Learndl continuous data maintenance\n[Timer]\n'
                                 f'OnBootSec=90s\nOnUnitInactiveSec={interval}s\nAccuracySec=1s\n'
                                 '[Install]\nWantedBy=timers.target\n')
    # Git is internally bounded, and each version patch has its own deadline.
    units['learndl-git-update.service'] = service(root, python, 'src.ops.scheduling.git_update', [])
    units['learndl-git-update.timer'] = ('[Unit]\nDescription=Learndl Git check and maintenance\n[Timer]\n'
        'OnBootSec=60s\nOnUnitInactiveSec=60s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n')
    # Watchdog always has one trigger, even when individual jobs are disabled.
    tick = config['watchdog']['tick_seconds']
    if config['default_backend'] == 'systemd':
        watchdog_limit = max(180, tick + 15 * len(config['watchdog']['units']) + config['watchdog']['jobs'].get('task_monitor_cache', {}).get('max_seconds', 20))
        units['learndl-watchdog.service'] = protected_service(root, python, 'watchdog').replace('TimeoutStartSec=infinity', f'TimeoutStartSec={watchdog_limit}s') + 'Nice=10\nOOMScoreAdjust=-900\nMemoryMax=1G\n'
        units['learndl-watchdog.timer'] = ('[Unit]\nDescription=Learndl maintenance\n[Timer]\n'
                                          f'OnBootSec=90s\nOnUnitInactiveSec={tick}s\nAccuracySec=1s\n'
                                          '[Install]\nWantedBy=timers.target\n')
    if config['training_maintenance']:
        if config['default_backend'] == 'systemd':
            units['learndl-idle-worklist.service'] = protected_service(root, python, 'training') + _stop_observer(python)
            units['learndl-idle-worklist.timer'] = ('[Unit]\nDescription=Learndl queued idle training\n[Timer]\n'
                'OnBootSec=90s\nOnUnitInactiveSec=60s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n')
    if config['default_backend'] == 'systemd' and jobs.get('baidu_backup', {}).get('enabled'):
        from .backup_service import UNIT, state_dir

        backup = state_dir()
        command_line = ' '.join(unit_quote(str(value)) for value in
                                (python, '-I', backup / 'worker.pyz', '--config', backup / 'worker.json', 'tick'))
        units[UNIT + '.service'] = re.sub(
            r'^ExecStart=.*$', lambda _: 'ExecStart=' + command_line,
            service(root, python, 'placeholder', []), flags=re.MULTILINE,
        ) + 'Nice=15\nIOSchedulingClass=idle\n'
        units[UNIT + '.timer'] = ('[Unit]\nDescription=Learndl Baidu backup dispatcher\n[Timer]\n'
                                 'OnBootSec=120s\nOnUnitInactiveSec=60s\nAccuracySec=1s\n'
                                 '[Install]\nWantedBy=timers.target\n')
    desktop = desktop_entry(root, python) if config['watchdog']['jobs'].get('cli_recovery', {}).get('enabled') else None
    plan = {'config': config, 'units': units, 'report': report, 'desktop_autostart': desktop,
            'conflicts': {}, 'global_conflicts': []}
    return inspect_plan(plan, runtime_dir()) if inspect else plan


def inspect_plan(plan, directory):
    from .install_impact import classify
    from .install_state import differences

    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    plan['config']['autofix_initialized'] = True
    changes = differences(plan, directory, manifest)
    plan['differences'] = changes
    plan['impact'] = classify(plan, directory, changes=changes)
    for change in plan['differences'].values():
        change['groups'] = plan['impact']['groups'] if plan['impact']['mode'] == 'exclusive' else []
    return plan


def validate_unit(name: str, contents: str) -> None:
    """Validate backups too: user-writable manifests cannot supply root units."""
    from src.proj import PATH
    allowed = {
        'Unit': {'Description', 'Documentation', 'After', 'Wants'},
        'Service': {'Type', 'User', 'Group', 'WorkingDirectory', 'Environment', 'ExecStart', 'ExecStopPost',
                    'TimeoutStartSec', 'TimeoutStopSec', 'KillMode', 'NoNewPrivileges', 'UMask',
                    'Nice', 'IOSchedulingClass', 'OOMScoreAdjust', 'MemoryMax', 'PrivateTmp', 'RestrictAddressFamilies'},
        'Timer': {'OnCalendar', 'OnBootSec', 'OnUnitInactiveSec', 'AccuracySec', 'Persistent', 'Unit'},
        'Install': {'WantedBy'},
    }
    section = ''
    fields: dict[str, list[str]] = {}
    for raw in contents.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('[') and line.endswith(']'):
            section = line[1:-1]
            if section not in allowed:
                raise ValueError('Unsupported unit section')
            continue
        key, separator, value = line.partition('=')
        if not separator or key not in allowed.get(section, set()) or line.endswith('\\'):
            raise ValueError(f'Unsupported unit directive: {line}')
        fields.setdefault(key, []).append(value)
    for key in ('After', 'Wants'):
        if key in fields and fields[key] != ['network-online.target']:
            raise ValueError('Unexpected service dependency')
    if 'WantedBy' in fields and fields['WantedBy'] != ['timers.target']:
        raise ValueError('Unexpected timer install target')
    if name.endswith('.service'):
        if fields.get('User') != [pwd.getpwuid(os.getuid()).pw_name] or fields.get('Type') != ['oneshot']:
            raise ValueError('Only ordinary-user oneshot services may be installed')
        if 'Group' in fields and fields['Group'] != [grp.getgrgid(os.getgid()).gr_name]:
            raise ValueError('Unexpected service group')
        if fields.get('NoNewPrivileges') not in (['true'], ['yes']):
            raise ValueError('NoNewPrivileges is required')
        if fields.get('WorkingDirectory') != [unit_path(PATH.main)]:
            raise ValueError('Unexpected working directory')
        starts = fields.get('ExecStart', [])
        if len(starts) != 1:
            raise ValueError('Exactly one fixed ExecStart is required')
        argv = shlex.split(starts[0])
        if not argv or Path(argv[0]).resolve() != Path(sys.executable).resolve():
            raise ValueError('Unexpected service interpreter')
        expected = ['-m', 'src.ops.watchdog'] if name == 'learndl-watchdog.service' else ['-m', 'src.ops.scheduling.runner', 'run', name.removeprefix(PREFIX).removesuffix('.service')]
        if name == 'learndl-autofix.service':
            if fields.get('RestrictAddressFamilies') != ['AF_INET AF_INET6']:
                raise ValueError('Autofix must not access host Unix control sockets')
            expected = ['-m', 'src.ops.scheduling.autofix', 'worker']
        if name == 'learndl-deferred.service':
            expected = ['-m', 'src.ops.scheduling.runner', 'deferred']
        if name == 'learndl-idle-worklist.service':
            expected = ['-m', 'src.ops.scheduling.idle_worklist', 'worker']
        from .autofix_store import state_dir
        kind = {'learndl-watchdog.service': 'watchdog', 'learndl-autofix.service': 'autofix', 'learndl-deferred.service': 'deferred',
                'learndl-idle-worklist.service': 'training'}.get(name)
        arguments = []
        if name.startswith(PREFIX):
            kind, arguments = 'calendar', [name.removeprefix(PREFIX).removesuffix('.service')]
        if name.startswith('learndl-aux-'):
            kind = name.removeprefix('learndl-aux-').removesuffix('.service').replace('-', '_')
            if kind not in {'email_outbox', 'cli_recovery', 'task_monitor_cache', 'remote_monitor', 'remote_reports', 'continuous_maintenance'}:
                raise ValueError('Unexpected auxiliary worker')
            expected = None
        if name.startswith('learndl-lane-'):
            kind, arguments = 'lane', [name.removeprefix('learndl-lane-').removesuffix('.service')]
            expected = None
        if name == 'learndl-git-update.service':
            expected = ['-m', 'src.ops.scheduling.git_update']
        if name == 'learndl-baidu-backup.service':
            from .backup_service import state_dir as backup_state

            expected = ['-I', str(backup_state() / 'worker.pyz'), '--config',
                        str(backup_state() / 'worker.json'), 'tick']
        protected = [str(state_dir() / 'worker_bootstrap.py'), kind, *arguments] if kind else None
        # Old snapshots remain valid for upgrades and rollback. Do not normalize
        # arbitrary commands: only the exact historical module spelling is allowed.
        historical = [[part.replace('src.ops.', prefix) for part in expected]
                      for prefix in ('src.automation.', 'src.api.task_monitor.')] if expected else []
        if argv[1:] not in [expected, protected, *historical]:
            raise ValueError('Unexpected service command')
        if 'ExecStopPost' in fields:
            from .recovery import calendar_service_unit

            if len(fields['ExecStopPost']) != 1:
                raise ValueError('Unexpected stop observer')
            observer = shlex.split(fields['ExecStopPost'][0])
            allowed = []
            interpreter = observer[0] if observer else ''
            if name == 'learndl-idle-worklist.service':
                allowed = [['-m', module] for module in ('src.ops.scheduling.recovery',
                           'src.automation.scheduling.recovery', 'src.api.task_monitor.scheduling.recovery')]
            elif calendar_service_unit(name) == name and interpreter.startswith('-'):
                allowed = [[str(state_dir() / 'worker_bootstrap.py'), 'calendar-stop', name]]
                interpreter = interpreter[1:]
            if observer[1:] not in allowed or Path(interpreter).resolve() != Path(sys.executable).resolve():
                raise ValueError('Unexpected stop observer command')
        for values in fields.get('Environment', []):
            for assignment in shlex.split(values):
                key, _, value = assignment.partition('=')
                if key == 'HOME' and value == pwd.getpwuid(os.getuid()).pw_dir:
                    continue
                if key == 'PYTHONPATH' and value == str(PATH.main):
                    continue
                if key == 'LEARNDL_WATCHDOG_UNITS' and re.fullmatch(r'[A-Za-z0-9_.@:, -]*', value):
                    continue
                if name == 'learndl-aux-remote-reports.service' and key == 'OMP_NUM_THREADS' and value == '1':
                    continue
                raise ValueError('Unsupported service environment')
    elif fields.get('Unit', [name.removesuffix('.timer') + '.service']) != [name.removesuffix('.timer') + '.service']:
        raise ValueError('Timer must target its matching project service')


def _installation_admission(directory, plan=None, installation_id=None):
    from .autofix_store import state_dir
    if state_dir().exists():
        from .install_flow import admission
        return admission(installation_id, plan, directory, control_dir=state_dir())
    return portalocker.Lock(str(directory / 'install.lock'), timeout=0)


def apply_plan(plan: dict, directory: Path) -> None:
    with _installation_admission(directory, plan):
        _apply_plan(plan, directory)


def verify_ledgers(config, directory):
    from .autofix_store import Store, state_dir
    from . import channels, priority
    from src.ops import version_patch
    if config and config.get('scheduler_version', 1) >= 2:
        store = Store(state_dir())
        priority.read(store)
        if config['scheduler_version'] >= 3:
            channels.read(store)
    if version_patch.activation(config):
        version_patch.initialize(directory.parent, required=True)


def _apply_plan(plan: dict, directory: Path) -> None:
    online = plan.get('impact', {}).get('mode') in {'config', 'compatible'}
    if plan['global_conflicts']:
        raise ValueError('\n'.join(plan['global_conflicts']))
    manifest_path = directory / 'manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'units': {}}
    prior_manifest = {k: v for k, v in previous.items() if k != 'cron'}
    # Adoption and interrupted installs augment the working unit set only.
    previous = dict(previous, units=dict(previous['units']))
    transaction_path = directory / 'transaction.json'
    transaction = json.loads(transaction_path.read_text()) if transaction_path.exists() else {}
    recovering = transaction.get('phase') not in {None, 'complete'}
    desktop = desktop_path()
    actual_desktop = desktop.read_text() if desktop.exists() else None
    desired_desktop = plan.get('desktop_autostart')
    interrupted_desktop = transaction.get('plan', {}).get('desktop_autostart') if recovering else None
    if actual_desktop is not None and actual_desktop not in (previous.get('desktop_autostart'), desired_desktop, interrupted_desktop):
        raise RuntimeError(f'Desktop autostart was externally changed: {desktop}')
    for name in previous['units']:
        if not re.fullmatch(r'(learndl-(?:schedule|lane)-[a-z][a-z0-9_]*|learndl-git-update|learndl-watchdog|learndl-idle-worklist|learndl-autofix|learndl-deferred|learndl-baidu-backup|learndl-aux-(?:email-outbox|cli-recovery|task-monitor-cache|remote-monitor|remote-reports|continuous-maintenance))\.(timer|service)', name):
            raise ValueError('Invalid manifest unit name')
    # Do not convert a still-running legacy script whose whole-shell lifetime
    # is not covered by the new runner lock (daily has post-main schedulers).
    if plan['config'] and not online:
        from .run_store import RunStore
        owned = {run.get('pid') for run in RunStore(directory / 'runs.sqlite').active()}
        for process in psutil.process_iter(['pid', 'cmdline']):
            if process.pid in owned:
                continue
            argv = process.info.get('cmdline') or []
            for key, task in plan['config']['tasks'].items():
                expected = entrypoint_pattern(task['entrypoint'], ROOT)
                if any(expected.fullmatch(arg) for arg in argv) and plan['report'].get(key, {}).get('managed_slots'):
                    plan['conflicts'].setdefault(key, []).append(f'Legacy PID {process.pid} is still running; installation deferred')
    # Adopt the pre-existing project watchdog, including its exact contents for rollback.
    for name in ('learndl-watchdog.service', 'learndl-watchdog.timer'):
        path = UNIT_DIR / name
        if name not in previous['units'] and path.exists():
            previous['units'][name] = path.read_text()
    if recovering:
        # Include partially installed files when deriving the recovery diff.
        for name in transaction['plan']['units']:
            if not re.fullmatch(r'(learndl-(?:schedule|lane)-[a-z][a-z0-9_]*|learndl-git-update|learndl-watchdog|learndl-idle-worklist|learndl-autofix|learndl-deferred|learndl-baidu-backup|learndl-aux-(?:email-outbox|cli-recovery|task-monitor-cache|remote-monitor|remote-reports|continuous-maintenance))\.(timer|service)', name):
                raise ValueError('Invalid transaction unit name')
            path = UNIT_DIR / name
            if path.exists():
                previous['units'][name] = path.read_text()
    # Preserve previously installed configuration for tasks blocked by ambiguity.
    old_config_path = directory / 'installed.json'
    old_config = json.loads(old_config_path.read_text()) if old_config_path.exists() else None
    if old_config and old_config.get('scheduler_version', 1) < 3 and plan['config'] and plan['config'].get('scheduler_version', 1) >= 3 and plan['conflicts']:
        raise RuntimeError('Resolve legacy schedule conflicts before upgrading channel workers')
    if old_config and old_config.get('autofix_initialized') and plan['config']:
        plan['config']['autofix_initialized'] = True
    if old_config and old_config.get('autofix_initialized'):
        from .autofix_store import Store, state_dir
        controls = Store(state_dir())
        if not online and plan.get('impact', {}).get('groups') is None and any(r['phase'] in {'starting', 'running'} for r in controls.rows()):
            raise RuntimeError('Wait for the running autofix before changing installation')
        enabled = bool(plan['config'] and plan['config']['watchdog']['jobs'].get('autofix', {}).get('enabled'))
        if not enabled and controls.scheduled() and 'learndl-deferred.service' not in plan['units']:
            raise RuntimeError('Drain deferred calendar tasks before disabling autofix')
    for key in plan['conflicts']:
        for name in list(plan['units']):
            if name.startswith((PREFIX + key + '.', 'learndl-lane-' + key + '.')):
                del plan['units'][name]
        for name, contents in previous['units'].items():
            if name.startswith((PREFIX + key + '.', 'learndl-lane-' + key + '.')):
                plan['units'][name] = contents
        if old_config and key in old_config['tasks']:
            plan['config']['tasks'][key] = old_config['tasks'][key]
    for key in plan['conflicts']:
        if not old_config or key not in old_config['tasks']:
            plan['config']['tasks'][key]['enabled'] = False
    from .install_impact import PROTOCOL, _service_drift
    from .install_state import control_targets, differences
    from .autofix_store import state_dir, Store

    from .backup_service import backup_targets

    targets = control_targets(plan, directory)
    snapshot = {'manifest': prior_manifest, 'config': old_config,
                'desktop_autostart': actual_desktop, 'backup_copies': {
                    path.name: path.read_bytes().hex() if path.is_file() and not path.is_symlink() else None
                    for path in backup_targets()
                }, 'copies': {
                    path.name: path.read_bytes().hex() if path.is_file() and not path.is_symlink() else None
                    for path in (state_dir() / name for name in
                                 ('worker_bootstrap.py', 'worker-settings.json', 'policy.py'))}}
    from src.ops.version_patch import activation, initialize as initialize_versions
    verify_ledgers(old_config, directory)
    pending = differences(plan, directory, previous)
    if online or plan.get('impact', {}).get('groups') is not None:
        if name := _service_drift(pending, previous):
            from .maintenance_gate import MaintenanceBusy
            raise MaintenanceBusy(f'Installed service {name} changed after planning; preview again')
    if not recovering and not pending and 'rollback_manifest' not in plan:
        logger.info('Already up to date')
        return
    if online and any(target in pending for target in map(str, targets)):
        from .maintenance_gate import MaintenanceBusy
        raise MaintenanceBusy('Installed worker files changed after planning; preview again')
    # Explicit allow-list: never manipulate an unrelated unit through a manifest.
    names = set(previous['units']) | set(plan['units'])
    if any(not re.fullmatch(r'(learndl-(?:schedule|lane)-[a-z][a-z0-9_]*|learndl-git-update|learndl-watchdog|learndl-idle-worklist|learndl-autofix|learndl-deferred|learndl-baidu-backup|learndl-aux-(?:email-outbox|cli-recovery|task-monitor-cache|remote-monitor|remote-reports|continuous-maintenance))\.(timer|service)', name) for name in names):
        raise ValueError('Invalid managed unit name')
    with tempfile.TemporaryDirectory(prefix='learndl-install-') as temp:
        stage = Path(temp)
        for name, contents in plan['units'].items():
            validate_unit(name, contents)
            (stage / name).write_text(contents)
        if plan['units']:
            command(['systemd-analyze', 'verify', *[str(stage / name) for name in plan['units']]])
        if not recovering and 'rollback_manifest' not in plan:
            live_units = {name: path.read_bytes().decode('utf-8') for name in sorted(names)
                          if (path := UNIT_DIR / name).exists()}
            snapshot['unit_files'] = live_units
            snapshot['timer_states'] = {name: timer_state(name) for name in live_units if name.endswith('.timer')}
            if plan.get('calendar_reconciliation_only'):
                snapshot['calendar_reconciliation_only'] = True
            atomic_json(directory / 'rollback.json', snapshot)
        import time
        paused_at = time.time()
        atomic_json(directory / 'transaction.json', {'phase': 'prepared', 'plan': plan, 'paused_at': paused_at})
        if plan.get('impact', {}).get('mode') != 'config' and activation(plan['config']):
            initialize_versions(directory.parent, required=activation(old_config))
        if plan.get('impact', {}).get('mode') != 'config' and plan['config'] and (plan['config'].get('scheduler_version', 1) >= 2 or plan['config']['watchdog']['jobs'].get('autofix', {}).get('enabled')):
            from .autofix_sandbox import preflight
            from .autofix_store import initialize, state_dir
            if plan['config']['watchdog']['jobs'].get('autofix', {}).get('enabled'):
                preflight()
            control = state_dir(ROOT)
            if old_config and old_config.get('autofix_initialized') and not control.exists():
                raise RuntimeError('Autofix ledger disappeared; restore it instead of reinitializing')
            initialize(control, ROOT)
            if plan['config'].get('scheduler_version', 1) >= 2:
                from .priority import initialize as initialize_priority
                from .autofix_store import Store
                initialize_priority(Store(control))
                from .channels import initialize as initialize_channels
                initialize_channels(Store(control))
            if 'rollback_manifest' not in plan:
                plan['config']['autofix_initialized'] = True
        backup_service = 'learndl-baidu-backup.service'
        if backup_service in previous['units'] and (
                backup_service not in plan['units'] or backup_service in pending or
                any(str(path) in pending for path in backup_targets())):
            command(['sudo', 'systemctl', 'stop', backup_service])
        for path, target in targets.items():
            if str(path) not in pending:
                continue
            if target is None:
                path.unlink(missing_ok=True)
            else:
                atomic_bytes(path, bytes.fromhex(target))
        changed = {name for name in names if previous['units'].get(name) != plan['units'].get(name)}
        changed.update(name for name, contents in plan['units'].items()
                       if not (UNIT_DIR / name).exists() or (UNIT_DIR / name).read_bytes() != contents.encode('utf-8'))
        for name in sorted(changed):
            if name.endswith('.timer') and (UNIT_DIR / name).exists():
                command(['sudo', 'systemctl', 'disable', '--now', name])
        atomic_json(directory / 'transaction.json', {'phase': 'paused', 'plan': plan})
        for name in sorted(names - set(plan['units'])):
            path = UNIT_DIR / name
            if path.exists():
                command(['sudo', 'mv', str(path), str(path) + '.learndl-disabled'])
        for name in sorted(changed & set(plan['units'])):
            command(['sudo', 'install', '-m', '0644', str(stage / name), str(UNIT_DIR / name)])
        # Snapshot publication precedes activation; running tasks keep their own policy.
        if desired_desktop is None:
            desktop.unlink(missing_ok=True)
        else:
            desktop.parent.mkdir(parents=True, exist_ok=True)
            temporary = desktop.with_suffix('.tmp')
            temporary.write_text(desired_desktop)
            temporary.chmod(0o600)
            temporary.replace(desktop)
        if plan['config'] is None:
            old_config_path.unlink(missing_ok=True)
        else:
            from .install_impact import publish
            from .publication import catch_up, cancel_disabled
            cutover = time.time()
            if not plan.get('calendar_reconciliation_only'):
                catch_up(directory, old_config, previous['units'], paused_at, cutover)
            publish(directory, plan['config'])
            cancel_disabled(plan['config'])
        from .autofix_store import Store, state_dir
        if state_dir().exists():
            Store(state_dir()).set_enabled(bool(plan['config'] and plan['config'].get('autofix_initialized')
                and plan['config']['watchdog']['jobs'].get('autofix', {}).get('enabled')))
        if changed:
            command(['sudo', 'systemctl', 'daemon-reload'])
        for name in sorted(plan['units']):
            if name.endswith('.timer') and (name in changed or name + ' state' in pending):
                restore_state = plan.get('timer_states', {}).get(name)
                if restore_state is None:
                    command(['sudo', 'systemctl', 'enable', '--now', name])
                else:
                    command(['sudo', 'systemctl', 'enable' if restore_state.get('UnitFileState') == 'enabled' else 'disable', name])
                    command(['sudo', 'systemctl', 'start' if restore_state.get('ActiveState') == 'active' else 'stop', name])
        manifest = plan.get('rollback_manifest', {
            'units': plan['units'], 'desktop_autostart': desired_desktop,
            'install_protocol': PROTOCOL,
        })
        atomic_json(manifest_path, manifest)
        actual_manifest = json.loads(manifest_path.read_text())
        remaining = differences(plan, directory, actual_manifest, retired_units=previous['units'])
        if actual_manifest != manifest:
            remaining['manifest.json'] = {'actual': actual_manifest, 'expected': manifest, 'action': 'record_installation'}
        if remaining:
            from .install_state import render_changes
            raise RuntimeError('Installation verification failed: ' + json.dumps(render_changes(remaining)))
        if plan['config'] and not plan.get('calendar_reconciliation_only'):
            catch_up(directory, plan['config'], plan['units'], cutover, time.time())
        atomic_json(directory / 'transaction.json', {'phase': 'complete'})


@contextmanager
def _upgrade_guard():
    """Serialize both interactive authorization paths with the Git worker."""
    if sys.platform != 'linux' or os.getuid() == 0:
        raise ValueError('Run upgrade as the ordinary service user on Linux')
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError(f'Run upgrade from the project checkout: {ROOT}')

    from .maintenance_gate import MaintenanceBusy

    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(str(directory / 'git-worker.lock'), timeout=0):
            from .autofix_store import state_dir
            from .pause_state import contract_cutover
            if contract_cutover(state_dir())[1]:
                raise ValueError('A contract migration is in progress. Continue with the pinned migration script.')
            yield
    except portalocker.LockException:
        raise MaintenanceBusy('Another Git operation is in progress. Retry after it finishes.') from None


def _authorize_install(head: str, digest: str) -> int:
    """Authorize the server's checked installation without changing the checkout."""
    from .install_check import context
    from .install_flow import run_interactive

    if not all(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr)):
        raise RuntimeError('Watchdog authorization requires an interactive SSH terminal.')
    with _upgrade_guard():
        location = context()
        return run_interactive(deferred=True, host=location['host'], config_dir=Path(location['config_dir']),
                               approved_head=head, expected_digest=digest)


def _upgrade(host: str, config_dir: Path | None) -> int:
    """Clear-pull incoming code and check Watchdog installation from the pinned checkout."""
    from src.ops.scheduling.manual_pull import ManualPull

    try:
        with _upgrade_guard():
            logger.info('Checking the current branch for upstream updates...')
            target = ManualPull.incoming_head()
            if target is None:
                target = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
                logger.info('No new upstream commits. Checking the current checkout.')
            else:
                logger.info(f'Pulling {target}. Git will discard tracked edits and untracked, non-ignored files.')
                ManualPull().run(target=target)
            logger.info('Checking Watchdog installation. Git maintenance handles version patches in the background.')
            argv = [sys.executable, '-m', 'src.ops.scheduling.installer', 'defer', '--host', host,
                    '--approved-head', target]
            if config_dir is not None:
                argv.extend(['--config-dir', str(config_dir)])
            return subprocess.run(argv).returncode
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'Upgrade failed: {(exc.stderr or exc.stdout or str(exc)).strip()}') from None


class _MigrationOptions(TypedDict, total=False):
    calendar_reconciliation_only: bool


def main() -> int:
    from .task_pause import DEFAULT_MINUTES, MAX_MINUTES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'apply', 'defer', 'upgrade', 'authorize-install', 'force', 'pending', 'cancel', 'status', 'rollback', 'authorize-retiming', 'revoke-retiming', 'pause-tasks', 'resume-tasks', 'task-pause-status'],
                        help='upgrade clears local Git changes and pulls before authorization. '
                             'authorize-install checks the current installation without pulling.')
    parser.add_argument('--host')
    parser.add_argument('--config-dir', type=Path)
    parser.add_argument('--expected-head', help='Full server Git commit from the installation check')
    parser.add_argument('--expected-digest', help='Installation difference digest from the same check')
    parser.add_argument('--approved-head', help=argparse.SUPPRESS)
    parser.add_argument('--contract-migration', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--diff', action='store_true', help='Show exact installation changes in plan output')
    parser.add_argument('--minutes', type=int, help=f'Pause duration in minutes (1 to {MAX_MINUTES})')
    parser.add_argument('--scope', choices=['business', 'system', 'all'],
                        help='Pause scope for pause-tasks, resume-tasks or task-pause-status (default: all)')
    args = parser.parse_args()
    if args.approved_head is not None:
        if args.action != 'defer' or not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', args.approved_head):
            parser.error('--approved-head requires defer and a full Git commit ID')
    if args.contract_migration and not args.approved_head:
        parser.error('--contract-migration requires --approved-head')
    if args.minutes is not None and args.action != 'pause-tasks':
        parser.error('--minutes is only valid with pause-tasks')
    if args.scope is not None and args.action not in {'pause-tasks', 'resume-tasks', 'task-pause-status'}:
        parser.error('--scope is only valid with a pause or resume operation')
    if args.action == 'authorize-install':
        if args.host is not None or args.config_dir is not None or args.diff:
            parser.error('authorize-install uses only the existing server installation context')
        if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', args.expected_head or ''):
            parser.error('authorize-install requires --expected-head with a full Git commit ID')
        if not re.fullmatch(r'[0-9a-f]{64}', args.expected_digest or ''):
            parser.error('authorize-install requires --expected-digest with a full installation difference digest')
        return _authorize_install(args.expected_head, args.expected_digest)
    if args.expected_head is not None or args.expected_digest is not None:
        parser.error('--expected-head and --expected-digest require authorize-install')
    if args.host is None:
        args.host = socket.gethostname().split('.')[0]
    if args.action == 'upgrade':
        if args.diff:
            parser.error('Use plan --diff to preview installation changes')
        return _upgrade(args.host, args.config_dir)
    if args.action in {'pause-tasks', 'resume-tasks', 'task-pause-status'}:
        from src.proj.log import Logger
        from .task_pause import control
        minutes = DEFAULT_MINUTES if args.minutes is None else args.minutes
        Logger.stdout(control(args.action, minutes=minutes, scope=args.scope or 'all'), vb_level=0)
        return 0
    if args.action in {'authorize-retiming', 'revoke-retiming'}:
        from .install_check import authorize
        return authorize('authorize' if args.action == 'authorize-retiming' else 'revoke', args.host, args.config_dir)
    if args.action in {'apply', 'defer', 'force', 'pending', 'cancel'}:
        from .install_flow import run_interactive
        from . import install_request
        if args.action in {'pending', 'cancel'}:
            logger.info(json.dumps(install_request.cancel() if args.action == 'cancel' else install_request.reconcile(), indent=2))
            return 0
        options: _MigrationOptions = {'calendar_reconciliation_only': True} if args.contract_migration else {}
        return run_interactive(deferred=args.action == 'defer', force=args.action == 'force', host=args.host,
                               config_dir=args.config_dir, approved_head=args.approved_head, **options)
    from src.proj import PATH
    root = Path(PATH.main)
    if args.action in {'plan', 'status'}:
        config = load_config(config_directory(args.config_dir, root=root), args.host)
        plan = build_plan(config, root, Path(sys.executable))
        if args.action == 'plan' and args.diff:
            from .install_state import render_preview
            logger.info(render_preview(plan))
            return int(bool(plan['conflicts'] or plan['global_conflicts']))
        logger.info(json.dumps({key: value for key, value in plan.items() if key not in {'config', 'units', 'desktop_autostart'}}, indent=2))
        desktop = desktop_path()
        actual_desktop = desktop.read_text() if desktop.exists() else None
        logger.info(json.dumps({'desktop_autostart': str(desktop),
                          'desktop_autostart_changes': actual_desktop != plan.get('desktop_autostart')}))
        manifest_path = runtime_dir() / 'manifest.json'
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'units': {}}
        logger.info(json.dumps({'add_units': sorted(set(plan['units']) - set(previous['units'])),
                          'remove_units': sorted(set(previous['units']) - set(plan['units'])),
                          'update_units': sorted(name for name in set(plan['units']) & set(previous['units']) if plan['units'][name] != previous['units'][name])}, indent=2))
        if args.diff:
            from .install_state import render_changes
            logger.info(json.dumps(render_changes(plan['differences']), indent=2, ensure_ascii=False))
        if args.action == 'status':
            from .priority import status as priority_status
            logger.info(json.dumps({'scheduling_priority': priority_status()}, indent=2, ensure_ascii=False))
            from src.ops.cli_recovery import load, state_path
            logger.info(json.dumps({'cli_recovery': load(state_path())}, indent=2))
            directory = runtime_dir()
            manifest = json.loads((directory / 'manifest.json').read_text()) if (directory / 'manifest.json').exists() else {}
            logger.info(json.dumps({'installed': bool(manifest),
                              'unit_files_match': all((UNIT_DIR / name).exists() and (UNIT_DIR / name).read_text() == contents for name, contents in manifest.get('units', {}).items()),
                              'timers': {name: timer_state(name) for name in manifest.get('units', {}) if name.endswith('.timer')}}))
        return int(bool(plan['conflicts'] or plan['global_conflicts']))
    if sys.platform != 'linux' or os.getuid() == 0:
        raise RuntimeError('Run installation as the ordinary service user on Linux; sudo is used only for unit installation')
    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    from . import install_request
    from .install_flow import rollback_plan
    request = install_request.reconcile()
    repair_id = request.get('id') if request.get('phase') == 'repair_required' else None
    with _installation_admission(directory, installation_id=repair_id):
        plan = rollback_plan(json.loads((directory / 'rollback.json').read_text()))
        _apply_plan(plan, directory)
        if repair_id and not plan['conflicts']:
            with install_request.lock():
                current = install_request.current()
                if current.get('id') == repair_id and current.get('phase') == 'repair_required':
                    install_request.finish(current, 'failed', 'Installation rolled back explicitly; task admission restored')
    if plan['conflicts']:
        logger.info(json.dumps({'deferred_tasks': plan['conflicts']}, indent=2))
        return 1
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        logger.error(f'Scheduling installer: {exc}')
        raise SystemExit(1) from None
