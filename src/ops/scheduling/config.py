"""Validated configuration shared by the installer, runner and watchdog."""
from __future__ import annotations

__all__ = [
    'ENTRYPOINTS',
    'EntrypointError',
    'entrypoint_pattern',
    'entrypoint_filename_pattern',
    'resolve_entrypoint',
    'DAYS',
    'calendar_line',
    'JOB_NAMES',
    'IDENTIFIER',
    'runtime_dir',
    'duration',
    'UniqueLoader',
    'read_yaml',
    'schedule_slots',
    'load_config',
    'installed_config',
    'require_installed_config',
]

from collections.abc import Mapping
import json
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from src.ops.paths import ROOT, config_directory

_AUTORUN = Path('scripts/1_autorun')
_ENTRYPOINT_NAMES = {
    'announcement_update': 'announcement_update',
    'storage_insights': 'storage_insights',
    'daily_update': 'daily_update',
    'production_model_update': 'production_model_update',
    'weekly_update': 'weekly_update',
    'rcquant_sec_backfill': 'rcquant_sec_backfill',
    'rcquant_sec_none': 'nightly_maintenance',
    'nightly_maintenance': 'nightly_maintenance',
    'continuous_maintenance': 'continuous_maintenance',
}


# Research scripts are resolved by the workers, outside the calendar task registry.
_TRAINING = Path('scripts/4_train')
_TRAINING_NAMES = {'train_model', 'schedule_model', 'train_rl_experiment',
                   'resume_rl_experiment', 'factor_sequence_verify'}
_ALLOW_HIDDEN = {'rcquant_sec_backfill', 'train_rl_experiment',
                 'resume_rl_experiment', 'factor_sequence_verify'}


def _entrypoint_location(entrypoint: str) -> tuple[Path, str]:
    if entrypoint in _TRAINING_NAMES:
        return _TRAINING, entrypoint
    return _AUTORUN, _ENTRYPOINT_NAMES[entrypoint]


class EntrypointError(ValueError):
    """A registered scheduling script could not be uniquely located."""


def entrypoint_filename_pattern(entrypoint: str) -> str:
    """Filename expression shared by script discovery and historical task records."""
    _, name = _entrypoint_location(entrypoint)
    hidden = r'\.?' if name in _ALLOW_HIDDEN else ''
    return rf'{hidden}(?:[0-9]+_)?{re.escape(name)}\.py'


def entrypoint_pattern(entrypoint: str, root: Path = Path()) -> re.Pattern[str]:
    """Also recognizes old numeric prefixes in the argv of live processes."""
    folder, _ = _entrypoint_location(entrypoint)
    directory = re.escape((root / folder).as_posix())
    return re.compile(rf'{directory}/{entrypoint_filename_pattern(entrypoint)}')


def resolve_entrypoint(entrypoint: str, root: Path = ROOT) -> Path:
    folder, name = _entrypoint_location(entrypoint)
    directory = root / folder
    pattern = entrypoint_pattern(entrypoint, root)
    matches = sorted(path for path in directory.glob('*.py')
                     if pattern.fullmatch(path.as_posix()) and path.is_file())
    if not matches:
        raise EntrypointError(f'Missing script for {entrypoint!r} in {directory} '
                              f'(expected {name}.py with optional numeric prefix)')
    if len(matches) > 1:
        raise EntrypointError(f'Ambiguous script for {entrypoint!r} in {directory}: '
                              + ', '.join(path.name for path in matches))
    return matches[0]


class _Entrypoints(Mapping[str, str]):
    """Existing callers can still look up a checkout-relative script path."""

    def __iter__(self):
        return iter(_ENTRYPOINT_NAMES)

    def __len__(self):
        return len(_ENTRYPOINT_NAMES)

    def __getitem__(self, key):
        return str(resolve_entrypoint(key).relative_to(ROOT))


ENTRYPOINTS = _Entrypoints()
DAYS = ('sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat')
JOB_NAMES = {'cuda_health', 'remote_monitor', 'remote_reports', 'email_outbox', 'task_lifecycle', 'task_timeouts', 'systemd_unit_probe', 'task_monitor_cache', 'idle_worklist', 'rl_experiment', 'git_auto_update', 'cli_recovery', 'autofix', 'baidu_backup', 'continuous_maintenance', 'non_production_model_update'}
IDENTIFIER = re.compile(r'^[a-z][a-z0-9_]*$')


def calendar_line(day: int, minute: int, timezone: str) -> str:
    return f'OnCalendar={DAYS[day].title()} *-*-* {minute // 60:02}:{minute % 60:02}:00 {timezone}'


def runtime_dir() -> Path:
    from src.proj import PATH
    return PATH.runtime / 'scheduling'


def duration(value: Any) -> float | None:
    if value is None:
        return None
    match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)(s|m|h|d)', str(value))
    if not match or float(match[1]) <= 0:
        raise ValueError(f'Invalid positive duration: {value!r}')
    return float(match[1]) * {'s': 1, 'm': 60, 'h': 3600, 'd': 86400}[match[2]]


class UniqueLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently changing a schedule."""


def _mapping(loader: UniqueLoader, node: yaml.MappingNode) -> dict:
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f'Duplicate configuration key: {key}')
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path: Path) -> dict:
    value = yaml.load(path.read_text(), Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError(f'Expected mapping: {path}')
    return value


def _keys(value: dict, allowed: set[str]) -> None:
    if extra := set(value) - allowed:
        raise ValueError(f'Unknown configuration keys: {extra}')


def schedule_slots(schedule: dict) -> set[tuple[int, int]]:
    """Return (weekday, minute-of-day) in cron's Sunday-zero convention."""
    _keys(schedule, {'task', 'days', 'times', 'every_minutes'})
    if 'every_minutes' in schedule:
        interval = schedule['every_minutes']
        if type(interval) is not int or interval <= 0 or 1440 % interval:
            raise ValueError('every_minutes must be a positive divisor of 1440')
        if 'times' in schedule or 'days' in schedule:
            raise ValueError('every_minutes cannot be combined with days/times')
        return {(day, minute) for day in range(7) for minute in range(0, 1440, interval)}
    days = schedule.get('days', 'daily')
    if days != 'daily' and (not isinstance(days, list) or not days):
        raise ValueError('days must be daily or a nonempty weekday list')
    weekdays = range(7) if days == 'daily' else [DAYS.index(day) for day in days]
    times = schedule.get('times', [])
    if not isinstance(times, list) or not times:
        raise ValueError('times must be a nonempty list')
    minutes = []
    for value in times:
        if not isinstance(value, str) or not re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', value):
            raise ValueError(f'Invalid time: {value!r}')
        hour, minute = map(int, value.split(':'))
        minutes.append(hour * 60 + minute)
    return {(day, minute) for day in weekdays for minute in minutes}


def load_config(directory: Path, host: str) -> dict:
    directory = config_directory(directory)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', host):
        raise ValueError('Invalid host name')
    settings = read_yaml(directory / 'hosts' / f'{host}.yaml')
    _keys(settings, {'timezone', 'default_backend', 'include', 'overrides'})
    ZoneInfo(settings['timezone'])
    if settings['default_backend'] not in {'cron', 'systemd'}:
        raise ValueError('default_backend must be cron or systemd')
    tasks_doc = read_yaml(directory / 'tasks.yaml')
    _keys(tasks_doc, {'tasks'})
    tasks = tasks_doc['tasks']
    schedules: dict = {}
    watchdog: dict | None = None
    for name in settings['include']:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('Include escapes configuration directory')
        document = read_yaml(path)
        _keys(document, {'schedules', 'watchdog'})
        for key, value in document.get('schedules', {}).items():
            if key in schedules:
                raise ValueError(f'Duplicate schedule: {key}')
            schedules[key] = value
        if 'watchdog' in document:
            if watchdog is not None:
                raise ValueError('Duplicate watchdog configuration')
            watchdog = document['watchdog']
    for key, override in settings.get('overrides', {}).items():
        if key not in tasks:
            raise ValueError(f'Unknown task override: {key}')
        _keys(override, {'backend', 'enabled', 'times', 'days', 'priority'})
        tasks[key].update({k: v for k, v in override.items() if k in {'backend', 'enabled', 'priority'}})
        time_override = {k: v for k, v in override.items() if k in {'times', 'days'}}
        for schedule in schedules.values():
            if schedule['task'] == key and time_override:
                schedule.pop('every_minutes', None)
                schedule.update(time_override)
    for key, task in tasks.items():
        if not IDENTIFIER.fullmatch(key):
            raise ValueError(f'Invalid task ID: {key}')
        _keys(task, {'entrypoint', 'args', 'lock_group', 'overlap', 'wait_timeout_seconds', 'timeout', 'backend', 'enabled', 'channel', 'window', 'priority'})
        if task['entrypoint'] not in _ENTRYPOINT_NAMES or not IDENTIFIER.fullmatch(task['lock_group']):
            raise ValueError(f'Invalid entrypoint/lock for {key}')
        if task['overlap'] not in {'skip', 'wait'}:
            raise ValueError(f'Invalid overlap policy for {key}')
        if not isinstance(task['args'], list) or not all(isinstance(arg, str) and '\n' not in arg for arg in task['args']):
            raise ValueError('args must be a list of single-line strings')
        # Only documented, typed options may cross the privileged installation boundary.
        allowed_args = {
            'daily_update': [[], ['--forfeit_if_done', 'False'], ['--forfeit_if_done', 'True']],
            'rcquant_sec_backfill': [[], ['--max_days', 'none']],
        }.get(task['entrypoint'], [[]])
        if task['args'] not in allowed_args:
            raise ValueError(f'Unsupported arguments for {key}')
        task['timeout_seconds'] = duration(task.pop('timeout', None))
        task.setdefault('wait_timeout_seconds', 1800)
        if type(task['wait_timeout_seconds']) is not int or task['wait_timeout_seconds'] <= 0:
            raise ValueError('wait_timeout_seconds must be positive')
        task.setdefault('priority', 0)
        if type(task['priority']) is not int:
            raise ValueError('Task priority must be an integer')
        task.setdefault('channel', 'data')
        task.setdefault('window', None)
        if task['channel'] not in {'data', 'independent'} or task['window'] not in {None, 'rcquant_evening'}:
            raise ValueError(f'Invalid channel/window for {key}')
        task.setdefault('backend', settings['default_backend'])
        task.setdefault('enabled', True)
        if task['backend'] not in {'cron', 'systemd'} or type(task['enabled']) is not bool:
            raise ValueError('Invalid task backend/enabled')
    for key, schedule in schedules.items():
        if not IDENTIFIER.fullmatch(key) or schedule['task'] not in tasks:
            raise ValueError(f'Invalid schedule: {key}')
        schedule_slots(schedule)
    if watchdog is None:
        raise ValueError('A watchdog configuration is required')
    _keys(watchdog, {'tick_seconds', 'jobs', 'units'})
    tick = watchdog['tick_seconds']
    if type(tick) is not int or tick < 60 or tick % 60 or 3600 % tick:
        raise ValueError('tick_seconds must be a whole-minute divisor of 3600')
    if not isinstance(watchdog['units'], list) or any(not re.fullmatch(r'[A-Za-z0-9_.@:-]+', unit) for unit in watchdog['units']):
        raise ValueError('Invalid systemd unit list')
    if any(unit.startswith(('learndl-schedule-', 'learndl-lane-', 'learndl-aux-')) or unit in {'learndl-git-update.service', 'learndl-watchdog.service', 'learndl-idle-worklist.service', 'learndl-autofix.service', 'learndl-deferred.service'} for unit in watchdog['units']):
        raise ValueError('Scheduled oneshot units cannot be probed as persistent services')
    for key, job in watchdog['jobs'].items():
        if key not in JOB_NAMES:
            raise ValueError(f'Unknown maintenance job: {key}')
        # Accept the retired auto_reboot field in existing installation snapshots.
        if key == 'cuda_health' and type(job.get('auto_reboot', False)) is not bool:
            raise ValueError('cuda_health auto_reboot must be boolean')
        _keys(job, ({'auto_reboot'} if key == 'cuda_health' else set()) | {'enabled', 'interval_seconds', 'max_sources', 'max_seconds'} |
              ({'max_gpu_memory_percent', 'progress_timeout_seconds', 'recovery_enabled',
                'recovery_max_retries', 'recovery_delay_seconds', 'recovery_min_available_memory_percent'}
               if key == 'idle_worklist' else set()) |
              ({'retry_failed_patch_on_update'} if key == 'git_auto_update' else set()))
        if key == 'git_auto_update' and (type(job.get('max_seconds', 45)) is not int or not 10 <= job.get('max_seconds', 45) <= 60):
            raise ValueError('git_auto_update max_seconds must be between 10 and 60')
        if key == 'git_auto_update' and type(job.get('retry_failed_patch_on_update', True)) is not bool:
            raise ValueError('git_auto_update retry_failed_patch_on_update must be a boolean')
        if key == 'rl_experiment' and job.get('enabled') and not watchdog['jobs'].get('task_timeouts', {}).get('enabled'):
            raise ValueError('rl_experiment requires task_timeouts supervision')
        if key == 'non_production_model_update' and job.get('enabled') and not watchdog['jobs'].get('idle_worklist', {}).get('enabled'):
            raise ValueError('non_production_model_update requires the idle_worklist worker')
        if key == 'idle_worklist':
            if type(job.get('recovery_enabled', True)) is not bool:
                raise ValueError('recovery_enabled must be a boolean')
            for option, default, minimum in [('recovery_max_retries', 3, 0), ('recovery_delay_seconds', 900, 60)]:
                value = job.get(option, default)
                if type(value) is not int or value < minimum:
                    raise ValueError(f'{option} must be an integer >= {minimum}')
            available = job.get('recovery_min_available_memory_percent', 20)
            if type(available) not in (int, float) or not 0 < available <= 100:
                raise ValueError('recovery_min_available_memory_percent must be in (0,100]')
            percent = job.get('max_gpu_memory_percent', 20)
            limit = job.get('progress_timeout_seconds', 43200)
            if type(percent) not in (int, float) or not 0 < percent <= 100:
                raise ValueError('max_gpu_memory_percent must be in (0,100]')
            if type(limit) is not int or limit <= 0:
                raise ValueError('progress_timeout_seconds must be positive')
            if job.get('enabled') and not watchdog['jobs'].get('task_timeouts', {}).get('enabled'):
                raise ValueError('idle_worklist requires task_timeouts supervision')
        minimum = 15 if key == 'remote_monitor' else tick
        divisor = 15 if key == 'remote_monitor' else 60
        if type(job['enabled']) is not bool or type(job['interval_seconds']) is not int or job['interval_seconds'] < minimum or job['interval_seconds'] % divisor:
            raise ValueError(f'Invalid maintenance interval/enabled: {key}')
        for option in ('max_sources', 'max_seconds'):
            if option in job and (type(job[option]) is not int or job[option] <= 0):
                raise ValueError(f'Invalid {option}')
    if watchdog['jobs'].get('autofix', {}).get('enabled') and settings['default_backend'] != 'systemd':
        raise ValueError('Autofix requires the systemd backend')
    return {'version': 1, 'host': host, 'timezone': settings['timezone'], 'default_backend': settings['default_backend'],
            'tasks': tasks, 'schedules': schedules, 'watchdog': watchdog}


def installed_config() -> dict | None:
    path = runtime_dir() / 'installed.json'
    if not path.exists():
        return None
    return json.loads(path.read_text())


def require_installed_config() -> dict:
    """Installed scheduler document. Missing installation is a hard failure."""
    config = installed_config()
    if config is None:
        raise RuntimeError('scheduler is not installed')
    return config
