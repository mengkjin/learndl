"""Project a server's Watchdog registration, execution, and installation status."""
from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import NotRequired, TypedDict

from yaml import YAMLError

from src.automation import version_patch
from src.automation.paths import ROOT, config_directory
from src.automation.scheduling import install_check, install_request, installer
from src.automation.scheduling.config import load_config

__all__ = ['WatchdogStatus', 'watchdog_status']

_UNIT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.@:-]*\.(?:service|timer)')
_READ_ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError)


class _Service(TypedDict):
    unit: str
    monitored: bool
    state: str | None
    result: str | None
    last_exit: str | None
    timer: str | None
    timer_state: str | None
    timer_enabled: str | None


class _Job(TypedDict):
    name: str
    enabled: bool
    interval: int | None
    finished_at: float | None
    failed: bool


class _InstallChange(TypedDict):
    name: str
    action: str


class _Installation(TypedDict):
    phase: str | None
    checked: bool
    changes: list[_InstallChange]


class WatchdogStatus(TypedDict):
    server: bool
    configuration_host: NotRequired[str]
    registered: NotRequired[bool]
    registry_readable: NotRequired[bool]
    heartbeat_at: NotRequired[float | None]
    heartbeat_stale: NotRequired[bool]
    heartbeat_errors: NotRequired[bool]
    services: NotRequired[list[_Service]]
    jobs: NotRequired[list[_Job]]
    installation: NotRequired[_Installation]


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON object')
    return data


def _timestamp(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def _systemd_states(names: set[str]) -> dict[str, dict[str, str]]:
    if not names:
        return {}
    fields = 'Id,LoadState,ActiveState,UnitFileState,Result,ExecMainExitTimestamp'
    command = ['systemctl', 'show', '--all', f'--property={fields}', '--', *sorted(names)]
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=4, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    states = {}
    for block in re.split(r'\n\s*\n', result.stdout.strip()):
        row = dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
        if row.get('Id') in names:
            states[row['Id']] = row
    return states


def _active_state(state: dict[str, str]) -> str | None:
    if state.get('LoadState') == 'not-found':
        return 'not-found'
    return state.get('ActiveState') or None


def _registered_services(units: set[str], watched: set[str], *, live: bool = True) -> list[_Service]:
    services = {name for name in units if name.endswith('.service')} | watched
    # A registered timer can still be inspected if its service is missing.
    services.update(name.removesuffix('.timer') + '.service' for name in units if name.endswith('.timer'))
    states = _systemd_states(units | services) if live else {}
    rows: list[_Service] = []
    for unit in sorted(services, key=lambda name: (name != 'learndl-watchdog.service', name)):
        service_state = states.get(unit, {})
        timer = unit.removesuffix('.service') + '.timer'
        timer_state = states.get(timer, {})
        exit_time = service_state.get('ExecMainExitTimestamp')
        rows.append({
            'unit': unit, 'monitored': unit in watched and unit not in units,
            'state': _active_state(service_state), 'result': service_state.get('Result') or None,
            'last_exit': exit_time if exit_time not in ('', 'n/a', '0') else None,
            'timer': timer if timer in units else None, 'timer_state': _active_state(timer_state),
            'timer_enabled': timer_state.get('UnitFileState') or None,
        })
    return rows


def _inline_jobs(options: dict, history: dict, units: set[str]) -> list[_Job]:
    dedicated = {'git_auto_update': 'learndl-git-update', 'idle_worklist': 'learndl-idle-worklist',
                 'rl_experiment': 'learndl-idle-worklist', 'autofix': 'learndl-autofix', 'baidu_backup': 'learndl-baidu-backup'}
    jobs: list[_Job] = []
    for name, config in sorted(options.items()):
        service = dedicated.get(name) or 'learndl-aux-' + name.replace('_', '-')
        if service + '.service' in units and config.get('enabled'):
            continue
        latest = history.get(name, {})
        interval = config.get('interval_seconds')
        jobs.append({'name': name, 'enabled': bool(config.get('enabled')),
                     'interval': interval if type(interval) is int else None,
                     'finished_at': _timestamp(latest.get('last_finished_at')),
                     'failed': bool(latest.get('last_error'))})
    return jobs


def _installation(directory: Path) -> _Installation:
    try:
        phase = install_request.current().get('phase')
    except _READ_ERRORS:
        phase = 'unavailable'
    result: _Installation = {'phase': phase if isinstance(phase, str) else None, 'checked': False, 'changes': []}
    try:
        # Use the installer comparison without requesting sudo or changing installation state.
        lease = version_patch.code_lease(directory, shared=True) if (directory / 'git_update.lock').is_file() else nullcontext()
        with lease:
            _, plan, *_ = install_check.snapshot()
        differences = plan['differences']
        changes: set[tuple[str, str]] = set()
        for name, change in differences.items():
            unit = name.removesuffix(' state')
            action = change['action']
            if action == 'install' and _UNIT.fullmatch(unit):
                service = unit.rsplit('.', 1)[0] + '.service'
                if name != unit:
                    action = 'timer_state' if change['actual'] else 'check_timer'
                elif change['expected'] is None:
                    action = 'remove'
                elif change['actual'] is None:
                    action = 'add'
                else:
                    action = 'update'
                changes.add((service, action))
            else:
                changes.add(('', action))
        result.update(checked=True, changes=[{'name': name, 'action': action} for name, action in sorted(changes)])
    except _READ_ERRORS:
        pass
    return result


def _configuration_preview() -> WatchdogStatus:
    host = 'mengkjin-server'
    preview: WatchdogStatus = {'server': False, 'configuration_host': host, 'registry_readable': False}
    try:
        config = load_config(config_directory(), host)
        units = set(installer.build_plan(config, ROOT, Path(sys.executable), inspect=False)['units'])
        watchdog = config['watchdog']
        preview.update(registry_readable=True, services=_registered_services(units, set(watchdog['units']), live=False),
                       jobs=_inline_jobs(watchdog['jobs'], {}, units))
    except (*_READ_ERRORS, YAMLError):
        pass
    return preview


def watchdog_status(directory: Path, *, local_server: bool) -> WatchdogStatus:
    """Read the local server or preview its declared registration from this checkout."""
    if not local_server:
        return _configuration_preview()
    response: WatchdogStatus = {'server': True}
    try:
        config = _read(directory / 'installed.json')
        manifest = _read(directory / 'manifest.json')
        installed_units = {name for name in manifest.get('units', {}) if _UNIT.fullmatch(name)}
        watchdog = config.get('watchdog') or {}
        watched = {name for name in watchdog.get('units', []) if _UNIT.fullmatch(name) and name.endswith('.service')}
        response.update(registered=bool(config or installed_units), registry_readable=True,
                        services=_registered_services(installed_units, watched))
        try:
            history = _read(directory.parent / 'task_watchdog' / 'state.json')
        except _READ_ERRORS:
            history = {}
        alerts = history.get('alerts') or {}
        heartbeat = _timestamp(history.get('last_run_at')) or _timestamp(alerts.get('last_check_unix'))
        if heartbeat is None:
            heartbeat = _timestamp(history.get('last_check_unix'))
        tick = watchdog.get('tick_seconds', 60)
        stale_after = max(180, tick * 3) if type(tick) is int else 180
        response.update(heartbeat_at=heartbeat, heartbeat_stale=heartbeat is not None and time.time() - heartbeat > stale_after,
                        heartbeat_errors=bool(history.get('last_job_errors')),
                        jobs=_inline_jobs(watchdog.get('jobs', {}), history.get('jobs', {}), installed_units))
    except _READ_ERRORS:
        response['registry_readable'] = False
    response['installation'] = _installation(directory)
    return response
