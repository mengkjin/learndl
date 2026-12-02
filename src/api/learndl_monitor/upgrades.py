"""Console operations and read-only warning projections for host maintenance."""
from __future__ import annotations

import shlex
from typing import NotRequired, TypedDict

from src.automation import upgrade_requests as requests
from src.automation.scheduling.config import runtime_dir

from .services import ROOT

__all__ = ['preview', 'submit', 'installation_status', 'installation_preview', 'start_desktop_worker']


class _InstallationPreview(TypedDict):
    status: dict | None
    host: str
    preview: str
    defer: str
    changes: NotRequired[dict[str, str]]
    differences: NotRequired[dict]
    impact: NotRequired[dict]
    error: NotRequired[str]


_INSTALLATION_PHASES = {
    'registering': ('正在登记安装', 'Registering installation'),
    'waiting': ('等待空闲', 'Waiting for an idle window'),
    'draining': ('正在排空任务', 'Draining tasks'),
    'installing': ('正在安装', 'Installing'),
    'repair_required': ('需要修复安装', 'Installation repair required'),
    'success': ('安装已完成', 'Installation completed'),
    'cancelled': ('安装已取消或过期', 'Installation cancelled or expired'),
    'failed': ('安装失败', 'Installation failed'),
}


def preview():
    return requests.preview(ROOT, runtime_dir())


def submit(identifier):
    return requests.submit(ROOT, runtime_dir(), identifier)


def installation_status(directory):
    from src.automation.scheduling import install_request

    check = requests.read(directory, 'installation-check.json')
    row = install_request.current()
    event = check.get('event')
    phase = row.get('phase')
    if event in (None, 'current', 'retiming completed') and phase not in install_request.ACTIVE:
        return None
    latest_request = phase in install_request.ACTIVE or row.get('updated_at', 0) >= check.get('checked_at', 0)
    if (phase == 'success' and row.get('verification', {}).get('result') == 'verified'
            and event in {'authorization required', 'blocked by installation transaction'}
            and check.get('checked_at') and latest_request):
        return None
    label = _INSTALLATION_PHASES.get(phase) if latest_request and phase is not None else None
    return {'label': label or ('安装差异待核对', 'Installation changes to review'),
            'phase': phase if latest_request else None, 'reason': row.get('reason') if latest_request else event,
            'expires_at': row.get('expires_at') if latest_request else None}


def installation_preview():
    from src.automation.scheduling import install_check

    if requests.execution_mode() == 'desktop':
        raise ValueError('Scheduling installation is available on a managed host.')
    directory = runtime_dir()
    location = install_check.context()
    args = ' --host ' + shlex.quote(location['host']) + ' --config-dir ' + shlex.quote(location['config_dir'])
    command = 'bash runs/install_schedules.sh '
    result = _InstallationPreview(status=installation_status(directory), host=location['host'],
                                  preview=command + 'plan' + args + ' --diff', defer=command + 'defer' + args)
    try:
        from src.automation.version_patch import code_lease
        with code_lease(directory, shared=True):
            _, plan, _, _, _, changes = install_check.snapshot()
            result.update(changes=changes, differences=plan['differences'], impact=plan['impact'])
    except Exception as exc:
        result['error'] = str(exc)
    return result


def start_desktop_worker(stop, execution_lock):
    from threading import Thread

    def loop():
        from src.automation.console import logger

        while not stop.wait(3):
            try:
                with execution_lock:
                    if not stop.is_set():
                        requests.desktop_tick(ROOT, runtime_dir())
            except Exception as exc:
                logger.error('Could not process Monitor upgrade request: %s', exc)
                if stop.wait(15):
                    break

    Thread(target=loop, name='monitor-upgrade', daemon=True).start()
