"""Console operations and read-only warning projections for host maintenance."""
from __future__ import annotations

import shlex
import subprocess
import sys
import time
from typing import NotRequired, TypedDict

from src.ops import upgrade_requests as requests
from src.ops.scheduling.config import runtime_dir

from .services import ROOT, STATE, SERVICES
from src.ops.scheduling.checkout import clean_head
from src.ops.scheduling.desktop_status import FETCH_INTERVAL, read_progress
from .preferences import Preferences

__all__ = ['preview', 'submit', 'installation_status', 'installation_preview', 'start_desktop_worker', 'desktop_upgrade_status', 'validate_desktop_upgrade_setting']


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
    from src.ops.scheduling import install_request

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
    from src.ops.scheduling import install_check

    if requests.execution_mode() == 'desktop':
        raise ValueError('Scheduling installation is available on a managed host.')
    directory = runtime_dir()
    location = install_check.context()
    args = ' --host ' + shlex.quote(location['host']) + ' --config-dir ' + shlex.quote(location['config_dir'])
    command = 'bash runs/install_schedules.sh '
    result = _InstallationPreview(status=installation_status(directory), host=location['host'],
                                  preview=command + 'plan' + args + ' --diff', defer=command + 'defer' + args)
    try:
        from src.ops.patch_admission import code_lease
        with code_lease(directory, shared=True):
            _, plan, _, _, _, changes = install_check.snapshot()
            result.update(changes=changes, differences=plan['differences'], impact=plan['impact'])
    except Exception as exc:
        result['error'] = str(exc)
    return result


def desktop_upgrade_status():
    try:
        if requests.execution_mode() != 'desktop':
            return {'available': False}
        return {'available': True, **read_progress(runtime_dir())}
    except (OSError, ValueError):
        return {'available': True, 'phase': 'error', 'reason': 'Could not read automatic upgrade progress'}


def validate_desktop_upgrade_setting(data):
    if data.get('desktop_auto_upgrade') is True and requests.execution_mode() != 'desktop':
        raise ValueError('Local automatic upgrade is only available on an unmanaged desktop')


def start_desktop_worker(stop, execution_lock):
    from threading import Thread

    preferences = Preferences(STATE, SERVICES)

    def loop():
        from src.proj.log import Logger

        candidate = None
        clean_since = last_run = 0.0
        while not stop.wait(3):
            try:
                with execution_lock:
                    if stop.is_set():
                        return
                    directory = runtime_dir()
                    request = requests.read(directory)
                    progress = read_progress(directory)
                    enabled = preferences.read()['desktop_auto_upgrade'] and requests.execution_mode() == 'desktop'
                    verifying = progress.get('phase') == 'checkout'
                    manual = request.get('phase') in requests.ACTIVE and not request.get('automatic')
                    if manual and request.get('mode') == 'desktop':
                        subprocess.run([sys.executable, '-m', 'src.api.learndl_monitor.desktop_upgrade', '--manual'],
                                       cwd=ROOT, check=True)
                        candidate = None
                        continue
                    if not enabled and not verifying:
                        if request.get('automatic') and request.get('phase') == 'queued':
                            requests.cancel_automatic(directory)
                        requests.desktop_tick(ROOT, directory)
                        candidate = None
                        continue
                    head = clean_head(ROOT)
                    now = time.monotonic()
                    if candidate != head:
                        candidate, clean_since = head, now
                    if not head or now - clean_since < 30 or now - last_run < 15:
                        continue
                    if (progress.get('head') == head and progress.get('phase') == 'ready'
                            and time.time() - progress.get('checked_at', 0) < FETCH_INTERVAL
                            and request.get('phase') not in requests.ACTIVE):
                        continue
                    last_run = now
                    # The child that changes Git exits. A new interpreter verifies and applies patches.
                    subprocess.run([sys.executable, '-m', 'src.api.learndl_monitor.desktop_upgrade', head],
                                   cwd=ROOT, check=True)
            except Exception as exc:
                Logger.error(f'Could not process Monitor upgrade request: {exc}')
                if stop.wait(15):
                    return

    Thread(target=loop, name='monitor-upgrade', daemon=True).start()
