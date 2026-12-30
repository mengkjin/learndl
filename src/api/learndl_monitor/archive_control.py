"""Identity-checked loopback requests used by the archive and its controller."""
from __future__ import annotations

import json
import re
from urllib.parse import urlsplit
from urllib.request import Request

import psutil

from src.api.web.access import ROLE_HEADER
from src.api.web.service_code import changed_code
from src.ops.monitor_services import open_loopback
from src.ops.paths import ROOT, MONITOR_STATE as STATE

__all__ = ['registered_request', 'service_code_changes', 'probe_service_code', 'LegacyRegistrationMissing']

_LEGACY_ENTRYPOINTS = {
    'tasks': 'src/api/task_monitor/launch.py',
    'mail_archive': 'src/api/learndl_monitor/library_server.py',
}


class LegacyRegistrationMissing(FileNotFoundError):
    """A worker that can run without registering a control endpoint."""


def registered_request(service: str, path: str, body: bytes | None = None, *, guest: bool = False,
                       timeout: float = 10, state=STATE):
    filename = f'{service}.json' if service in ('console', 'storage') else f'{service}.control.json'
    try:
        record = json.loads((state / filename).read_text())
    except FileNotFoundError as exc:
        if service in _LEGACY_ENTRYPOINTS:
            raise LegacyRegistrationMissing(str(exc)) from exc
        raise
    process = psutil.Process(record['pid'])
    if process.create_time() != record['created'] or process.status() == psutil.STATUS_ZOMBIE:
        raise ValueError('Service registration expired')
    prefix = ''
    if service in ('console', 'storage'):
        address = urlsplit(record['url'])
        if address.scheme != 'http' or address.hostname != '127.0.0.1':
            raise ValueError('Invalid service address')
        port = address.port
        if service == 'storage':
            prefix = address.path
            if not re.fullmatch(r'/[A-Za-z0-9_-]{43}', prefix):
                raise ValueError('Invalid storage registration')
    else:
        port = record['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Invalid service port')
    origin = f'http://127.0.0.1:{port}'
    headers = {'Origin': origin}
    if service != 'storage':
        headers['Authorization'] = 'Bearer ' + record['token']
    if guest:
        headers[ROLE_HEADER] = 'guest'
    if body is not None:
        headers['Content-Type'] = 'application/json'
    return open_loopback(Request(origin + prefix + path, data=body, headers=headers), timeout=timeout)


def probe_service_code(service: str, *, state=STATE) -> tuple[list[str], bool]:
    endpoint = '/restart-needed' if service == 'storage' else '/api/restart-needed'
    with registered_request(service, endpoint, timeout=2, state=state) as response:
        result = json.load(response)
        return result['files'], result.get('content_verified') is True


def service_code_changes(service: str, *, started: float | None = None, state=STATE, verified_only=False) -> list[str]:
    try:
        files, verified = probe_service_code(service, state=state)
        return files if not verified_only or verified else []
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        # The standalone task and mail processes predate control registration.
        # Their imported entry modules provide the first restart after rollout.
        if verified_only:
            return []
        if started is None or service not in _LEGACY_ENTRYPOINTS:
            raise
        return changed_code([ROOT / _LEGACY_ENTRYPOINTS[service]], started)
