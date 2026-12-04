"""Operator permissions shared by the loopback services and phone gateway."""
from __future__ import annotations

import re

__all__ = [
    'ROLE_HEADER', 'FORWARDED_HEADERS', 'GUEST_SERVICES', 'ADMIN_REQUIRED',
    'is_guest', 'role_page', 'permits_guest_action', 'project_origin',
]

ROLE_HEADER = 'X-LearnDL-Role'
FORWARDED_HEADERS = ('X-Forwarded-For', 'X-Forwarded-Host', 'X-Forwarded-Proto')
GUEST_SERVICES = frozenset(('tasks', 'storage', 'compare', 'mail_archive', 'model_preview', 'experiments'))
ADMIN_REQUIRED = 'This operation requires an administrator.'


def is_guest(headers):
    # These loopback servers trust local operators. A forwarded request can
    # only narrow that trust, even if an outdated gateway omits the role.
    return any(name in headers for name in (ROLE_HEADER, *FORWARDED_HEADERS))


def role_page(page, headers):
    return page.replace('__MONITOR_ROLE__', 'guest' if is_guest(headers) else 'admin')


def project_origin(headers, service):
    """Return the browser origin for a project service reached via this request."""
    from .services import SERVICES

    port = SERVICES[service]['port']
    if is_guest(headers):
        host = headers.get('X-Forwarded-Host', '').partition(':')[0]
        if headers.get('X-Forwarded-Proto') == 'https' and re.fullmatch(r'[a-z0-9-]+\.[a-z0-9.-]+\.ts\.net', host):
            return f'https://{host}:{port}'
    return f'http://127.0.0.1:{port}'


def _guest_can_exit(target: str) -> bool:
    from .services import SERVICE_GROUPS

    if target not in GUEST_SERVICES:
        return False
    group = SERVICE_GROUPS.get(target)
    return group is None or all(_guest_can_exit(child) for child in group.services)


def permits_guest_action(service, path, data):
    action = data.get('action')
    if service == 'console':
        if path == '/api/restart-services':
            targets = data.get('targets')
            return isinstance(targets, list) and all(
                isinstance(target, dict) and isinstance(target.get('id'), str)
                and target['id'] in GUEST_SERVICES for target in targets)
        if path in ('/api/preferences', '/api/restart'):
            return True
        target = data.get('service')
        if path == '/api/action' and action == 'exit':
            return isinstance(target, str) and _guest_can_exit(target)
        return (path == '/api/action' and action in ('start', 'stop', 'restart', 'scan')
                and isinstance(target, str) and target in GUEST_SERVICES)
    if service == 'tasks':
        return path in ('/api/remote/reload', '/api/kill/prepare', '/api/kill/confirm')
    if path != '/api/action':
        return False
    if service == 'mail_archive':
        return action in ('open_attachment', 'folder', 'set_mail_annotation')
    if service == 'model_preview':
        return action in ('start', 'stop')
    return service == 'experiments' and action in (
        'start', 'start_model', 'stop', 'restart', 'stop_all', 'limit', 'email', 'model_service',
    )
