"""Restart controls rendered in each Monitor service's settings."""
from __future__ import annotations

from html import escape
import json
import os
from urllib.parse import urlsplit

from src.ops.paths import MONITOR_STATE as STATE

__all__ = ['console_port', 'restart_button', 'restart_frame_source']


def console_port(state=STATE):
    try:
        record = json.loads((state / 'console.json').read_text())
        address = urlsplit(record['url'])
        if address.scheme == 'http' and address.hostname == '127.0.0.1' and address.port:
            return address.port
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 8500


def restart_button(service, *, state=STATE):
    return (f'<button class="service-restart" type="button" data-service="{escape(service, quote=True)}" '
            f'data-console-port="{console_port(state)}" data-pid="{os.getpid()}">重启服务</button>')


def restart_frame_source(state=STATE):
    port = console_port(state)
    return f'http://127.0.0.1:{port}/service-restart https://*.ts.net:{port}/service-restart'
