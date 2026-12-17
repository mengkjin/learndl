"""Discover running experiment dashboards for monitor and model operations."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

import psutil

from src.automation.paths import ROOT, MONITOR_STATE

__all__ = ['ExperimentRegistry', 'argument', 'KINDS']

KINDS = {'tensorboard': ('tensorboard.main', 6006), 'optuna': ('optuna_dashboard', 8080)}


def argument(args, name, default=''):
    for index, value in enumerate(args):
        if value == name and index + 1 < len(args):
            return args[index + 1]
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
    return default


class ExperimentRegistry:
    """Inspect managed and external experiments without starting a dashboard."""

    def __init__(self, state=MONITOR_STATE):
        self.state = state / 'experiments'
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)

    def discover(self, *, managed_only=False):
        rows = []
        username = psutil.Process().username()
        for process in psutil.process_iter(['pid', 'create_time', 'cmdline', 'username']):
            try:
                args = process.info['cmdline'] or []
                if process.info['username'] != username or process.status() == psutil.STATUS_ZOMBIE:
                    continue
                # Match the actual executable or Python module, never a parent shell/uv command.
                names = [Path(a).name for a in args[:2]]
                module = argument(args, '-m')
                kind = 'tensorboard' if 'tensorboard' in names or module == 'tensorboard.main' else 'optuna' if 'optuna-dashboard' in names or module == 'optuna_dashboard' else None
                if kind is None:
                    continue
                record_path = self.state / f'{process.pid}.json'
                record = json.loads(record_path.read_text()) if record_path.exists() else {}
                owned = record.get('created') == process.info['create_time']
                if managed_only and not owned:
                    continue
                source = argument(args, '--logdir') if kind == 'tensorboard' else next((a for a in args if a.startswith('sqlite:///')), '')
                if source.startswith('sqlite:///'):
                    source = source[len('sqlite:///'):]
                if source:
                    source = str((Path(process.cwd()) / source).resolve())
                port = int(argument(args, '--port', str(KINDS[kind][1])))
                try:
                    ports = [c.laddr.port for c in process.net_connections(kind='inet') if c.status == psutil.CONN_LISTEN]
                    if ports and port not in ports:
                        port = ports[0]
                except psutil.AccessDenied:
                    pass
                url = f'http://127.0.0.1:{port}'
                healthy = False
                try:
                    with urlopen(url, timeout=.5) as response:
                        healthy = response.status == 200
                except OSError:
                    pass
                display = record.get('archive_source') if owned else None
                display = display or source
                rows.append(dict(pid=process.pid, created=process.info['create_time'], kind=kind, source=source,
                                 archive_source=record.get('archive_source', '') if owned else '',
                                 port=port, display_source=str(Path(display).relative_to(ROOT)) if display and Path(display).is_relative_to(ROOT) else display, url=url if healthy else '', status='running' if healthy else 'not ready',
                                 origin='managed' if owned else 'external', controllable=True,
                                 error=record.get('error', '') if owned else '',
                                 ssh=f'ssh -L {port}:127.0.0.1:{port} <host>'))
            except (psutil.Error, OSError, ValueError):
                continue
        return sorted(rows, key=lambda row: (row['created'], row['pid']))
