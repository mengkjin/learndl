"""Discover, start and verify registered local monitor workers without importing their UI."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

import psutil

__all__ = ['ServiceGroup', 'SERVICE_GROUPS', 'SERVICES', 'HEALTH_SERVICES', 'MODEL_SERVICES', 'ARCHIVE_SERVICES', 'open_loopback',
           'stop_processes', 'ServiceProcesses']

SERVICES = {
    'tasks': {'zh': '任务中心', 'en': 'Task Center', 'port': 8502, 'entry': 'src.api.task_monitor.launch'},
    'storage': {'zh': '存储洞察', 'en': 'Storage Insights', 'port': 8503, 'entry': 'src.api.learndl_monitor.storage'},
    'compare': {'zh': '模型对比', 'en': 'Model Compare', 'port': 8504, 'entry': 'src.api.learndl_monitor.compare_app'},
    'mail_archive': {'zh': '邮件档案', 'en': 'Mail Archive', 'port': 8506, 'entry': 'src.api.learndl_monitor.mail_archive'},
    'model_preview': {'zh': '模型预览', 'en': 'Model Preview', 'port': 8507, 'entry': 'src.api.learndl_monitor.model_preview'},
    'model_management': {'zh': '模型管理', 'en': 'Model Management', 'port': 8508, 'entry': 'src.api.learndl_monitor.model_management'},
    'experiments': {'zh': '项目控制台', 'en': 'Project Console', 'port': 8505, 'entry': 'src.api.learndl_monitor.experiments'},
}
MODEL_SERVICES = {'preview': 'model_preview', 'manage': 'model_management'}
ARCHIVE_SERVICES = {**MODEL_SERVICES, 'compare': 'compare', 'storage': 'storage',
                    'tasks': 'tasks', 'mail': 'mail_archive'}
HEALTH_SERVICES = ('tasks', 'experiments', 'mail_archive', 'compare', *MODEL_SERVICES.values())

# Local health and control requests must bypass desktop and environment proxies.
open_loopback = build_opener(ProxyHandler({})).open

for _key, _definition in SERVICES.items():
    _definition['port'] = int(os.environ.get(f'LEARNDL_{_key.upper()}_PORT', str(_definition['port'])))


@dataclass(frozen=True)
class ServiceGroup:
    """Workers and detached experiment dashboards owned by a console card."""

    services: tuple[str, ...]
    has_dashboards: bool = False


SERVICE_GROUPS = {
    'experiments': ServiceGroup(tuple(ARCHIVE_SERVICES.values()), has_dashboards=True),
}


def stop_processes(targets: list[psutil.Process]) -> None:
    """Stop identity-checked processes, including processes reaped by another parent."""
    def running(process: psutil.Process) -> bool:
        with suppress(psutil.NoSuchProcess):
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        return False

    for process in targets:
        with suppress(psutil.NoSuchProcess):
            process.terminate()
    _, remaining = psutil.wait_procs(targets, timeout=5)
    remaining = [process for process in remaining if running(process)]
    for process in remaining:
        with suppress(psutil.NoSuchProcess):
            process.kill()
    if remaining:
        _, remaining = psutil.wait_procs(remaining, timeout=3)
        for process in remaining:
            if running(process):
                raise RuntimeError(f'Process {process.pid} did not stop')


class ServiceProcesses:
    """Bind discovery, process ownership and health probes to one checkout's state."""

    def __init__(self, root: Path, state: Path):
        self.root = root.resolve()
        self.state = state
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.status = {key: '' for key in SERVICES}
        self.errors = {key: '' for key in SERVICES}
        self.children: dict[str, subprocess.Popen] = {}

    def discover(self, key):
        return self._discover((key,))[key]

    def _discover(self, keys):
        entries = {key: SERVICES[key]['entry'] for key in keys}
        matches = {key: [] for key in entries}
        username = psutil.Process().username()
        for process in psutil.process_iter(['pid', 'create_time', 'cmdline', 'username']):
            try:
                args = process.info['cmdline'] or []
                if process.info['username'] != username:
                    continue
                found = [key for key, entry in entries.items()
                         if '-m' in args and entry in args]
                if found and Path(process.cwd()).resolve() != self.root:
                    found = []
                if found and process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    for key in found:
                        matches[key].append(process)
            except (psutil.Error, OSError, ValueError):
                continue
        for processes in matches.values():
            processes.sort(key=lambda p: (p.info['create_time'], p.pid))
        return matches

    def snapshots(self, keys):
        return [self.snapshot(key, processes=processes) for key, processes in self._discover(keys).items()]

    def snapshot(self, key, *, processes=None):
        if processes is None:
            processes = self.discover(key)
        process = processes[0] if processes else None
        result = dict(SERVICES[key], id=key, state=self.status[key] or ('running' if process else 'stopped'),
                      error=self.errors[key], pid=process.pid if process else None, created=process.info['create_time'] if process else None, count=len(processes), url='', source='', uptime=0)
        if process:
            result['uptime'] = int(time.time() - float(process.info['create_time']))
            result['source'] = 'managed' if key in self.children and self.children[key].pid == process.pid else 'external'
            try:
                registered_port = None
                try:
                    registered = json.loads((self.state / f'{key}.json').read_text())
                    if registered['pid'] == process.pid and registered['created'] == result['created']:
                        result['source'] = 'managed'
                        registered_port = registered.get('port')
                except (OSError, ValueError, KeyError):
                    pass
                try:
                    ports = sorted({c.laddr.port for c in process.net_connections(kind='inet') if c.status == psutil.CONN_LISTEN})
                except psutil.AccessDenied:
                    ports = []
                if not ports and key in HEALTH_SERVICES:
                    args = process.cmdline()
                    port = registered_port or SERVICES[key]['port']
                    for index, arg in enumerate(args):
                        option, separator, value = arg.partition('=')
                        if option == '--port':
                            if separator:
                                port = int(value)
                            elif index + 1 < len(args):
                                port = int(args[index + 1])
                    ports = [port]
                if ports and key != 'storage':
                    for port in ports:
                        try:
                            with open_loopback(f'http://127.0.0.1:{port}/health', timeout=1):
                                result['port'] = port
                                result['url'] = f'http://127.0.0.1:{port}'
                                break
                        except OSError:
                            continue
                if key == 'storage':
                    record = json.loads((self.state / 'storage.json').read_text())
                    if record['pid'] == process.pid and record['created'] == process.create_time():
                        result['url'] = record['url']
                        with open_loopback(record['url'] + '/status', timeout=1) as response:
                            storage_status = json.load(response)
                        result['snapshot'] = storage_status.get('snapshot', '')
                        if storage_status['busy']:
                            result['state'] = 'scanning'
                        if storage_status['error']:
                            result['error'] = storage_status['error']
                if not result['url'] and not self.status[key]:
                    result['state'] = 'starting'
            except (psutil.Error, OSError, ValueError, KeyError):
                result['url'] = ''
                if not self.status[key]:
                    result['state'] = 'unavailable'
        return result

    def start(self, key, *, port=None):
        definition = SERVICES[key]
        port = definition['port'] if port is None else port
        import socket
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', port))
        args = [sys.executable, '-m', definition['entry']]
        log = self.state / f'{key}.log'
        if log.exists() and log.stat().st_size > 5_000_000:
            log.replace(log.with_suffix('.log.old'))
        with log.open('ab') as output:
            child = subprocess.Popen(args, cwd=self.root, env={**os.environ, f'LEARNDL_{key.upper()}_PORT': str(port)}, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=os.name != 'nt',
                                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
        self.children[key] = child
        if key != 'storage':
            record = self.state / f'{key}.json'
            record.write_text(json.dumps({'pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                                          'root': str(self.root), 'service': key, 'port': port, 'command': args}))
            record.chmod(0o600)
        for _ in range(120):
            if child.poll() is not None:
                raise RuntimeError(f'Service exited ({child.returncode}); see logs')
            address = self.snapshot(key)['url']
            if address:
                try:
                    with open_loopback(address + '/status' if key == 'storage' else address + ('/health' if key in HEALTH_SERVICES else '/_stcore/health'), timeout=1) as response:
                        if response.status == 200:
                            return
                except OSError:
                    pass
            time.sleep(.5)
        raise RuntimeError('Service is still starting; check logs and refresh')
