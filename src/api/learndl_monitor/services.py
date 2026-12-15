"""Service definitions, identity-checked discovery, and background operations."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import wraps
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener
from urllib.parse import urlsplit

import portalocker
import psutil

__all__ = [
    'ROOT', 'STATE', 'SERVICES', 'MODEL_SERVICES', 'ARCHIVE_SERVICES', 'SERVICE_GROUPS',
    'ServiceGroup', 'Manager', 'open_loopback', 'stop_processes', 'service_activity', 'guard_service_actions',
]
ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / '.local_resources' / 'learndl_monitor'
SERVICES = {
    'tasks': {'zh': '任务中心', 'en': 'Task Center', 'port': 8502, 'entry': 'src.api.task_monitor.launch'},
    'storage': {'zh': '存储洞察', 'en': 'Storage Insights', 'port': 8503, 'entry': 'src.api.learndl_monitor.storage'},
    'research': {'zh': '研究工作台', 'en': 'Research Workbench', 'port': 8501, 'entry': 'src/api/interactive/launch.py'},
    'compare': {'zh': '模型对比', 'en': 'Model Compare', 'port': 8504, 'entry': 'src.api.learndl_monitor.compare_app'},
    'mail_archive': {'zh': '邮件档案', 'en': 'Mail Archive', 'port': 8506, 'entry': 'src.api.learndl_monitor.mail_archive'},
    'model_preview': {'zh': '模型预览', 'en': 'Model Preview', 'port': 8507, 'entry': 'src.api.learndl_monitor.model_preview'},
    'model_management': {'zh': '模型管理', 'en': 'Model Management', 'port': 8508, 'entry': 'src.api.learndl_monitor.model_management'},
    'experiments': {'zh': '项目控制台', 'en': 'Project Console', 'port': 8505, 'entry': 'src.api.learndl_monitor.experiments'},
}
MODEL_SERVICES = {'preview': 'model_preview', 'manage': 'model_management'}
ARCHIVE_SERVICES = {**MODEL_SERVICES, 'compare': 'compare', 'storage': 'storage',
                    'tasks': 'tasks', 'mail': 'mail_archive'}
MODULE_SERVICES = ('tasks', 'storage', 'experiments', 'mail_archive', 'compare', *MODEL_SERVICES.values())
HEALTH_SERVICES = ('tasks', 'experiments', 'mail_archive', 'compare', *MODEL_SERVICES.values())

# Local health and control requests must bypass desktop and environment proxies.
open_loopback = build_opener(ProxyHandler({})).open

for _key, _definition in SERVICES.items():
    _definition['port'] = int(os.environ.get(f'LEARNDL_{_key.upper()}_PORT', str(_definition['port'])))


def service_activity(state: Path, key: str, *, shared=False):
    """Exclude service actions while an automatic restart replaces their worker."""
    mode = portalocker.LOCK_SH if shared else portalocker.LOCK_EX
    return portalocker.Lock(state / f'{key}.activity.lock', timeout=0, fail_when_locked=True,
                            flags=mode | portalocker.LOCK_NB)


def guard_service_actions(state: Path, key: str, *, enabled=True):
    def decorate(method):
        if not enabled:
            return method

        @wraps(method)
        def guarded(handler):
            lock = service_activity(state, key, shared=True)
            try:
                lock.acquire()
            except portalocker.exceptions.LockException:
                return handler.reply({'error': 'A service operation is in progress. Try again shortly.'}, 409)
            try:
                return method(handler)
            finally:
                lock.release()
        return guarded
    return decorate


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


@dataclass(frozen=True)
class ServiceGroup:
    """Services and detached instances owned by a console card."""

    services: tuple[str, ...]
    managed_processes: Callable[[Path], list[psutil.Process]] | None = None


def _archive_processes(state: Path) -> list[psutil.Process]:
    from .experiments import Instances

    return Instances(state).managed_processes()


SERVICE_GROUPS = {
    'experiments': ServiceGroup(tuple(ARCHIVE_SERVICES.values()), _archive_processes),
}


class _ServiceBusy(ValueError):
    pass


class Manager:
    """Serialize operations per service and rediscover real processes on every request."""

    def __init__(self):
        STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.locks = {key: threading.Lock() for key in SERVICES}
        self.status = {key: '' for key in SERVICES}
        self.errors = {key: '' for key in SERVICES}
        self._restart_lock = threading.Lock()
        self._restart_batch = None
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
                         if key in MODULE_SERVICES and '-m' in args and entry in args]
                if found and Path(process.cwd()).resolve() != ROOT:
                    found = []
                if 'run' in args and any(Path(arg).name == 'streamlit' for arg in args):
                    scripts = [Path(arg) for arg in args if arg.endswith('.py')]
                    paths = {(path if path.is_absolute() else Path(process.cwd()) / path).resolve() for path in scripts}
                    for key, entry in entries.items():
                        if key not in MODULE_SERVICES and ROOT / entry in paths:
                            found.append(key)
                    if 'compare' in entries and ROOT / 'src/api/learndl_monitor/compare_app.py' in paths:
                        found.append('compare')
                    # Discover a pre-upgrade Task Center so Restart can replace it.
                    if 'tasks' in entries and 'tasks' not in found and ROOT / 'src/api/task_monitor/launch.py' in paths:
                        found.append('tasks')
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
        result['has_subservices'] = key in SERVICE_GROUPS
        if process:
            result['uptime'] = int(time.time() - float(process.info['create_time']))
            result['source'] = 'managed' if key in self.children and self.children[key].pid == process.pid else 'external'
            try:
                registered_port = None
                try:
                    registered = json.loads((STATE / f'{key}.json').read_text())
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
                        if option in {'--port', '--server.port'}:
                            if separator:
                                port = int(value)
                            elif index + 1 < len(args):
                                port = int(args[index + 1])
                    ports = [port]
                if not ports and key not in MODULE_SERVICES:
                    args = process.cmdline()
                    port = SERVICES[key]['port']
                    for i, arg in enumerate(args):
                        if arg == '--server.port' and i + 1 < len(args):
                            port = int(args[i + 1])
                        elif arg.startswith('--server.port='):
                            port = int(arg.split('=', 1)[1])
                    with open_loopback(f'http://127.0.0.1:{port}/_stcore/health', timeout=1):
                        ports = [port]
                if ports and key != 'storage':
                    for port in ports:
                        try:
                            path = '/health' if key in HEALTH_SERVICES else '/_stcore/health'
                            if key == 'tasks' and SERVICES[key]['entry'] not in process.cmdline():
                                path = '/_stcore/health'
                            with open_loopback(f'http://127.0.0.1:{port}{path}', timeout=1):
                                result['port'] = port
                                result['url'] = f'http://127.0.0.1:{port}'
                                break
                        except OSError:
                            continue
                if key == 'storage':
                    record = json.loads((STATE / 'storage.json').read_text())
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

    def restart_status(self):
        with self._restart_lock:
            if self._restart_batch is None:
                return None
            return {'id': self._restart_batch['id'], 'active': self._restart_batch['active'],
                    'affected': self._restart_batch['affected'],
                    'services': self._restart_batch['services'].copy()}

    def restart_running(self, targets, *, affected=False, retry=False, automatic_check: Callable[[], bool] | None = None,
                        on_skip: Callable[[dict, str], None] | None = None):
        if not isinstance(targets, list) or not 1 <= len(targets) <= 100:
            raise ValueError('Select one or more running services')
        confirmed = {}
        for target in targets:
            if not isinstance(target, dict):
                raise ValueError('Invalid service identity')
            service, kind, pid, created = (target.get(k) for k in ('id', 'kind', 'pid', 'created'))
            if type(pid) is not int or type(created) not in (int, float):
                raise ValueError('Invalid process identity')
            if isinstance(service, str) and service in SERVICES and kind is None:
                key = service
            elif service is None and kind in ('tensorboard', 'optuna'):
                key = f'{kind}:{pid}'
            else:
                raise ValueError('Invalid service identity')
            if key in confirmed:
                raise ValueError('Duplicate service identity')
            confirmed[key] = {'id': service, 'kind': kind, 'pid': pid, 'created': created}
        with self._restart_lock:
            if self._restart_batch and self._restart_batch['active']:
                raise ValueError('A service restart batch is already running')
            previous = self._restart_batch
            retry_sources = {}
            if retry:
                if previous is None:
                    raise ValueError('No restart batch to retry')
                for key, target in confirmed.items():
                    prior = previous['services'].get(key)
                    if not prior or prior['state'] != 'failed' or any(prior[field] != value for field, value in target.items()):
                        raise ValueError('Retry only failed targets from the previous batch')
                    retry_sources[key] = previous['sources'].get(key)
                affected = previous['affected']
            carry = {}
            if previous and previous['automatic'] and (automatic_check is not None or retry):
                carry = {key: row for key, row in previous['services'].items()
                         if row['state'] == 'failed' and key not in confirmed}
                for key in carry:
                    if key in previous['sources']:
                        retry_sources[key] = previous['sources'][key]
            batch = {'id': secrets.token_hex(12), 'active': True, 'affected': affected, 'sources': retry_sources,
                     'automatic': automatic_check is not None or bool(carry),
                     'services': {**carry, **{key: {**target, 'state': 'pending'} for key, target in confirmed.items()}}}
            self._restart_batch = batch

        def record(key, state, error=''):
            with self._restart_lock:
                batch['services'][key] = {**confirmed[key], 'state': state, 'error': error}

        def skip(key, reason):
            record(key, 'skipped')
            if on_skip is not None:
                on_skip(confirmed[key], reason)

        def run():
            from .archive_control import service_code_changes
            from .experiments import Instances
            from .service_code import dashboard_code

            try:
                for key in sorted(confirmed, key=lambda item: item == 'experiments'):
                    target = confirmed[key]
                    service, kind, pid, created = (target[k] for k in ('id', 'kind', 'pid', 'created'))
                    try:
                        if service:
                            current = self.snapshot(service)
                            if retry and current['state'] == 'stopped' and not current['pid']:
                                record(key, 'restarting')
                                self.submit(service, 'start', None).join()
                            else:
                                if current['state'] != 'running' or (current['pid'], current['created']) != (pid, created):
                                    skip(key, 'deferred')
                                    continue
                                automatic = automatic_check is not None
                                guard = service_activity(STATE, service) if automatic else nullcontext()
                                try:
                                    with guard:
                                        if automatic_check is not None and (
                                                self.snapshot(service)['state'] != 'running' or not automatic_check()):
                                            skip(key, 'deferred')
                                            continue
                                        if affected and not service_code_changes(
                                                service, started=created, verified_only=automatic):
                                            skip(key, 'checking')
                                            continue
                                        record(key, 'restarting')
                                        if automatic_check is None:
                                            self.submit(service, 'restart', pid, created).join()
                                        else:
                                            self.submit(service, 'restart', pid, created, preflight=automatic_check).join()
                                except (portalocker.exceptions.LockException, _ServiceBusy):
                                    if not automatic:
                                        raise
                                    skip(key, 'busy')
                                    continue
                            current = self.snapshot(service)
                            if (automatic_check is not None and not current['error']
                                    and (current['pid'], current['created']) == (pid, created)):
                                skip(key, 'deferred')
                                continue
                            if current['state'] != 'running' or (current['pid'], current['created']) == (pid, created):
                                raise RuntimeError(current['error'] or 'Service did not become ready')
                        else:
                            instances = Instances()
                            rows = instances.discover(managed_only=True)
                            row = next((row for row in rows if row['kind'] == kind and row['pid'] == pid
                                        and row['created'] == created and row['status'] == 'running'), None)
                            if row is not None and row['source']:
                                if affected and not dashboard_code(kind, created):
                                    record(key, 'skipped')
                                    continue
                                batch['sources'][key] = row.get('archive_source') or row['source']
                                record(key, 'restarting')
                                instances.act({'action': 'restart', 'kind': kind, 'pid': pid, 'created': created}, guest=True)
                            elif retry and (source := batch['sources'].get(key)):
                                if any(candidate['kind'] == kind and (candidate.get('archive_source') or candidate['source'])
                                       == source for candidate in rows):
                                    record(key, 'skipped')
                                    continue
                                record(key, 'restarting')
                                instances.act({'action': 'start', 'kind': kind, 'source': source}, guest=True)
                            else:
                                record(key, 'skipped')
                                continue
                        record(key, 'restarted')
                    except Exception as exc:
                        record(key, 'failed', str(exc))
            finally:
                with self._restart_lock:
                    batch['active'] = False
                    if automatic_check is not None and all(batch['services'][key]['state'] == 'skipped' for key in confirmed):
                        self._restart_batch = previous

        if automatic_check is None:
            threading.Thread(target=run, daemon=True).start()
        else:
            run()
        return self.restart_status()

    def _stop_targets(self, key: str, process: psutil.Process, created: float) -> list[psutil.Process]:
        with suppress(psutil.NoSuchProcess):
            if psutil.Process(process.pid).create_time() != created:
                raise ValueError('Process identity changed')
            return [process] if key in HEALTH_SERVICES else process.children(recursive=True) + [process]
        return []

    def _exit_targets(self, key: str, processes: list[psutil.Process]) -> list[psutil.Process]:
        targets = []
        group = SERVICE_GROUPS.get(key)
        if group is not None:
            for child in group.services:
                targets.extend(self._exit_targets(child, self.discover(child)))
            if group.managed_processes is not None:
                targets.extend(group.managed_processes(STATE))
        for process in processes:
            targets.extend(self._stop_targets(key, process, process.create_time()))
        return targets

    def submit(self, key, action, identity, created=None, *, preflight: Callable[[], bool] | None = None):
        if not isinstance(key, str) or not isinstance(action, str):
            raise ValueError('Invalid service or operation')
        if key not in SERVICES or action not in ('start', 'stop', 'exit', 'restart', 'scan'):
            raise ValueError('Unknown service or operation')
        if action == 'scan' and key != 'storage':
            raise ValueError('Scanning is only available for storage')
        if not self.locks[key].acquire(blocking=False):
            raise _ServiceBusy('An operation is already running')
        self.status[key] = {'start': 'starting', 'stop': 'stopping', 'exit': 'stopping',
                            'restart': 'restarting', 'scan': 'scanning'}[action]
        self.errors[key] = ''
        def work():
            admitted = False
            try:
                from src.automation.patch_services import interface_operation

                with interface_operation(STATE, key=key):
                    admitted = True
                    matches = self.discover(key)
                    if action in ('stop', 'exit', 'restart', 'scan'):
                        current = (matches[0].pid, matches[0].create_time()) if matches else (None, None)
                        if current != (identity, created) or (not matches and action != 'exit'):
                            raise ValueError('Service identity changed; refresh and try again')
                    if action == 'exit':
                        stop_processes(list(dict.fromkeys(self._exit_targets(key, matches[:1]))))
                    elif action == 'scan':
                        record = json.loads((STATE / 'storage.json').read_text())
                        with open_loopback(Request(record['control'], data=b'{}', method='POST'), timeout=5):
                            pass
                    else:
                        restart_port = None
                        if action in ('stop', 'restart'):
                            process = matches[0]
                            process_created = process.create_time()
                            if action == 'restart':
                                current = self.snapshot(key)
                                if current['pid'] != identity or current['created'] != created:
                                    raise ValueError('Service identity changed; refresh and try again')
                                restart_port = urlsplit(current.get('url', '')).port
                            if preflight is not None and not preflight():
                                return
                            stop_processes(self._stop_targets(key, process, process_created))
                        if action in ('start', 'restart'):
                            if self.discover(key):
                                raise ValueError('A service instance already exists')
                            self.start(key, port=restart_port)
            except Exception as exc:
                if admitted or preflight is None or not isinstance(exc, ValueError):
                    self.errors[key] = str(exc)
            finally:
                self.status[key] = ''
                self.locks[key].release()
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        return worker

    def start(self, key, *, port=None):
        definition = SERVICES[key]
        port = definition['port'] if port is None else port
        import socket
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', port))
        if key in MODULE_SERVICES:
            args = [sys.executable, '-m', definition['entry']]
        else:
            args = [sys.executable, '-m', 'streamlit', 'run', str(ROOT / definition['entry']),
                    '--server.address', '127.0.0.1', '--server.port', str(port), '--server.headless', 'true']
        log = STATE / f'{key}.log'
        if log.exists() and log.stat().st_size > 5_000_000:
            log.replace(log.with_suffix('.log.old'))
        with log.open('ab') as output:
            child = subprocess.Popen(args, cwd=ROOT, env={**os.environ, f'LEARNDL_{key.upper()}_PORT': str(port)}, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=os.name != 'nt',
                                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
        self.children[key] = child
        if key != 'storage':
            record = STATE / f'{key}.json'
            record.write_text(json.dumps({'pid': child.pid, 'created': psutil.Process(child.pid).create_time(),
                                          'root': str(ROOT), 'service': key, 'port': port, 'command': args}))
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
