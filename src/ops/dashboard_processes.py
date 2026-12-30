"""Serialized TensorBoard and Optuna process control for the console and recovery."""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import portalocker
import psutil

from src.ops.experiment_instances import KINDS, discover_instances
from src.ops.monitor_services import stop_processes

__all__ = ['DashboardProcesses']


class DashboardProcesses:
    """All mutations are serialized across requests and manager restarts."""

    def __init__(self, root: Path, state: Path):
        self.root = root.resolve()
        self.state = state / 'experiments'
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.children: list[subprocess.Popen] = []

    def settings(self):
        path = self.state / 'limits.json'
        return json.loads(path.read_text()) if path.exists() else {'tensorboard': 5, 'optuna': 5}

    def discover(self, *, managed_only=False):
        return discover_instances(self.state, self.root, managed_only=managed_only)

    def managed_processes(self) -> list[psutil.Process]:
        """Find process trees for dashboards owned by this archive."""
        targets = []
        for row in self.discover(managed_only=True):
            with suppress(psutil.NoSuchProcess):
                process = psutil.Process(row['pid'])
                if process.create_time() == row['created']:
                    targets.extend(process.children(recursive=True))
                    targets.append(process)
        return targets

    def act(self, data, *, guest=False):
        from src.ops.monitor_lock import interface_operation

        with interface_operation(self.state.parent, key='experiments'):
            return self._operate(data, guest=guest)

    def _operate(self, data, *, guest=False):
        """Serialize process operations after the console has acquired its interface lock."""
        with portalocker.Lock(str(self.state / 'operations.lock'), timeout=1):
            return self._act(data, guest=guest)

    def start_for_maintenance(self, kind, source, *, port):
        """Start a previous instance while its caller holds the interface lock."""
        with portalocker.Lock(str(self.state / 'operations.lock'), timeout=1):
            return self._act({'action': 'start', 'kind': kind, 'source': source}, preferred_port=port)

    def _act(self, data, attempt=0, *, preferred_port=None, guest=False):
        action = data.get('action')
        kind = data.get('kind')
        if kind not in KINDS:
            raise ValueError('Unknown dashboard type')
        if action == 'limit':
            value = data.get('value')
            if type(value) is not int or value < 1:
                raise ValueError('Limit must be a positive integer')
            limits = self.settings()
            limits[kind] = value
            temporary = self.state / 'limits.tmp'
            temporary.write_text(json.dumps(limits))
            temporary.replace(self.state / 'limits.json')
            return {'limits': limits}
        rows = self.discover()
        permitted = [row for row in rows if not guest or row['origin'] == 'managed']
        if action == 'stop_all':
            targets = data.get('targets')
            if not isinstance(targets, list):
                raise ValueError('Select the instances to stop')
            failures = []
            for target in targets:
                try:
                    self._act({'action': 'stop', 'kind': kind, 'pid': target['pid'], 'created': target['created']}, guest=guest)
                except (ValueError, KeyError, TypeError, OSError, RuntimeError, psutil.Error) as exc:
                    failures.append(str(exc))
            if failures:
                raise RuntimeError('; '.join(failures))
            return {'stopped': len(targets)}
        if action in ('stop', 'restart'):
            row = next((r for r in permitted if r['pid'] == data.get('pid') and r['created'] == data.get('created')
                        and r['kind'] == kind), None)
            if row is None:
                raise ValueError('Instance identity changed; refresh and retry')
            source = row.get('archive_source') or row.get('source')
            if action == 'restart' and not source:
                raise ValueError('Instance data source is unavailable')
            process = psutil.Process(row['pid'])
            if process.create_time() != row['created']:
                raise ValueError('Process identity changed')
            stop_processes(process.children(recursive=True) + [process])
            if action == 'restart':
                return self._act({'action': 'start', 'kind': kind, 'source': source}, guest=guest)
            return {'stopped': True}
        if action != 'start':
            raise ValueError('Unknown operation')
        source = Path(data['source']).expanduser().resolve(strict=True)
        archive_source = ''
        if source.suffix.lower() == '.zip':
            from src.ops.artifact_exchange.experiment_archives import unpack_experiment

            archive_source = str(source)
            source = unpack_experiment(kind, source, self.state / 'imports')
        if (kind == 'tensorboard' and not source.is_dir()) or (kind == 'optuna' and not source.is_file()):
            raise ValueError('Select a log directory or SQLite file')
        if kind == 'optuna':
            with source.open('rb') as stream:
                if stream.read(16) != b'SQLite format 3\x00':
                    raise ValueError('Not a SQLite database')
        existing = next((r for r in rows if r['kind'] == kind and r['source'] == str(source)
                         and (not guest or r['origin'] == 'managed')), None)
        if existing:
            return {'instance': existing, 'reused': True}
        if sum(row['kind'] == kind for row in rows) >= self.settings()[kind]:
            raise ValueError('Instance limit reached (including external instances)')
        ports = (preferred_port,) if preferred_port else range(KINDS[kind][1], KINDS[kind][1] + 94)
        for port in ports:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    probe.bind(('127.0.0.1', port))
                    break
                except OSError:
                    continue
        else:
            raise RuntimeError('No free dashboard port')
        args = ([sys.executable, '-m', KINDS[kind][0]] if kind == 'tensorboard' else
                [sys.executable, str(Path(sys.executable).with_name('optuna-dashboard'))])
        args += ['--logdir', str(source)] if kind == 'tensorboard' else ['sqlite:///' + source.as_posix()]
        args += ['--host', '127.0.0.1', '--port', str(port)]
        log = self.state / f'{kind}-{time.time_ns()}.log'
        with log.open('ab') as output:
            child = subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                     start_new_session=os.name != 'nt',
                                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
        self.children = [c for c in self.children if c.poll() is None] + [child]
        record = dict(pid=child.pid, created=psutil.Process(child.pid).create_time(), kind=kind, source=str(source), port=port, log=str(log))
        record['archive_source'] = archive_source
        path = self.state / f'{child.pid}.json'
        path.write_text(json.dumps(record))
        path.chmod(0o600)
        for _ in range(60):
            if child.poll() is not None:
                detail = log.read_text(errors='replace')[-3000:]
                if attempt < 2 and ('address already in use' in detail.lower() or 'port is in use' in detail.lower()):
                    return self._act(data, attempt + 1, preferred_port=preferred_port, guest=guest)
                raise RuntimeError(f'Dashboard exited: {detail}')
            try:
                with urlopen(f'http://127.0.0.1:{port}', timeout=.5) as response:
                    if response.status == 200:
                        address = f'http://127.0.0.1:{port}'
                        return {'pid': child.pid, 'url': address,
                                'instance': {key: record[key] for key in ('pid', 'created', 'kind', 'source', 'archive_source')}
                                | {'url': address}}
            except OSError:
                pass
            time.sleep(.5)
        record['error'] = 'Startup timed out; inspect logs or stop the instance'
        path.write_text(json.dumps(record))
        raise RuntimeError(record['error'])
