"""Loopback experiment dashboard manager with persistent multi-instance discovery."""
from __future__ import annotations

from contextlib import suppress
import json
from datetime import datetime, timezone
from dataclasses import asdict
import re
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import secrets
import shutil
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from urllib.error import HTTPError
from urllib.request import urlopen

import portalocker
import psutil

from src.ops.experiment_instances import KINDS, argument, discover_instances
from src.shared.resource.host import sample_resources

from src.api.learndl_monitor.restart_control import restart_button, restart_frame_source
from src.api.learndl_monitor.page_assets import PAGE_ASSETS, serve_page_asset
from src.api.learndl_monitor.pdf_preview import serve_pdf_asset
from src.api.learndl_monitor.service_code import capture_project_code, dashboard_code, project_code
from src.api.learndl_monitor.warning import MonitorWarning, RestartTarget, WarningField, WarningSolution
from src.api.learndl_monitor.archive_control import registered_request, service_code_changes
from src.api.learndl_monitor.archive.resources import ServiceProcess, sample_service_usage
from src.api.learndl_monitor.preferences import Preferences
from src.api.learndl_monitor.warnings import warning_response
from src.api.learndl_monitor.services import ARCHIVE_SERVICES, ROOT, STATE, SERVICES, Manager, stop_processes, guard_service_actions
from src.api.learndl_monitor.access import ADMIN_REQUIRED, is_guest, permits_guest_action, project_origin, role_page

__all__ = ['Instances', 'main', 'argument', 'KINDS', 'synced_sources']
_RESTART_REASONS = {
    'dirty': ('工作区有未提交的修改或未跟踪的文件，工作区干净并稳定 30 秒后再检查', 'Local changes or untracked files. The checkout must stay clean for 30 seconds.'),
    'git_unavailable': ('无法确认 Git 工作区状态，稍后重试', 'Cannot check the Git workspace. Will retry.'),
    'settling': ('工作区已干净，等待同一版本保持干净 30 秒', 'Waiting for the same revision to stay clean for 30 seconds.'),
    'checking': ('等待控制服务检查代码变化', 'Waiting for the controller to check for changes.'),
    'changed': ('工作区或版本已变化，等待重新检查', 'Checkout changed. Will check again.'),
    'upgrade': ('正在检查或执行项目升级，等待完成', 'Waiting for upgrade checks or an upgrade to finish.'),
    'installation': ('等待安装事务完成', 'Waiting for installation to complete.'),
    'patch': ('等待版本补丁完成或解除阻塞', 'Waiting for version patches to finish or unblock.'),
    'verification': ('等待代码和版本补丁通过校验', 'Waiting for checkout and patch verification.'),
    'locked': ('其他操作正在使用代码或维护锁，稍后重试', 'Code or maintenance lock in use. Will retry.'),
    'busy': ('服务正在处理其他操作，空闲后重试', 'Service busy. Will retry when idle.'),
    'restarting': ('正在执行服务重启，请稍候', 'Service restart in progress.'),
    'deferred': ('服务或工作区状态已变化，稍后重试', 'Service or checkout state changed. Will retry.'),
    'failed': ('本版本自动重启失败，请查看重启结果并手动重试', 'Automatic restart failed for this revision. Check the result and retry manually.'),
    'unverified': ('服务未提供代码内容校验，需要手动重启', 'Service does not verify code content. Restart manually.'),
    'unreachable': ('暂时无法向服务核实代码变化，稍后重试', 'Cannot verify changes with the service. Will retry.'),
    'manual': ('此类实验面板需要手动重启', 'Experiment dashboards require a manual restart.'),
    'legacy': ('当前控制服务未提供状态，请通过 CLI 重启 Learndl Monitor', 'Restart Learndl Monitor from the CLI to enable status reporting.'),
    'unavailable': ('暂时无法获取自动重启状态', 'Automatic restart status is unavailable.'),
}


def _restart_fields(changes: list[dict], state: Path, guest: bool) -> list[WarningField]:
    """Group identical reasons and ignore decisions for replaced processes."""
    default_reason = 'unavailable'
    workers: dict[str, dict] = {}
    if any('id' in row for row in changes):
        try:
            with registered_request('console', '/api/auto-restart', guest=guest, state=state, timeout=1) as response:
                data = json.load(response)
                if isinstance(data, dict) and isinstance(data.get('workers'), dict) and isinstance(data.get('reason'), str):
                    default_reason, workers = data['reason'], data['workers']
        except HTTPError as exc:
            if exc.code == 404:
                default_reason = 'legacy'
            exc.close()
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            pass  # Keep manual actions available if the controller is unreachable.
    groups: dict[str, list] = {}
    failures: list[RestartTarget] = []
    for row in changes:
        reason = 'manual'
        if 'id' in row:
            reason = default_reason
            worker = workers.get(row['id'])
            if isinstance(worker, dict) and (worker.get('pid'), worker.get('created')) == (row['pid'], row['created']):
                if isinstance(worker.get('reason'), str):
                    reason = worker['reason']
        if reason == 'failed' and 'id' in row:
            failures.append({'id': row['id'], 'pid': row['pid'], 'created': row['created']})
        groups.setdefault(reason, []).append(row['name'])
    fields = []
    for reason, names in groups.items():
        label = ('自动重启', 'Automatic restart')
        if len(groups) > 1:
            label = ('自动重启 · ' + '、'.join(name[0] for name in names),
                     'Automatic restart · ' + ', '.join(name[1] for name in names))
        fields.append(WarningField(label, _RESTART_REASONS.get(reason, _RESTART_REASONS['unavailable']),
                                   transient=reason != 'failed', failure_targets=failures if reason == 'failed' else None))
    return fields



def synced_sources(results, *, timestamps=False):
    """List experiment ZIPs from committed batches and model build indexes."""
    from src.ops.artifact_exchange.core import (
        Config, archived_batches, experiment_members, real_tree, received_member,
    )
    result = {'tensorboard': [], 'optuna': []}
    seen = set()
    results = results.resolve()
    config = Config(results=results)
    if not results.exists():
        return result
    for folder, manifest in archived_batches(config):
        if manifest['schema_version'] != 2:
            continue
        try:
            members = experiment_members(manifest)
            stamp = manifest.get('created_at', '')
            date = datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ').strftime('%Y-%m-%d %H:%M:%S UTC')
            label = ' · '.join([manifest['host'], manifest['category'], manifest['experiment'], date, manifest['status']])
            for name, kind in members.items():
                path = real_tree(folder / received_member(manifest, name, members, folder=folder))
                if path.is_file() and str(path) not in seen:
                    seen.add(str(path))
                    result[kind].append({'path': str(path), 'label': label + ' · ' + name, '_stamp': stamp})
        except (ValueError, KeyError, TypeError, OSError):
            continue
    from src.ops.artifact_exchange.model_builds import archived_builds

    for folder, index in archived_builds(config):
        for row in index['files'].values():
            kind = row['kind']
            if kind not in result:
                continue
            try:
                path = real_tree(folder / row['path'])
                stamp = row['stamp']
                if not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z', stamp):
                    stamp = '19700101T000000000000Z'  # Migrated protocol v1 batch ID.
                datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ')
                if path.is_file() and str(path) not in seen:
                    seen.add(str(path))
                    label = ' · '.join([index['host'], index['model'], folder.name, row['path']])
                    result[kind].append({'path': str(path), 'label': label, '_stamp': stamp})
            except (ValueError, OSError):
                continue
    for items in result.values():
        items.sort(key=lambda item: (item['_stamp'], item['path']), reverse=True)
        for item in items:
            stamp = item.pop('_stamp')
            if timestamps:
                item['_timestamp'] = datetime.strptime(stamp, '%Y%m%dT%H%M%S%fZ').replace(tzinfo=timezone.utc).timestamp()
    return result


class Instances:
    """All mutations are serialized across requests and manager restarts."""

    def __init__(self, state=STATE):
        self.state = state / 'experiments'
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.children = []

    def settings(self):
        path = self.state / 'limits.json'
        return json.loads(path.read_text()) if path.exists() else {'tensorboard': 5, 'optuna': 5}

    def discover(self, *, managed_only=False):
        return discover_instances(self.state, ROOT, managed_only=managed_only)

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
        from src.ops.patch_services import interface_operation

        with interface_operation(self.state.parent, key='experiments'):
            return self._operate(data, guest=guest)

    def _operate(self, data, *, guest=False):
        if data.get('action') == 'email':
            # Packaging/mail must not hold the process-control lock.
            from src.api.learndl_monitor.experiment_mail import send_experiment

            with portalocker.Lock(str(self.state / 'email.lock'), timeout=0):
                row = next((r for r in self.discover() if r['pid'] == data.get('pid')
                            and r['created'] == data.get('created') and r['kind'] == data.get('kind')
                            and (not guest or r['origin'] == 'managed')), None)
                if row is None:
                    raise ValueError('Instance identity changed; refresh and retry')
                if not row['source']:
                    raise ValueError('Instance data source is unavailable')
                return {'mail_status': 'sent' if send_experiment(row['kind'], Path(row['source'])) else 'pending'}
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
            from src.api.learndl_monitor.experiment_archives import unpack_experiment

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
            child = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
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
    def sources(self):
        from src.proj import PATH
        from src.api.pkgs.dashboard import archived_tensorboard_index, _tensorboard_snapshot_ready, model_tensorboard, saved_optuna_databases

        def option(path, label):
            return {'path': str(path), 'label': label}

        bases = {p.parent.parent for pattern in ('*/*/results/tensorboard', '*/*/snapshot/tensorboard', '*/results/tensorboard', '*/snapshot/tensorboard')
                 for p in PATH.model.glob(pattern) if not p.is_relative_to(PATH.model_archive)}
        trained = [p for base in bases if _tensorboard_snapshot_ready(p := model_tensorboard(base))]
        def trained_time(path):
            stamps = []
            for event in path.rglob('*tfevents*'):
                try:
                    match = re.search(r'\.tfevents\.(\d+)(?:\.|$)', event.name)
                    stamp = int(match.group(1)) if match else event.stat().st_mtime
                    datetime.fromtimestamp(stamp)
                    stamps.append(stamp)
                except (OSError, ValueError, OverflowError):
                    continue
            return max(stamps) if stamps else path.stat().st_mtime

        dated = sorted(((trained_time(p), p) for p in trained), key=lambda item: (-item[0], str(item[1])))
        recent = [option(p, f'{datetime.fromtimestamp(stamp).astimezone():%Y-%m-%d %H:%M:%S %Z} · {p.parent.parent.relative_to(PATH.model)}')
                  for stamp, p in dated]
        archived = archived_tensorboard_index(PATH.model_archive)
        databases = sorted(saved_optuna_databases(PATH), key=lambda p: p.stat().st_mtime, reverse=True)
        def optuna_label(path):
            return str(path.relative_to(PATH.optuna) if path.is_relative_to(PATH.optuna)
                       else path.relative_to(PATH.model))

        from src.ops.artifact_exchange.core import Config, archived_batches, experiment_members, real_tree
        config = Config.load()
        synchronized = synced_sources(config.results, timestamps=True)

        def latest(kind, local):
            candidates = local + [(item['_timestamp'], option(item['path'], item['label']))
                                  for item in synchronized[kind]]
            selected, seen = [], set()
            for _, item in sorted(candidates, key=lambda entry: (-entry[0], entry[1]['path'])):
                canonical = str(Path(item['path']).resolve())
                if canonical not in seen:
                    selected.append(item)
                    seen.add(canonical)
                if len(selected) == 3:
                    break
            return selected

        recent = latest('tensorboard', [(stamp, item) for (stamp, _), item in zip(dated, recent)])
        recent_optuna = latest('optuna', [(p.stat().st_mtime, option(
            p, f'{datetime.fromtimestamp(p.stat().st_mtime).astimezone():%Y-%m-%d %H:%M:%S %Z} · {optuna_label(p)}'))
            for p in databases])
        def synced(kind):
            return {'zh': '同步研究实验', 'en': 'Synchronized research experiments', 'items': [option(item['path'], item['label']) for item in synchronized[kind]]}

        def legacy_label(path, folder):
            host = '来源未知'
            try:
                manifest = json.loads((path.parent / 'source.json').read_text())
                if isinstance(manifest.get('host'), str) and manifest['host']:
                    host = manifest['host']
            except (ValueError, OSError, AttributeError):
                pass
            return host + ' · ' + str(path.relative_to(folder))

        def downloaded(kind):
            folder = config.results / 'custom/legacy/model_experiments' / kind
            packages = sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() == '.zip'),
                              key=lambda p: (-p.stat().st_mtime, str(p)))
            received = []
            for batch, manifest in archived_batches(config):
                if manifest['schema_version'] == 1 and manifest['kind'] == kind:
                    for name in experiment_members(manifest):
                        path = real_tree(batch / name)
                        if path.is_file():
                            received.append(option(path, legacy_label(path, batch)))
            return {'zh': '下载的实验压缩包', 'en': 'Downloaded experiment ZIPs',
                    'items': [option(p, legacy_label(p, folder)) for p in packages] + received}
        groups = {
            'tensorboard': [
                {'zh': '最近训练', 'en': 'Latest training', 'items': recent},
                {'zh': '已训练模型', 'en': 'Trained models', 'items': [option(p, str(p.parent.parent.relative_to(PATH.model))) for p in sorted(trained)]},
                {'zh': '归档模型', 'en': 'Archived models', 'items': [option(model_tensorboard(p), f'{module} / {name} / {p.name}')
                    for module, names in archived.items() for name, paths in names.items() for p in paths]},
                synced('tensorboard'),
                downloaded('tensorboard'),
            ],
            'optuna': [
                {'zh': '最近实验', 'en': 'Latest study', 'items': recent_optuna},
                {'zh': '已保存实验', 'en': 'Saved studies', 'items': [option(p, optuna_label(p)) for p in databases]},
                synced('optuna'),
                downloaded('optuna'),
            ],
        }

        for sections in groups.values():
            seen = set()
            for section in sections:
                if section['en'] not in ('Synchronized research experiments', 'Downloaded experiment ZIPs'):
                    continue
                items = []
                for item in section['items']:
                    canonical = str(Path(item['path']).resolve())
                    if canonical not in seen:
                        items.append(item)
                        seen.add(canonical)
                section['items'] = items
        return groups


def main():
    from src.api.learndl_monitor.library_server import library_markup

    manager = Instances()
    preview_services = Manager()
    token = secrets.token_urlsafe(32)
    port = SERVICES['experiments']['port']
    origin = f'http://127.0.0.1:{port}'
    archive_process = psutil.Process()
    archive_started = archive_process.create_time()
    console_instance = f'{archive_process.pid}:{archive_started}'
    preferences = Preferences(STATE, SERVICES)
    task_assets = Path(__file__).parents[1] / 'task_monitor'
    control_paths = {
        'services': '/api/services', 'resources': '/api/resources', 'preferences': '/api/archive-preferences',
        'restart-services': '/api/restart-services', 'restart': '/api/restart', 'action': '/api/action',
    }
    task_reads = frozenset(('running', 'finished', 'task', 'remote', 'remote/task', 'output',
                            'remote/output', 'report', 'download'))
    task_writes = frozenset(('remote/reload', 'kill/prepare', 'kill/confirm'))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self):
            return self.headers.get('Host') == f'127.0.0.1:{port}' and self.headers.get('Origin', origin) == origin

        def reply(self, value, status=200, html=False):
            payload = value.encode() if html else json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'text/html; charset=utf-8' if html else 'application/json')
            self.send_header('Cache-Control', 'no-store')
            archive = urlsplit(project_origin(self.headers, 'experiments'))
            frame_host = f'{archive.scheme}://{archive.hostname}:*'
            self.send_header('Content-Security-Policy',
                             "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                             "connect-src 'self'; img-src 'self' data: blob:; worker-src 'self'; "
                             f"frame-ancestors 'none'; base-uri 'none'; frame-src 'self' blob: {frame_host} {restart_frame_source()}")
            self.send_header('Referrer-Policy', 'no-referrer')
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(payload)

        def storage_request(self, endpoint, body=None, *, timeout: float = 10):
            return registered_request('storage', '/' + endpoint, body, timeout=timeout, state=manager.state.parent)

        def storage_api(self, endpoint, body=None):
            try:
                with self.storage_request(endpoint, body) as response:
                    return self.reply(json.load(response) if body is None else {'accepted': True}, response.status)
            except HTTPError as exc:
                with exc:
                    return self.reply({'error': str(exc.reason)}, exc.code)
            except (OSError, ValueError, KeyError, TypeError, psutil.Error):
                return self.reply({'error': 'Storage Insights is unavailable'}, 503)

        def proxy_worker(self, service, api_path, body=None):
            guest = is_guest(self.headers)
            if guest and service == 'model_management':
                return self.reply({'error': ADMIN_REQUIRED}, 403)
            try:
                response = registered_request(service, api_path, body, guest=guest, timeout=150,
                                              state=manager.state.parent)
            except HTTPError as exc:
                response = exc
            except (OSError, ValueError, KeyError, TypeError, psutil.Error):
                return self.reply({'error': 'Service unavailable. Check its status in Instances.'}, 503)
            try:
                with response:
                    self.send_response(response.code)
                    for name in ('Content-Type', 'Content-Length', 'Content-Disposition', 'Content-Security-Policy'):
                        if response.headers.get(name):
                            self.send_header(name, response.headers[name])
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    shutil.copyfileobj(response, self.wfile, 256 * 1024)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def archive_warnings(self):
            warnings, code = warning_response()
            common = warnings.get('warnings')
            entries: list[dict] = list(common) if isinstance(common, list) else []

            from .model_update_warnings import model_warnings

            entries.extend(item.payload() for item in model_warnings())
            changes = []

            def add(name, files, **target):
                if files:
                    changes.append({'name': name, 'files': files, **target})

            add(('项目控制台', 'Project Console'), project_code(archive_started),
                id='experiments', pid=archive_process.pid, created=archive_started)
            guest = is_guest(self.headers)
            services = [service for view, service in ARCHIVE_SERVICES.items() if view != 'manage' or not guest]
            for row in preview_services.snapshots(services):
                if row['state'] != 'running':
                    continue
                try:
                    files = service_code_changes(row['id'], started=row['created'], state=manager.state.parent)
                except (OSError, ValueError, KeyError, TypeError, psutil.Error):
                    continue
                add((row['zh'], row['en']), files, id=row['id'], pid=row['pid'], created=row['created'])
            for row in manager.discover(managed_only=True):
                if not row['source'] or row['status'] != 'running':
                    continue
                kind = row['kind']
                label = ('TensorBoard' if kind == 'tensorboard' else 'Optuna') + ' · ' + Path(
                    row.get('display_source') or row.get('archive_source') or row['source']).name
                add((label, label), dashboard_code(kind, row['created']),
                    kind=kind, pid=row['pid'], created=row['created'])
            if changes:
                fields = [WarningField(row['name'], f"PID {row['pid']} · " + ', '.join(row['files'])) for row in changes]
                fields.extend(_restart_fields(changes, manager.state.parent, guest))
                solutions = [] if guest else [WarningSolution(
                    'restart', ('重启受影响服务', 'Restart affected services'), 'restart_dependencies', {'targets': changes})]
                entries.append(MonitorWarning('reload-services', ('服务代码已更新', 'Service code changed'),
                                              fields=fields, solutions=solutions).payload())
            return ({'warnings': entries}, 200) if entries else (warnings, code)

        def archive_resources(self):
            found = preview_services.snapshots(tuple(ARCHIVE_SERVICES.values()))
            targets = [ServiceProcess('experiments', archive_process.pid, archive_started)]
            targets.extend(ServiceProcess(row['id'], row['pid'], row['created'])
                           for row in found if row['pid'] is not None and row['created'] is not None)
            targets.extend(ServiceProcess(row['kind'], row['pid'], row['created'])
                           for row in manager.discover(managed_only=True))
            host = asdict(sample_resources(ROOT))
            guest = is_guest(self.headers)
            services = [asdict(row) for row in sample_service_usage(targets)
                        if not guest or row.service != 'model_management']
            return self.reply({'host': host, 'services': services})

        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if not self.local():
                self.reply({'error': 'Forbidden'}, 403)
            elif path in ('/archive-task-dashboard.js', '/live_output.js', '/archive-task-dashboard.css'):
                asset = {'/archive-task-dashboard.js': 'dashboard.js', '/live_output.js': 'live_output.js',
                         '/archive-task-dashboard.css': 'dashboard.css'}[path]
                payload = (task_assets / asset).read_bytes()
                if asset.endswith('.css'):
                    payload = payload.replace(b':root', b':host')
                self.send_response(200)
                self.send_header('Content-Type', 'text/css' if asset.endswith('.css') else 'text/javascript')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path in PAGE_ASSETS:
                serve_page_asset(self, self.path)
            elif path.startswith('/pdfjs-5.7.284/'):
                serve_pdf_asset(self, path.removeprefix('/pdfjs-5.7.284/'))
            elif path in ('/', '/instances', '/settings', '/project-status') or path.removeprefix('/') in ARCHIVE_SERVICES:
                page = library_markup(Path(__file__).with_name('experiments.html').read_text())
                page = page.replace('__STORAGE__', Path(__file__).with_name('storage.html').read_text())
                task_page = (task_assets / 'dashboard.html').read_text()
                task_content = task_page.split('<!-- task-content -->', 1)[1].split('<!-- /task-content -->', 1)[0]
                task_settings = task_page.split('<!-- task-settings -->', 1)[1].split('<!-- /task-settings -->', 1)[0]
                page = page.replace('__TASK_CONTENT__', task_content).replace('__TASK_SETTINGS__', task_settings)
                catalog = {
                    'console_instance': console_instance,
                    'views': {view: {'id': service, 'title': [SERVICES[service]['zh'], SERVICES[service]['en']]}
                              for view, service in ARCHIVE_SERVICES.items()},
                    'preferences': preferences.read(),
                }
                page = page.replace('__TOKEN__', token).replace('__ARCHIVE_CATALOG__', json.dumps(catalog))
                page = page.replace('__MAIL_ORIGIN__', project_origin(self.headers, 'experiments') + '/mail')
                page = page.replace('__RESTART_BUTTON__', restart_button('experiments'))
                self.reply(role_page(page, self.headers), html=True)
            elif self.path == '/health':
                self.reply({'ok': True})
            elif self.headers.get('Authorization') != 'Bearer ' + token:
                self.reply({'error': 'Refresh the page to reconnect'}, 403)
            elif self.path == '/api/restart-needed' and not is_guest(self.headers):
                self.reply({'files': project_code(archive_started), 'content_verified': True})
            elif self.path == '/api/warnings':
                self.reply(*self.archive_warnings())
            elif self.path == '/api/project-status':
                from src.api.learndl_monitor.archive.version_status import project_status
                from src.ops.scheduling.config import runtime_dir
                from src.proj import MACHINE

                local_server = MACHINE.platform_server
                guest = is_guest(self.headers)
                hosts = project_status(ROOT, runtime_dir().parent, guest=guest, local_server=local_server)
                paired = None
                if not guest and not local_server:
                    from src.api.pkgs import RemoteAPI

                    paired = RemoteAPI.paired_host()
                self.reply({'hosts': hosts, 'local_server': local_server, 'remote_inspect_host': paired})
            elif path == '/api/gpu-history':
                from src.ops.artifact_exchange.core import Config
                from src.ops.scheduling.gpu_accounting import gpu_history
                from src.ops.scheduling.host_status import host_directory

                query = parse_qs(url.query)
                host = query.get('host', [''])[0]
                window = query.get('days', ['1'])[0]
                device = query.get('device', [''])[0]
                if (not re.fullmatch(r'[a-zA-Z0-9_.:-]{1,96}', host) or window not in ('1', '7', '30')
                        or device and not re.fullmatch(r'GPU-[a-fA-F0-9-]{1,60}', device)):
                    return self.reply({'error': 'Invalid GPU history selection'}, 400)
                try:
                    shared = Config.load().shared_root
                except (OSError, ValueError, TypeError, KeyError):
                    return self.reply({'host': host, 'devices': {}, 'rows': [], 'trace': []})
                folder = host_directory(shared, host) / 'gpu-time'
                self.reply(gpu_history(folder, host, int(window), now=int(time.time()),
                                       guest=is_guest(self.headers), device=device))
            elif self.path == '/api/watchdog-status':
                from src.api.learndl_monitor.archive.watchdog_status import watchdog_status
                from src.ops.scheduling.config import runtime_dir
                from src.proj import MACHINE

                self.reply(watchdog_status(runtime_dir(), local_server=MACHINE.platform_server))
            elif self.path == '/api/watchdog-pause':
                from src.api.learndl_monitor.archive.watchdog_pause import pause_status
                from src.proj import MACHINE

                self.reply(pause_status(local_server=MACHINE.platform_server, guest=is_guest(self.headers)))
            elif self.path == '/api/resources':
                self.archive_resources()
            elif self.path == '/api/status':
                instances = manager.discover()
                if is_guest(self.headers):
                    instances = [instance for instance in instances if instance['origin'] == 'managed']
                self.reply({'instances': instances, 'limits': manager.settings(), 'console_instance': console_instance,
                            'model_services': preview_services.snapshots(
                                service for view, service in ARCHIVE_SERVICES.items()
                                if view != 'manage' or not is_guest(self.headers))})
            elif path.startswith('/api/control/') and (name := path.removeprefix('/api/control/')) in (
                    'services', 'resources', 'log'):
                if name == 'log':
                    service = url.query.removeprefix('service=')
                    if service not in SERVICES or is_guest(self.headers):
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    return self.proxy_worker('console', '/api/log/' + service)
                return self.proxy_worker('console', control_paths[name])
            elif path.startswith('/api/tasks/') and (endpoint := path.removeprefix('/api/tasks/')) in task_reads:
                return self.proxy_worker('tasks', '/api/' + endpoint + ('?' + url.query if url.query else ''))
            elif path.startswith('/api/model/'):

                view, _, name = path.removeprefix('/api/model/').partition('/')
                allowed = {'preview': {'models', 'preview-html', 'chapters', 'file', 'spreadsheet', 'model-management'},
                           'manage': {'model-management'}, 'compare': {'models'},
                           'mail': {'list', 'mail-headers', 'mail-html', 'file', 'spreadsheet', 'mail-issues'}}
                if name not in allowed.get(view, ()):
                    return self.reply({'error': 'Not found'}, 404)
                return self.proxy_worker(ARCHIVE_SERVICES[view], '/api/' + name + ('?' + url.query if url.query else ''))
            elif self.path == '/api/storage/status':
                return self.storage_api('status')
            elif self.path == '/api/sources':
                self.reply(manager.sources())
            elif self.path.startswith('/api/log/'):
                try:
                    pid = int(self.path.rsplit('/', 1)[1])
                    if is_guest(self.headers) and not any(row['pid'] == pid and row['origin'] == 'managed'
                                                          for row in manager.discover()):
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    record = json.loads((manager.state / f'{pid}.json').read_text())
                    with Path(record['log']).open('rb') as stream:
                        stream.seek(max(0, Path(record['log']).stat().st_size - 16000))
                        self.reply({'log': stream.read().decode(errors='replace')})
                except (ValueError, OSError, KeyError):
                    self.reply({'log': 'No managed log available'})
            else:
                self.reply({'error': 'Not found'}, 404)

        @guard_service_actions(manager.state.parent, 'experiments')
        def do_POST(self):
            model_actions = {f'/api/model/{view}/action': view for view in ARCHIVE_SERVICES if view not in ('storage', 'tasks')}
            tasks_path = self.path.removeprefix('/api/tasks/')
            control_path = self.path.removeprefix('/api/control/')
            task_write = self.path.startswith('/api/tasks/') and tasks_path in task_writes
            control_write = self.path.startswith('/api/control/') and control_path in (
                'preferences', 'restart-services', 'restart', 'action')
            if (not self.local() or not (task_write or control_write or self.path in (
                    '/api/action', '/api/storage/scan', '/api/storage/email', '/api/watchdog-pause', '/api/remote-inspect',
                    '/api/remote-research', *model_actions))
                    or self.headers.get('Authorization') != 'Bearer ' + token):
                self.reply({'error': 'Forbidden'}, 403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 64 * 1024:
                    raise ValueError('Invalid request size')
                body = self.rfile.read(size)
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError('Expected object')
                guest = is_guest(self.headers)
                if self.path == '/api/remote-inspect':
                    if guest:
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    from src.api.pkgs import RemoteAPI
                    host = data.get('host')
                    if not isinstance(host, str) or not host:
                        raise ValueError('A paired server is required')
                    if set(data) == {'host'}:
                        return self.reply(RemoteAPI.submit('host.inspect', expected_host=host))
                    if set(data) == {'host', 'request_id'} and isinstance(identity := data['request_id'], str):
                        return self.reply({'receipt': RemoteAPI.status(identity, expected_host=host)})
                    raise ValueError('Invalid remote inspection request')
                if self.path == '/api/remote-research':
                    if guest:
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    from src.api.pkgs import RemoteAPI
                    from src.ops.remote_operations.protocol import OPERATIONS
                    from src.ops.remote_operations.service import InvalidSubmission

                    host = data.get('host')
                    if not isinstance(host, str) or not host:
                        raise ValueError('A paired server is required')
                    identity = data.get('request_id')
                    if set(data) - {'request_id'} == {'host', 'operation', 'parameters'}:
                        operation, parameters = data['operation'], data['parameters']
                        if (not isinstance(operation, str) or operation not in OPERATIONS
                                or operation == 'host.inspect' or not isinstance(parameters, dict)):
                            raise ValueError('Unknown remote research action')
                        if 'request_id' in data and not isinstance(identity, str):
                            raise ValueError('Invalid request identity')
                        try:
                            response = RemoteAPI.submit(
                                operation, parameters=parameters, expected_host=host, request_id=identity, try_local=True,
                            )
                        except InvalidSubmission as exc:
                            return self.reply({'request_id': identity, 'status': 'invalid', 'reason': str(exc)})
                        return self.reply(response)
                    if isinstance(identity, str) and set(data) - {'lookup'} == {'host', 'request_id'}:
                        if 'lookup' in data and data['lookup'] is not True:
                            raise ValueError('Invalid receipt lookup')
                        return self.reply(RemoteAPI.result(
                            identity, expected_host=host, lookup_remote=data.get('lookup') is True,
                        ))
                    if (isinstance(identity, str) and set(data) - {'channel'} == {'host', 'request_id', 'resend'}
                            and data['resend'] is True and data.get('channel') in (None, 'ssh', 'ticket')):
                        channel = data.get('channel')
                        return self.reply(RemoteAPI.resend(
                            identity, expected_host=host, prefer_ssh=None if channel is None else channel == 'ssh'))
                    raise ValueError('Invalid remote research request')
                if self.path == '/api/watchdog-pause':
                    from src.api.learndl_monitor.archive.watchdog_pause import change_pause
                    from src.proj import MACHINE

                    if guest or not MACHINE.platform_server:
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    return self.reply(change_pause(data))
                if control_write:
                    if guest:
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    return self.proxy_worker('console', control_paths[control_path], body)
                if task_write:
                    return self.proxy_worker('tasks', '/api/' + tasks_path, body)
                if self.path in ('/api/storage/scan', '/api/storage/email'):
                    return self.storage_api(self.path.rsplit('/', 1)[1], body)
                if self.path in model_actions:
                    return self.proxy_worker(ARCHIVE_SERVICES[model_actions[self.path]], '/api/action', body)
                if guest and not permits_guest_action('experiments', self.path, data):
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                if data.get('action') == 'model_service':
                    view = data.get('view')
                    if view not in ARCHIVE_SERVICES:
                        raise ValueError('Unknown model service')
                    if guest and view == 'manage':
                        return self.reply({'error': ADMIN_REQUIRED}, 403)
                    service = ARCHIVE_SERVICES[view]
                    operation = data.get('operation')
                    if operation not in ('start', 'restart', 'stop'):
                        raise ValueError('Unknown model service operation')
                    current = preview_services.snapshot(service)
                    if operation != 'start' or current['state'] not in ('running', 'starting', 'scanning'):
                        preview_services.submit(service, operation, data.get('pid'), data.get('created'))
                    return self.reply({'service': preview_services.snapshot(service)})
                if data.get('action') == 'start_model':
                    return self.proxy_worker('model_preview', '/api/action', json.dumps({**data, 'action': 'start'}).encode())
                if guest and data.get('action') == 'start':
                    kind, source = data.get('kind'), data.get('source')
                    if (not isinstance(kind, str) or not isinstance(source, str)
                            or not any(source == item['path'] for group in manager.sources().get(kind, ())
                                       for item in group['items'])):
                        return self.reply({'error': 'Select an experiment from the published list.'}, 403)
                self.reply(manager.act(data, guest=guest))
            except Exception as exc:
                self.reply({'error': str(exc)}, 409)

    capture_project_code()
    with portalocker.Lock(str(manager.state / 'server.lock'), timeout=0):
        with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
            with NamedTemporaryFile(mode='w', dir=manager.state.parent, delete=False) as record:
                json.dump({'port': port, 'token': token, 'pid': archive_process.pid, 'created': archive_started}, record)
            Path(record.name).replace(manager.state.parent / 'experiments.control.json')
            server.serve_forever()


if __name__ == '__main__':
    main()
