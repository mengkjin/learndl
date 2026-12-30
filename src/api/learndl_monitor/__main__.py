"""Start or open the detached Learndl Monitor local web console."""
from __future__ import annotations

import argparse
from contextlib import suppress
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request
from urllib.parse import parse_qsl, urlencode, urlsplit
import webbrowser

import portalocker
import psutil

from src.api.web.access import ADMIN_REQUIRED, GUEST_SERVICES, is_guest, permits_guest_action, project_origin
from src.api.web.page_assets import serve_page_asset
from src.api.web.warnings import warning_response

from .auto_restart import start_auto_restart
from .preferences import Preferences
from .console_assets import CONSOLE_ASSETS
from . import upgrades
from .services import ARCHIVE_SERVICES, ROOT, STATE, Manager, SERVICES, open_loopback

__all__ = ['main']


def _console_record(path: Path) -> dict:
    try:
        record = json.loads(path.read_text())
        if (isinstance(record, dict) and isinstance(record.get('token'), str)
                and isinstance(record.get('url'), str)):
            url = urlsplit(record['url'])
            if url.port and record['url'] == f'http://127.0.0.1:{url.port}':
                return record
    except (FileNotFoundError, ValueError):
        pass
    return {}


def _console_request(record: dict, path: str, *, restart: bool = False):
    origin = record['url']
    headers = {'Authorization': 'Bearer ' + record['token'], 'Origin': origin}
    if restart:
        headers['Content-Type'] = 'application/json'
    return open_loopback(Request(origin + path, data=b'{}' if restart else None, headers=headers), timeout=3)


def _console_ready(record: dict) -> bool:
    if record:
        with suppress(OSError, ValueError):
            with _console_request(record, '/api/services') as response:
                data = json.load(response)
                return isinstance(data, dict) and data.get('application') == 'learndl-monitor'
    return False


def _wait_for_console(path: Path, previous_token: str | None, process: subprocess.Popen | None = None) -> dict:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            break
        record = _console_record(path)
        if (record and record['token'] != previous_token
                and (process is None or record.get('pid') == process.pid) and _console_ready(record)):
            return record
        time.sleep(.1)
    raise RuntimeError(f'Control service did not become ready. See {path.with_suffix(".log")}')


def _launch_console(path: Path, port: int, *, restart: bool) -> dict:
    from src.ops.monitor_lock import interface_operation

    with interface_operation(STATE, key='console'):
        record = _console_record(path)
        if not _console_ready(record):
            with path.with_suffix('.log').open('ab') as log:
                process = subprocess.Popen(
                    [sys.executable, '-m', 'src.api.learndl_monitor', '--serve', '--port', str(port)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=os.name != 'nt',
                )
            return _wait_for_console(path, record.get('token'), process)
    if not restart:
        return record

    # The running controller must acquire the interface lock itself to check upgrade activity.
    try:
        with _console_request(record, '/api/restart', restart=True) as response:
            if response.status != 202:
                raise RuntimeError('The control service did not accept the restart')
    except HTTPError as exc:
        message = f'HTTP {exc.code}'
        with exc, suppress(ValueError):
            data = json.load(exc)
            if isinstance(data, dict) and data.get('error'):
                message = data['error']
        raise RuntimeError(f'Control service restart rejected ({message})') from exc
    return _wait_for_console(path, record['token'])


def _restart_archive() -> int:
    manager = Manager()
    current = manager.snapshot('experiments')
    pid = current['pid']
    action = 'restart' if pid is not None else 'start'
    manager.submit('experiments', action, pid, current['created']).join()
    updated = manager.snapshot('experiments')
    if updated['error'] or not updated['url'] or updated['pid'] == pid:
        reason = updated['error'] or 'The new process did not become ready'
        raise RuntimeError(f'Project Console could not be started: {reason}. See {STATE / "experiments.log"}')
    return updated['port']


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--serve', action='store_true')
    mode.add_argument('--restart', action='store_true', help='Restart the control service and Project Console')
    parser.add_argument('--port', type=int, default=8500)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = STATE / 'console.json'
    if not args.serve:
        instance_ports = {service['port'] for service in SERVICES.values()}
        try:
            with portalocker.Lock(str(STATE / 'launch.lock'), timeout=5):
                current = _launch_console(record, args.port, restart=args.restart)
                if args.restart:
                    instance_ports.add(_restart_archive())
        except (OSError, RuntimeError, ValueError, portalocker.LockException) as exc:
            parser.exit(1, f'Learndl Monitor: {exc}\n')
        url = current['url'] + '/'
        console_port = urlsplit(url).port
        assert console_port is not None
        ports = sorted(instance_ports | {console_port})
        forwarding = ' '.join(f'-L {port}:127.0.0.1:{port}' for port in ports)
        sys.stdout.write(url + '\nSSH: ssh ' + forwarding + ' <host>\n')
        if not args.no_browser:
            webbrowser.open_new_tab(url)
        return
    token = secrets.token_urlsafe(32)
    instance = secrets.token_hex(8)
    manager = Manager()
    preferences = Preferences(STATE, SERVICES)
    origin = f'http://127.0.0.1:{args.port}'
    operations = threading.Lock()
    upgrade_execution = threading.Lock()
    stop_upgrades = threading.Event()
    restarting = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self):
            return (self.headers.get('Host') == f'127.0.0.1:{args.port}'
                    and self.headers.get('Origin', origin) == origin)

        def authorized(self):
            return self.local() and self.headers.get('Authorization') == 'Bearer ' + token

        def reply(self, value, code=200):
            payload = json.dumps(value).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def archive_entry_page(self, path, query):
            query_params = parse_qsl(query, keep_blank_values=True)
            recovery = ('recovery', '1') in query_params
            params = [(key, value) for key, value in query_params if key != 'recovery']
            suffix = '?' + urlencode(params) if params else ''
            english = dict(params).get('lang') == 'en'
            destination = '/' + suffix
            wait_route = refresh = False
            code = 200
            if path == '/stopped':
                current = manager.snapshot('experiments')
                if current['state'] == 'stopping':
                    message = ('正在退出项目控制台…', 'Stopping Project Console…')
                    refresh = True
                elif current['state'] == 'stopped' and not current.get('error'):
                    message = ('项目控制台已退出。', 'Project Console has stopped.')
                else:
                    message = ('项目控制台尚未退出。', 'Project Console has not stopped.')
            else:
                with operations:
                    current = manager.snapshot('experiments')
                    connecting = current['state'] != 'running'
                    if current['state'] == 'stopped':
                        with suppress(ValueError, OSError, RuntimeError, portalocker.LockException):
                            manager.submit('experiments', 'start', None).join(timeout=8)
                        current = manager.snapshot('experiments')
                if current['state'] == 'running':
                    destination = project_origin(self.headers, 'experiments') + '/' + suffix
                    wait_route = connecting and destination.startswith('https://')
                    if not wait_route:
                        self.send_response(302)
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Location', destination)
                        self.end_headers()
                        return
                    message = ('正在连接项目控制台…', 'Connecting to Project Console…')
                elif current['state'] in ('starting', 'stopping', 'restarting'):
                    message = ('正在等待项目控制台就绪…', 'Waiting for Project Console…')
                    refresh = True
                else:
                    message = ('项目控制台无法启动。', 'Project Console could not start.')
                    code = 503
            page = (Path(__file__).parent / 'archive' / 'connect.html').read_text()
            guest = is_guest(self.headers)
            error = '' if guest else current.get('error', '')
            control = ''
            pid, created = current.get('pid'), current.get('created')
            if (path == '/' and not guest and current['state'] in ('starting', 'unavailable')
                    and type(pid) is int and type(created) in (int, float)):
                if recovery or current['state'] == 'unavailable':
                    refresh = False
                    label = f'Restart Project Console (PID {pid})' if english else f'重启项目控制台（PID {pid}）'
                    control = (f'<button id="recover-archive" data-pid="{pid}" data-created="{created}" '
                               f'data-token="{token}">{label}</button>')
                else:
                    href = '/?' + urlencode([*params, ('recovery', '1')])
                    label = 'Recover Project Console' if english else '恢复项目控制台'
                    control = f'<a href="{escape(href, quote=True)}">{label}</a>'
            page = page.replace('__RECOVERY_CONTROL__', control)
            values = {
                '__LANG__': 'en' if english else 'zh',
                '__TITLE__': 'Project Console' if english else '项目控制台',
                '__MESSAGE__': message[english],
                '__ARCHIVE_DESTINATION__': destination,
                '__OPEN__': 'Open Project Console' if english else '打开项目控制台',
                '__ERROR__': error,
            }
            for marker, value in values.items():
                page = page.replace(marker, escape(value, quote=True))
            page = page.replace('__REFRESH__', '<meta http-equiv="refresh" content="2">' if refresh else '')
            page = page.replace('__WAIT_ROUTE__', 'true' if wait_route else 'false')
            self.page(page, code=code)

        def page(self, page, *, code=200, ancestor="'none'"):
            self.send_response(code)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Referrer-Policy', 'same-origin')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', f"frame-ancestors {ancestor}; base-uri 'none'")
            self.end_headers()
            self.wfile.write(page.encode())

        def do_GET(self):
            request_url = urlsplit(self.path)
            path = request_url.path
            if path in ('/', '/stopped', '/service-restart') or path in CONSOLE_ASSETS:
                if not self.local():
                    self.send_error(403)
                    return
                if path in CONSOLE_ASSETS:
                    return serve_page_asset(self, path, CONSOLE_ASSETS)
                if path == '/service-restart':
                    page = Path(__file__).with_name('restart_bridge.html').read_text()
                    return self.page(page.replace('__CONSOLE_TOKEN__', token),
                                     ancestor='http://127.0.0.1:* https://*.ts.net:*')
                return self.archive_entry_page(path, request_url.query)
            if not self.authorized():
                self.reply({'error': 'Session expired. Refresh the page to reconnect.'}, 403)
                return
            guest = is_guest(self.headers)
            if self.path == '/api/services':
                rows = manager.snapshots(key for key in SERVICES if not guest or key in GUEST_SERVICES)
                for row in rows:
                    row['exit_allowed'] = not guest or permits_guest_action(
                        'console', '/api/action', {'action': 'exit', 'service': row['id']},
                    )
                self.reply({'application': 'learndl-monitor',
                            'services': rows,
                            'preferences': preferences.read(), 'instance': instance,
                            'restart_batch': manager.restart_status(),
                            **({} if guest else {'desktop_upgrade': upgrades.desktop_upgrade_status()})})
            elif self.path == '/api/auto-restart':
                status = restart_worker.status
                workers = {key: row for key, row in status['workers'].items() if not guest or key in GUEST_SERVICES}
                self.reply({'reason': status['reason'], 'workers': workers})
            elif path in ('/api/upgrade', '/api/upgrade/installation'):
                if guest:
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                self.upgrade_operation(upgrades.preview if path == '/api/upgrade' else upgrades.installation_preview)
            elif path == '/api/warnings':
                self.reply(*warning_response())
            elif self.path == '/api/resources':
                from src.shared.resource.host import sample_resources

                self.reply(asdict(sample_resources(ROOT)))
            elif self.path.startswith('/api/log/') and self.path.split('/')[-1] in SERVICES:
                key = self.path.split('/')[-1]
                if guest and key not in GUEST_SERVICES:
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                path = STATE / (key + '.log')
                if path.exists():
                    with path.open('rb') as stream:
                        stream.seek(max(0, path.stat().st_size - 16000))
                        content = stream.read().decode(errors='replace')
                else:
                    content = ''
                self.reply({'log': content})
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.authorized() or self.headers.get('Origin') != origin:
                self.reply({'error': 'Console request was not authorized.'}, 403)
                return
            if self.path not in ('/api/action', '/api/preferences', '/api/archive-preferences', '/api/restart', '/api/restart-services', '/api/upgrade'):
                self.reply({'error': 'Unknown console operation.'}, 404)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size < 4096:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError('Expected an object')
                if is_guest(self.headers) and not permits_guest_action('console', self.path, data):
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                if self.path == '/api/upgrade':
                    return self.upgrade_operation(lambda: upgrades.submit(data.get('id')), 202)
                with operations:
                    self.handle_operation(data)
            except (ValueError, KeyError) as exc:
                self.reply({'error': str(exc)}, 400)

        def upgrade_operation(self, operation, code=200):
            from src.ops.patch_ledger import MigrationError
            import sqlite3

            try:
                self.reply(operation(), code)
            except ValueError as exc:
                self.reply({'error': str(exc)}, 409)
            except (MigrationError, OSError, RuntimeError, sqlite3.Error, SyntaxError,
                    subprocess.SubprocessError, portalocker.LockException) as exc:
                self.reply({'error': str(exc)}, 503)

        def handle_operation(self, data):
            nonlocal restarting
            if restarting:
                self.reply({'error': 'The console is restarting. Try again shortly.'}, 503)
            elif self.path in ('/api/preferences', '/api/archive-preferences'):
                try:
                    scope = tuple(ARCHIVE_SERVICES.values()) if self.path == '/api/archive-preferences' else None
                    upgrades.validate_desktop_upgrade_setting(data)
                    saved = preferences.update(data, order_scope=scope)
                except (OSError, portalocker.LockException):
                    self.reply({'error': 'Could not save console preferences. Please try again.'}, 503)
                else:
                    self.reply({'preferences': saved})
            elif self.path == '/api/restart-services':
                self.reply({'restart_batch': manager.restart_running(data.get('targets'), affected=data.get('affected') is True,
                                                                     retry=data.get('retry') is True)}, 202)
            elif self.path == '/api/restart':
                from src.ops.monitor_lock import interface_operation

                batch = manager.restart_status()
                if (batch and batch['active']) or any(lock.locked() for lock in manager.locks.values()):
                    self.reply({'error': 'A service operation is in progress. Try again shortly.'}, 409)
                    return
                if not upgrade_execution.acquire(blocking=False):
                    self.reply({'error': 'A local upgrade is in progress. Try restarting the console shortly.'}, 409)
                    return
                try:
                    with interface_operation(STATE, key='console'):
                        stop_upgrades.set()
                        restarting = True
                        try:
                            self.reply({'instance': instance}, 202)
                        finally:
                            # shutdown() must run outside the serve_forever thread.
                            threading.Thread(target=server.shutdown).start()
                finally:
                    upgrade_execution.release()
            else:
                manager.submit(data['service'], data['action'], data.get('pid'), data.get('created'))
                self.reply({'accepted': True}, 202)

    with portalocker.Lock(str(STATE / 'server.lock'), timeout=0):
        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
            record.write_text(json.dumps({'url': origin, 'token': token, 'pid': os.getpid(), 'created': psutil.Process().create_time()}))
            record.chmod(0o600)
            upgrades.start_desktop_worker(stop_upgrades, upgrade_execution)
            restart_worker = start_auto_restart(manager, stop_upgrades, upgrade_execution)
            try:
                server.serve_forever()
            finally:
                stop_upgrades.set()
    if restarting:
        os.execv(sys.executable, [sys.executable, '-m', 'src.api.learndl_monitor', '--serve', '--port', str(args.port)])


if __name__ == '__main__':
    main()
