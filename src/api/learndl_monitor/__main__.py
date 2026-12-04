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
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request
from urllib.parse import urlsplit
import webbrowser

import portalocker
import psutil

from .preferences import Preferences
from .access import ADMIN_REQUIRED, GUEST_SERVICES, is_guest, permits_guest_action, project_origin, role_page
from .page_assets import PAGE_ASSETS, serve_page_asset
from .warnings import warning_response
from . import upgrades
from .services import ARCHIVE_SERVICES, ROOT, STATE, Manager, SERVICES, open_loopback

__all__ = ['main']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8500)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    record = STATE / 'console.json'
    if not args.serve:
        from src.automation.patch_services import interface_operation

        with interface_operation(STATE, key='console'), portalocker.Lock(str(STATE / 'launch.lock'), timeout=5):
            existing = None
            try:
                existing = json.loads(record.read_text())
                with open_loopback(Request(existing['url'] + '/api/services', headers={'Authorization': 'Bearer ' + existing['token'], 'Origin': existing['url']}), timeout=2) as response:
                    assert json.load(response)['application'] == 'learndl-monitor'
            except (OSError, ValueError, AssertionError, KeyError):
                existing = None
            if not existing:
                with (STATE / 'console.log').open('ab') as log:
                    process = subprocess.Popen([sys.executable, '-m', 'src.api.learndl_monitor', '--serve', '--port', str(args.port)],
                                               cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=os.name != 'nt')
                import time
                for _ in range(50):
                    if process.poll() is not None:
                        raise RuntimeError('Console failed to start. See ' + str(STATE / 'console.log'))
                    try:
                        existing = json.loads(record.read_text())
                        if existing['pid'] == process.pid:
                            break
                    except (OSError, ValueError):
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError('Console startup timed out')
        assert existing is not None
        url = existing['url'] + '/'
        console_port = urlsplit(existing['url']).port
        ports = sorted({console_port, *(service['port'] for service in SERVICES.values())})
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

        def authorized(self):
            return (self.headers.get('Host') == f'127.0.0.1:{args.port}'
                    and self.headers.get('Origin', origin) == origin
                    and self.headers.get('Authorization') == 'Bearer ' + token)

        def reply(self, value, code=200):
            payload = json.dumps(value).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            request_url = urlsplit(self.path)
            path = request_url.path
            if path == '/' and not any(part == 'recovery=1' for part in request_url.query.split('&')):
                if self.headers.get('Host') != f'127.0.0.1:{args.port}' or self.headers.get('Origin', origin) != origin:
                    return self.send_error(403)
                with operations:
                    current = manager.snapshot('experiments')
                    connecting = current['state'] in ('stopped', 'starting', 'restarting')
                    if current['state'] == 'stopped':
                        with suppress(ValueError, OSError, RuntimeError, portalocker.LockException):
                            worker = manager.submit('experiments', 'start', None)
                            worker.join(timeout=8)
                        current = manager.snapshot('experiments')
                destination = project_origin(self.headers, 'experiments') + '/'
                if request_url.query:
                    destination += '?' + request_url.query
                if connecting and current['state'] == 'running' and destination.startswith('https://'):
                    page = (Path(__file__).parent / 'archive' / 'connect.html').read_text()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Security-Policy', "frame-ancestors 'none'; base-uri 'none'")
                    self.end_headers()
                    self.wfile.write(page.replace('__ARCHIVE_DESTINATION__', escape(destination, quote=True)).encode())
                    return
                self.send_response(302)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Location', destination if current['state'] == 'running' else '/?recovery=1')
                self.end_headers()
                return
            if path in ('/', '/service-restart') or path in PAGE_ASSETS:
                if (self.headers.get('Host') != f'127.0.0.1:{args.port}'
                        or self.headers.get('Origin', origin) != origin):
                    self.send_error(403)
                    return
                if path in PAGE_ASSETS:
                    return serve_page_asset(self, path)
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Referrer-Policy', 'same-origin')
                self.send_header('Cache-Control', 'no-store')
                if path == '/service-restart':
                    self.send_header('Content-Security-Policy',
                                     "frame-ancestors http://127.0.0.1:* https://*.ts.net:*; base-uri 'none'")
                    self.end_headers()
                    page = Path(__file__).with_name('restart_bridge.html').read_text()
                    self.wfile.write(page.replace('__CONSOLE_TOKEN__', token).encode())
                    return
                self.send_header('Content-Security-Policy', "frame-ancestors 'none'; base-uri 'none'")
                self.end_headers()
                page = Path(__file__).with_name('index.html').read_text()
                guest = is_guest(self.headers)
                syncthing_access = ('role="link" aria-disabled="true"' if guest else
                                    'href="http://127.0.0.1:8384/" target="_blank" rel="noopener noreferrer"')
                catalog = {'services': [dict(service, id=key, state='checking') for key, service in SERVICES.items()
                                        if key not in ARCHIVE_SERVICES.values() and (not guest or key in GUEST_SERVICES)],
                           'preferences': preferences.read()}
                page = role_page(page, self.headers).replace('__CONSOLE_TOKEN__', token)
                page = page.replace('__CONSOLE_CATALOG__', json.dumps(catalog).replace('<', '\\u003c'), 1)
                self.wfile.write(page.replace('__SYNCTHING_ACCESS__', syncthing_access).encode())
                return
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
                            'restart_batch': manager.restart_status()})
            elif path in ('/api/upgrade', '/api/upgrade/installation'):
                if guest:
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                self.upgrade_operation(upgrades.preview if path == '/api/upgrade' else upgrades.installation_preview)
            elif path == '/api/warnings':
                self.reply(*warning_response())
            elif self.path == '/api/resources':
                from src.api.task_monitor.resources import sample_resources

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
            from src.automation.version_patch import MigrationError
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
                    saved = preferences.update(data, order_scope=scope)
                except (OSError, portalocker.LockException):
                    self.reply({'error': 'Could not save console preferences. Please try again.'}, 503)
                else:
                    self.reply({'preferences': saved})
            elif self.path == '/api/restart-services':
                self.reply({'restart_batch': manager.restart_running(data.get('targets'), affected=data.get('affected') is True,
                                                                     retry=data.get('retry') is True)}, 202)
            elif self.path == '/api/restart':
                from src.automation.patch_services import interface_operation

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
            try:
                server.serve_forever()
            finally:
                stop_upgrades.set()
    if restarting:
        os.execv(sys.executable, [sys.executable, '-m', 'src.api.learndl_monitor', '--serve', '--port', str(args.port)])


if __name__ == '__main__':
    main()
