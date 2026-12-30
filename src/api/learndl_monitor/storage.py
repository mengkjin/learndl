"""Persistent storage snapshot service with asynchronous rescan and email delivery."""
from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
from typing import TypedDict
from urllib.parse import urlsplit

import portalocker
import psutil

from src.api.web.access import project_origin
from src.api.web.page_assets import PANEL_RESIZE, serve_page_asset
from src.api.web.service_activity import service_activity
from src.api.web.service_code import capture_project_code, project_code
from src.api.web.warning import MonitorWarning, WarningField
from src.api.web.warnings import warning_response

from .console_assets import CONSOLE_ASSETS
from .services import STATE, SERVICES

__all__ = ['main', 'report_warnings']


class _StorageStatus(TypedDict):
    busy: bool
    error: str
    snapshot: str
    progress: list[str]
    revision: int
    action: str
    scan_revision: int


def report_warnings(report):
    identity = report['id']
    host = report['source_host']
    displayed_finished = WarningField(('当前报告完成时间', 'Current report finished'), report.get('finished'))
    warnings = {'displayed_finished': displayed_finished.payload()}
    if report.get('complete') is False:
        warnings['partial'] = MonitorWarning(
            f'storage-partial:{identity}', ('存储报告为部分统计', 'Storage report contains partial results'),
            source=(host, host), fields=[displayed_finished],
        ).payload()
    warnings['newer'] = MonitorWarning(
        f'storage-newer:{identity}', ('有新版存储报告可查看', 'A newer storage report is available'),
        source=(host, host), level='info',
        fields=[WarningField(('新版报告完成时间', 'New report finished'), report.get('finished'))],
    ).payload()
    return warnings


def _publish_record(path: Path, address: str) -> None:
    """Expose the service URL only after the complete private record is ready."""
    payload = {'pid': os.getpid(), 'created': psutil.Process().create_time(),
               'url': address, 'control': address + '/scan'}
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(payload), encoding='utf-8')
        pending.chmod(0o600)
        pending.replace(path)


def main():
    from src.proj import MACHINE, PATH
    from src.proj.env.path import storage_reports
    from src.api.pkgs.storage import create_storage_report
    from src.proj.util.filesys.storage_browser import StorageReportServer
    from src.ops.artifact_exchange.storage_insights import ReportCatalog, daily_storage_reports, publish_daily_safe
    from src.shared.artifact_config import Config
    config = Config.load()
    catalog = ReportCatalog(config.shared_root)
    root = PATH.production.resolve()
    daily_folder = daily_storage_reports(root)
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    port = SERVICES['storage']['port']
    origin = f'http://127.0.0.1:{port}'
    lock = threading.Lock()
    active = []
    view_lock = threading.Lock()
    daily_load = threading.Lock()
    token = secrets.token_urlsafe(32)
    status: _StorageStatus = {
        'busy': False, 'error': '', 'snapshot': '', 'progress': [], 'revision': 0,
        'action': '', 'scan_revision': 0,
    }
    started = psutil.Process().create_time()
    reports = []
    active_order = None
    daily_stamp = None
    assets = Path(__file__).parent

    def embed_snapshot(page, parent_origin):
        style = (assets / 'storage_snapshot.css').read_text(encoding='utf-8')
        script = '\n'.join((f'const storageParentOrigin = {json.dumps(parent_origin)};',
                            PANEL_RESIZE.read_text(encoding='utf-8'),
                            (assets / 'storage_snapshot.js').read_text(encoding='utf-8')))
        page = page.replace('</style>', f'</style><style>{style}</style>', 1)
        document, closing, suffix = page.rpartition('</html>')
        return (document + f'<script>{script}</script>' + closing + suffix).encode('utf-8')

    def progress(message):
        status['progress'] = [*status['progress'][-499:], str(message)]

    def activate_report(report, order, *, allow_same=False):
        nonlocal active_order

        def eligible():
            return active_order is None or order > active_order or (allow_same and order == active_order)

        with view_lock:
            if not eligible():
                return False
        server = StorageReportServer(report)
        snapshot_root = server.connection.execute(
            "SELECT value FROM metadata WHERE key='root'").fetchone()
        with view_lock:
            if not snapshot_root or snapshot_root[0] != str(root) or not eligible():
                server.server_close()
                return False
            threading.Thread(target=server.serve_forever, daemon=True).start()
            previous = active[:]
            active[:] = [server]
            reports[:] = [report]
            active_order = order
            status.update(snapshot=report.name, revision=status['revision'] + 1)
        for old in previous:
            old.shutdown()
            old.server_close()
        return True

    def report_order(report):
        return report.stat().st_mtime_ns, report.name

    def load_latest(*folders):
        candidates = {}
        for folder in folders:
            for report in folder.glob('*.html'):
                try:
                    candidates[report] = report_order(report)
                except OSError:
                    continue
        for report in sorted(candidates, key=candidates.__getitem__, reverse=True):
            try:
                if activate_report(report, candidates[report]):
                    break
            except (OSError, ValueError, sqlite3.Error):
                continue

    def refresh_daily():
        nonlocal daily_stamp
        try:
            stamp = daily_folder.stat().st_mtime_ns
        except OSError:
            return
        if stamp == daily_stamp or not daily_load.acquire(blocking=False):
            return
        daily_stamp = stamp

        def load():
            try:
                load_latest(daily_folder)
            finally:
                daily_load.release()

        threading.Thread(target=load, daemon=True).start()

    def scan(email: bool):
        try:
            result = create_storage_report(root=PATH.production, email=email, progress=progress)
            if email and result['email_sent'] is False:
                status['error'] = '报告已生成，但邮件发送失败 / Report generated; email delivery failed'
            publish_daily_safe(PATH.production, 0, force=True, report=result['report'])
            activate_report(result['report'], report_order(result['report']), allow_same=True)
            status['scan_revision'] += 1
        except Exception as exc:
            status['error'] = str(exc)
            progress(str(exc))
        finally:
            status['busy'] = False
            lock.release()

    def send_email():
        try:
            from src.proj.util.web.emailer import Email
            if not reports:
                raise ValueError('No completed snapshot is available')
            progress('Sending current report…')
            sent = Email.send(
                'Project Storage Report', f'Latest storage snapshot: {reports[0].name}',
                attachments=[reports[0]], project_attachments=False,
                confirmation_message='Project Storage Report',
            )
            if not sent:
                raise RuntimeError('邮件发送失败 / Email delivery failed')
            progress('邮件已发送 / Email sent')
        except Exception as exc:
            status['error'] = str(exc)
            progress(str(exc))
        finally:
            status['busy'] = False
            lock.release()

    def submit(action: str, email: bool):
        if not lock.acquire(blocking=False):
            return False
        status.update(busy=True, error='', progress=[], action=action)
        target = send_email if action == 'email' else lambda: scan(email)
        threading.Thread(target=target, daemon=True).start()
        return True

    load_latest(storage_reports(root), daily_folder)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self):
            return (self.headers.get('Host') == f'127.0.0.1:{port}'
                    and self.headers.get('Origin', origin) == origin
                    and self.headers.get('Sec-Fetch-Site') != 'cross-site')

        def end_headers(self):
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('X-Content-Type-Options', 'nosniff')
            super().end_headers()

        def do_GET(self):
            if not self.allowed():
                self.send_error(403)
                return
            if self.path in CONSOLE_ASSETS:
                return serve_page_asset(self, self.path, CONSOLE_ASSETS)
            if self.path == '/' + token + '/restart-needed':
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'files': project_code(started), 'content_verified': True}).encode())
                return
            if self.path == '/' + token + '/warnings':
                payload, code = warning_response()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
                return
            if self.path == '/' + token + '/status':
                refresh_daily()
                sources = [dict(report, warnings=report_warnings(report)) for report in catalog.refresh()]
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(dict(
                    status, email_available=MACHINE.emailable, local_host=config.source_host, sources=sources,
                )).encode())
                return
            remote_prefix = '/' + token + '/remote/'
            if self.path.startswith(remote_prefix):
                identity = urlsplit(self.path).path[len(remote_prefix):]
                report = catalog.entries.get(identity)
                if report is None:
                    self.send_error(404, 'Report unavailable')
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Security-Policy', "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'")
                self.end_headers()
                self.wfile.write(embed_snapshot(report['content'], project_origin(self.headers, 'experiments')))
                return
            prefix = '/' + token + '/snapshot/'
            if self.path.startswith(prefix) and active:
                from urllib.request import urlopen
                # The embedded document uses its query for presentation. Index queries still reach the browser service.
                suffix = '' if urlsplit(self.path).path == prefix else self.path[len(prefix):]
                revision, separator, child_path = suffix.partition('/')
                with view_lock:
                    snapshot = active[0]
                    current_revision = str(status['revision'])
                    if separator and revision.isdecimal():
                        if revision != current_revision:
                            self.send_error(409, 'Storage snapshot has changed')
                            return
                        suffix = child_path
                    with urlopen(snapshot.url + suffix, timeout=10) as response:
                        content = response.read()
                        content_type = response.headers.get('Content-Type', 'application/json')
                        if response.headers.get_content_type() == 'text/html':
                            page = content.decode().replace(snapshot.base, prefix + current_revision + '/')
                            content = embed_snapshot(page, project_origin(self.headers, 'experiments'))
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.end_headers()
                self.wfile.write(content)
                return
            url = urlsplit(self.path)
            if url.path == '/' or re.fullmatch(r'/[a-zA-Z0-9_-]{43}', url.path):
                archive = project_origin(self.headers, 'experiments') + '/storage'
                self.send_response(302)
                self.send_header('Location', archive + ('?' + url.query if url.query else ''))
                self.end_headers()
                return
            self.send_error(404)

        def do_POST(self):
            action = self.path.removeprefix('/' + token + '/')
            if not self.allowed() or self.path not in ('/' + token + '/scan', '/' + token + '/email'):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 <= size < 4096:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(data, dict) or not isinstance(data.get('email', True), bool):
                    raise ValueError('Invalid email option')
            except (ValueError, TypeError):
                self.send_error(400)
                return
            if action == 'email':
                if not MACHINE.emailable:
                    self.send_error(409, 'Email is disabled on this computer')
                    return
                if not reports:
                    self.send_error(409, 'No completed report')
                    return
            try:
                with service_activity(STATE, 'storage', shared=True):
                    if not submit(action, MACHINE.emailable and data.get('email', True)):
                        self.send_error(409, 'An operation is already running')
                        return
            except portalocker.exceptions.LockException:
                self.send_error(409, 'An operation is already running')
                return
            self.send_response(202)
            self.end_headers()

    capture_project_code()
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as service:
        address = f'{origin}/{token}'
        _publish_record(STATE / 'storage.json', address)
        service.serve_forever()


if __name__ == '__main__':
    main()
