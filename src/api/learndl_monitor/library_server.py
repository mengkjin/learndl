"""Loopback HTTP UI shared by the two artifact catalogs."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, parse_qsl, quote, urlencode, urlsplit
from zipfile import BadZipFile

import psutil

from .artifact_library import Library, open_folder, open_local
from .access import ADMIN_REQUIRED, is_guest, permits_guest_action, project_origin
from .mail_html import static_mail_html
from .restart_control import restart_frame_source
from .page_assets import PAGE_ASSETS, serve_page_asset
from .pdf_preview import serve_pdf_asset
from .warnings import warning_response
from .services import MODEL_SERVICES, SERVICES, STATE, guard_service_actions
from .service_code import capture_project_code, project_code


__all__ = ['main', 'library_markup']


def library_markup(page):
    """Fill common catalog layout fragments in the mail and project shells."""
    return (page.replace('__LISTING__', Path(__file__).with_name('artifact_listing.html').read_text())
            .replace('__MANAGEMENT__', Path(__file__).with_name('artifact_management.html').read_text()))


def main(kind, *, state=STATE):
    port = SERVICES[kind]['port']
    origin = f'http://127.0.0.1:{port}'
    token = secrets.token_urlsafe(32)
    comparing = kind == 'compare'
    model_worker = kind in MODEL_SERVICES.values() or comparing
    management = kind == 'model_management'
    created = psutil.Process().create_time()
    catalog = Library('model_preview' if model_worker else kind, state=state)
    if comparing:
        from .compare_view import ComparisonShelf

        comparison = ComparisonShelf(catalog)
    else:
        comparison = None
    restart_source = restart_frame_source(state)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def local(self):
            return self.headers.get('Host') == f'127.0.0.1:{port}' and self.headers.get('Origin', origin) == origin

        def authorized(self):
            return self.local() and hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token)

        def headers_for(self, status, mime, length, *, referrer='no-referrer'):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(length))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', referrer)

        def reply(self, value, status=200, html=False, *, ancestor="'none'"):
            output = (value if html else json.dumps(value, ensure_ascii=False)).encode()
            self.headers_for(status, 'text/html; charset=utf-8' if html else 'application/json', len(output),
                             referrer='same-origin' if html else 'no-referrer')
            self.send_header('Content-Security-Policy',
                             "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                             f"connect-src 'self'; img-src 'self' data: blob:; worker-src 'self'; "
                             f"frame-src 'self' blob: {restart_source}; base-uri 'none'; frame-ancestors {ancestor}")
            self.end_headers()
            self.wfile.write(output)

        def do_GET(self):
            url = urlsplit(self.path)
            if not self.local():
                return self.reply({'error': 'Forbidden'}, 403)
            if is_guest(self.headers) and (management or url.path == '/api/model-management'
                                           or kind != 'mail_archive' and url.path == '/manage'):
                return self.reply({'error': ADMIN_REQUIRED}, 403)
            if url.path in PAGE_ASSETS:
                return serve_page_asset(self, url.path)
            pdf_member = url.path.removeprefix('/pdfjs-5.7.284/')
            if kind == 'model_preview' and pdf_member != url.path:
                return serve_pdf_asset(self, pdf_member)
            if url.path == '/health':
                return self.reply({'ok': True})
            archive = project_origin(self.headers, 'experiments')
            if model_worker and url.path in ('/', '/preview', '/manage', '/compare'):
                self.send_response(302)
                self.send_header('Location', archive + ('/compare' if comparing else '/manage' if management or url.path == '/manage' else '/preview')
                                 + ('?' + url.query if url.query else ''))
                self.end_headers()
                return
            if kind == 'mail_archive' and url.path in ('/', '/manage'):
                query = dict(parse_qsl(url.query, keep_blank_values=True))
                if url.path == '/manage' and not is_guest(self.headers):
                    query['mode'] = 'manage'
                self.send_response(302)
                self.send_header('Location', archive + '/mail' + ('?' + urlencode(query) if query else ''))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                return
            if not self.authorized():
                return self.reply({'error': 'Forbidden'}, 403)
            if url.path == '/api/warnings':
                return self.reply(*warning_response())
            params = parse_qs(url.query)
            def param(name, default=''):
                return params.get(name, [default])[0]

            try:
                if url.path == '/api/list':
                    return self.reply(catalog.listing(param('run')))
                if url.path == '/api/mail-issues' and kind == 'mail_archive':
                    return self.reply(catalog.mail_issues())
                if url.path == '/api/publisher-mail-body' and kind == 'mail_archive':
                    return self.reply({'body': catalog.publisher_body(catalog.available_row(param('id')))})
                if url.path == '/api/mail-headers' and kind == 'mail_archive':
                    return self.reply(catalog.mail_headers(catalog.available_row(param('id'))))
                if (url.path, kind) in (('/api/mail-html', 'mail_archive'), ('/api/preview-html', 'model_preview')):
                    path, _, mime = catalog.file(catalog.available_row(param('id')), int(param('index')))
                    if mime != 'text/html':
                        raise ValueError('Select an HTML file')
                    limit = 16 * 1024 * 1024
                    with path.open('rb') as stream:
                        source = stream.read(limit + 1)
                    if len(source) > limit:
                        raise ValueError('HTML file exceeds the 16 MiB browser preview limit')
                    content = source.decode('utf-8-sig', errors='replace')
                    return self.reply({'html': static_mail_html(content) if content.strip() else ''})
                if url.path == '/api/models' and kind in ('model_preview', 'compare'):
                    return self.reply(catalog.model_listing(param('run')))
                if url.path == '/api/model-management' and model_worker:
                    from src.res.model.workflow.model_management import MOVE_JOURNAL, inventory

                    if management and (key := param('config')):
                        from src.res.model.workflow.model_management.details import saved_model_config

                        row = inventory(catalog.management_context()).get(key)
                        if row is None:
                            return self.reply({'error': 'Model build is no longer available'}, 404)
                        return self.reply({'config': saved_model_config(row)})
                    records = list(inventory(catalog.management_context(),
                                             details=management and param('details') == '1').values())
                    ticket_data = {}
                    if management:
                        from src.res.model.workflow.model_management.tickets import TicketStore

                        tickets = TicketStore(catalog.config)
                        from .model_update_warnings import model_warnings

                        ticket_data = {'tickets': tickets.list(), 'ticket_host': tickets.paired_server(),
                                       'warnings': [warning.payload() for warning in model_warnings()]}
                    return self.reply({'records': records, **ticket_data,
                                       'pending': (catalog.state / MOVE_JOURNAL).is_file()})
                if url.path == '/api/restart-needed':
                    return self.reply({'files': project_code(created), 'content_verified': True})
                if url.path == '/api/chapters':
                    row = catalog.available_row(param('id'))
                    return self.reply(catalog.chapters(row, max(0, int(param('page', '0'))), param('run')))
                if url.path == '/api/spreadsheet':
                    row = catalog.available_row(param('id'))
                    return self.reply(catalog.spreadsheet(row, int(param('index', '0')), param('sheet')))
                if url.path == '/api/file':
                    path, name, mime = catalog.file(catalog.available_row(param('id')), int(param('index', '0')))
                    with path.open('rb') as stream:
                        self.headers_for(200, mime, os.fstat(stream.fileno()).st_size)
                        self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(name, safe=''))
                        self.send_header('Content-Security-Policy', "sandbox; default-src 'none'")
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile, 1024 * 1024)
                    return
                self.reply({'error': 'Not found'}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, KeyError, IndexError, ValueError, BadZipFile) as exc:
                self.reply({'error': str(exc)}, 409)

        @guard_service_actions(state, kind)
        def do_POST(self):
            if not self.authorized() or self.path != '/api/action':
                return self.reply({'error': 'Forbidden'}, 403)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 64 * 1024:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError('Expected an object')
                guest = is_guest(self.headers)
                if guest and not permits_guest_action(kind, self.path, data):
                    return self.reply({'error': ADMIN_REQUIRED}, 403)
                action = data['action']
                if comparison is not None:
                    if action == 'compare':
                        return self.reply(comparison.calculate(data, guest))
                    if action == 'export':
                        path = comparison.export(data.get('id'), data.get('format'), guest)
                        with path.open('rb') as stream:
                            self.headers_for(200, 'application/octet-stream', os.fstat(stream.fileno()).st_size)
                            self.send_header('Content-Disposition', f'attachment; filename="{path.name}"')
                            self.end_headers()
                            shutil.copyfileobj(stream, self.wfile, 1024 * 1024)
                        return
                    return self.reply({'error': 'Unknown model comparison operation'}, 400)
                if management and action in ('create_model_ticket', 'confirm_model_ticket'):
                    from src.res.model.workflow.model_management import inventory
                    from src.res.model.workflow.model_management.tickets import TicketStore

                    tickets = TicketStore(catalog.config)
                    if action == 'confirm_model_ticket':
                        return self.reply(tickets.confirm(data['id'], data.get('confirmation', '')))
                    row = inventory(catalog.management_context())[data['id']]
                    if (data.get('fingerprint') != row.get('fingerprint') or data.get('name') != row['name']
                            or data.get('prior_ticket') != row.get('last_success')):
                        raise ValueError('The selected build changed. Refresh and review the model again.')
                    return self.reply(tickets.create(row, data['operation'], data.get('value', ''),
                                                     data.get('include_snapshot') is not False, count=data.get('count', 1)))
                if management and action not in ('history_models', 'undo_models', 'plan_models', 'apply_models'):
                    return self.reply({'error': 'Unknown model management operation'}, 400)
                if action in ('history_models', 'undo_models') and management:
                    from src.res.model.workflow.model_management import operation_history, undo_latest

                    context = catalog.management_context()
                    if action == 'history_models':
                        return self.reply(operation_history(context))
                    return self.reply(undo_latest(context, apply=data.get('apply') is True,
                                                  expected=data.get('operation_id'), copies_only=True))
                if action in ('plan_models', 'apply_models') and (management or
                        kind == 'model_preview' and data.get('operation') == 'hide'):
                    from src.res.model.workflow.model_management import manage

                    if data['operation'] not in ('hide', 'show'):
                        raise ValueError('Use a server ticket for model operations')
                    return self.reply(manage(catalog.management_context(), data['operation'], data['items'],
                                             apply=action == 'apply_models', copies_only=True))
                if action in ('archive', 'unarchive', 'delete', 'restore', 'purge') and kind == 'mail_archive':
                    ids = data['ids']
                    if not isinstance(ids, list) or len(ids) > 500 or not all(isinstance(i, str) for i in ids):
                        raise ValueError('Select up to 500 items')
                    return self.reply(catalog.manage(action, ids))
                if action == 'set_mail_annotation' and kind == 'mail_archive':
                    return self.reply(catalog.set_mail_annotation(data['id'], data['field'], data['value']))
                if action == 'model_folder' and kind == 'model_preview':
                    path = catalog.model_folder(data['id'], data.get('build'))
                    return self.reply({'folder': open_folder(path) if data.get('open_locally') is True else str(path)})
                row = catalog.available_row(data['id'])
                if action == 'start' and kind == 'model_preview' and data.get('kind', row['type']) != row['type']:
                    raise ValueError('Select a model experiment of the requested type')
                if action == 'open_attachment' and kind == 'mail_archive':
                    return self.reply({'file': catalog.open_mail_attachment(row, int(data['index']))})
                if action == 'open_file' and kind == 'model_preview':
                    path, _, _ = catalog.file(row, 0)
                    return self.reply({'file': open_local(path)})
                if action == 'folder':
                    if row.get('trashed'):
                        raise ValueError('Restore the item to open it')
                    path = row['path']
                    return self.reply({'folder': open_folder(path) if data.get('open_locally') is True
                                       else str(path if path.is_dir() else path.parent)})
                return self.reply(catalog.experiment(row, action, guest=guest))
            except PermissionError:
                self.reply({'error': ADMIN_REQUIRED}, 403)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                self.reply({'error': str(exc)}, 409)

    capture_project_code()
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        process = psutil.Process()
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(mode='w', dir=state, delete=False) as record:
            json.dump({'port': port, 'token': token, 'pid': process.pid, 'created': created}, record)
        Path(record.name).replace(state / f'{kind}.control.json')
        server.serve_forever()
