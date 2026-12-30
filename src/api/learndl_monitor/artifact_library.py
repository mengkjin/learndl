"""Local catalog and file operations for synchronized mail and model outputs."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
from email import policy
from email.parser import BytesHeaderParser
from hashlib import sha256
import json
import mimetypes
from pathlib import Path
import re
import shutil
from uuid import uuid4

import portalocker

from src.shared.artifact_config import Config
from src.ops.artifact_exchange.core import archive_target, received_batches, experiment_members, received_member
from src.shared.file_ops import atomic_json, fsync_dir, real_tree
from src.ops.artifact_exchange.manifest import safe_path
from src.ops.artifact_exchange.model_builds import archived_builds
from src.shared.model_provenance import LOG_PHASES, metadata_path, model_id, read_properties
from src.ops.artifact_exchange.model_metadata import BACKFILL_TASK, INVENTORY
from src.ops.tasks.model_update_history import TaskIndex, mail_classification, publisher_mail, task_index
from src.shared.model_update_activity import MODEL_UPDATE
from .instances import Instances
from .model_catalog import describe_html_logs, html_log_run
from .services import ROOT, STATE


__all__ = ['Library', 'open_folder', 'open_local', 'LOCAL_DATA_TYPES', 'read_json', 'existing']

LOCAL_DATA_TYPES = frozenset({
    '.txt', '.md', '.log', '.csv', '.json', '.jsonl', '.yaml', '.yml', '.toml',
    '.pdf', '.xlsx', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.zip', '.sqlite3', '.parquet', '.feather',
})


def read_json(path):
    return json.loads(real_tree(path).read_text())


def existing(root, relative):
    path = real_tree(root / safe_path(relative))
    if path.is_file():
        return path
    return None


def _mail_type(metadata):
    explicit = metadata.get('mail_type')
    if explicit in ('research', 'daily', 'weekly', 'data_update', 'watchdog', 'maintenance', 'storage', 'other', MODEL_UPDATE):
        return explicit
    keywords = re.sub(r'[_/-]+', ' ', ' '.join(str(metadata.get(key) or '') for key in
                                                     ('task', 'script', 'subject')))
    for category, pattern in (
        ('watchdog', r'\bwatchdog\b|看门狗'),
        ('daily', r'\bdaily (?:data )?update\b|日更'),
        ('weekly', r'\bweekly (?:data )?update\b|周更'),
        ('data_update', r'\b(?:tracking update|rcquant sec backfill)\b|数据更新'),
        ('storage', r'\b(?:storage (?:insights|report)|disk usage)\b|存储报告'),
        ('maintenance', r'\b(?:autofix|git update|version patch|maintenance|host startup)\b|系统维护'),
        ('research', r'\b(?:research|train(?:ing)?|resume test(?:ing)?|test (?:model|linear)|update models|tensorboard|optuna|experiment)\b|研究|模型训练'),
    ):
        if re.search(pattern, keywords, re.IGNORECASE):
            return category
    return 'research' if metadata.get('model_runs') else 'other'


def _mail_timestamp(value):
    try:
        date = datetime.fromisoformat(value)
        return (date if date.tzinfo else date.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, TypeError, OverflowError, OSError):
        return float('-inf')


def _read_mail_headers(path):
    with path.open('rb') as stream:
        return BytesHeaderParser(policy=policy.default).parsebytes(stream.read(64 * 1024))


def _mail_is_outbound(row):
    """Recognize mail addressed outside the sending account, including older archives."""
    try:
        original = row['path'] / ('message.eml' if row.get('publisher_copy') else 'mail/message.eml')
        archived = next((path for _, path in row.get('files', ()) if path == original), None)
        if row.get('trashed'):
            archived = existing(row['path'], 'mail/message.eml')
        if archived is None:
            return False
        headers = _read_mail_headers(archived)

        def addresses(*keys):
            return {address.addr_spec.casefold() for key in keys for header in headers.get_all(key, [])
                    for address in header.addresses if address.username and address.domain}

        senders = addresses('From')
        return bool(senders and addresses('To', 'Cc', 'Bcc') - senders)
    except (OSError, ValueError, IndexError):
        return False


def _mail_annotation_id(row):
    # The trash entry uses a temporary id. Keep annotations tied to the original mail.
    return sha256(str(row['original']).encode()).hexdigest() if row.get('trashed') else row['id']


class Library:
    def __init__(self, kind, config=None, state=STATE):
        self.kind = kind
        self.config = config or Config.load()
        self.state = real_tree(state / kind)
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.instances = Instances(state) if kind == 'model_preview' else None

    def _batches(self, category):
        return received_batches(self.config, category)

    def mail_issues(self):
        """Find archive entries whose declared mail files can no longer be read."""
        directory = real_tree(self.config.results / 'external' / 'mail_archive')
        issues = []
        for source in sorted(directory.glob('*/*/*/source.json'), reverse=True):
            folder = source.parent
            record = {'batch': folder.relative_to(directory).as_posix()}
            try:
                manifest = read_json(source)
                if manifest['category'] != 'mail_archive' or archive_target(manifest, self.config) != folder:
                    raise ValueError('Invalid archive location')
                if not (self.config.state / 'received' / (manifest['id'] + '.json')).is_file():
                    continue
                files = {item['path'] for item in manifest['files']}
            except (OSError, ValueError, TypeError, KeyError):
                issues.append({**record, 'problem': 'manifest', 'files': ['source.json']})
                continue
            try:
                meta = read_json(folder / 'mail/mail.json')
                subject = meta['subject']
                if not isinstance(subject, str) or not isinstance(meta['created_at'], str):
                    raise ValueError('Invalid mail metadata')
                expected = {'mail/' + attachment['file'] for attachment in meta['attachments']}
                expected.add('mail/body.txt')
                expected.update(item for item in files if item in ('mail/body.txt', 'mail/message.eml')
                                or item.startswith('mail/attachments/'))
                missing = []
                for item in sorted(expected):
                    path = existing(folder, item) if item in files else None
                    try:
                        if path is None:
                            raise FileNotFoundError(item)
                        with path.open('rb') as handle:
                            handle.read(1)
                    except OSError:
                        missing.append(item)
                if missing:
                    issues.append({**record, 'problem': 'missing', 'files': missing, 'subject': subject,
                                   'id': sha256(str(folder).encode()).hexdigest()})
            except (OSError, ValueError, TypeError, KeyError):
                issues.append({**record, 'problem': 'metadata', 'files': ['mail/mail.json']})
        return issues

    def management_context(self):
        from src.ops.model_management.inventory import management_context

        instances = self.instances
        return management_context(self.config, state=self.state,
                                  instance_state=instances.state if instances else None,
                                  running_instances=instances.discover if instances else None)

    def rows(self, *, tasks: TaskIndex | None = None):
        catalog = {}
        marks_path = self.state / 'archived.json'
        marks = set(read_json(marks_path)) if marks_path.exists() else set()

        def add(path, label, **data):
            key = sha256(str(path).encode()).hexdigest()
            if run := html_log_run(data.get('relative', '')):
                data['run'] = run
            catalog[key] = dict(id=key, path=path, label=label, archived=key in marks, **data)

        if self.kind == 'mail_archive':
            seen_mail = set()
            for folder, manifest in self._batches('mail_archive'):
                try:
                    meta = read_json(folder / 'mail/mail.json')
                    allowed = {item['path'] for item in manifest['files']}
                    files = []
                    for name, relative in [('正文', 'body.txt'), ('原始邮件', 'message.eml'),
                                           *((a['name'], a['file']) for a in meta['attachments'])]:
                        item = 'mail/' + relative
                        if item in allowed and (path := existing(folder, item)):
                            files.append((name, path))
                    add(folder, meta['subject'], metadata=meta, files=files, type='mail',
                        stamp=meta['created_at'], host=manifest['host'])
                    seen_mail.add((manifest['host'], meta.get('notification_id')))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if self.config.role == 'publisher':
                from src.proj import PATH

                if tasks is None:
                    tasks = task_index(self.config, PATH.runtime)
                host = self.config.source_host
                for folder, meta, source in publisher_mail(PATH.email_outbox):
                    if (host, meta['notification_id']) in seen_mail or not mail_classification(host, meta, tasks):
                        continue
                    try:
                        subject = str(_read_mail_headers(source).get('Subject', ''))
                        if subject:
                            add(folder, subject, metadata=meta, files=[('原始邮件', source)], type='mail',
                                stamp=meta['created_at'], host=host, readonly=True, publisher_copy=True)
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
        else:
            from src.ops.model_management.tickets import TicketStore

            ticket_status = TicketStore(self.config).status_by_build()
            for folder, index in archived_builds(self.config):
                ticket = ticket_status.get((index['host'], index['build'].get('fingerprint')), {})
                common = dict(host=index['host'], model=index['model'], model_root=folder,
                              display_name=ticket.get('server_name', folder.parent.name),
                              server_archived=ticket.get('server_archived'),
                              physically_archived=len(folder.relative_to(self.config.results / 'external/models').parts) == 4,
                              lock=None, build=folder.name,
                              historical=index['build'].get('estimated', False))
                package_runs = {run['package']: run_id for run_id, run in index['runs'].items()}
                for item in index['files'].values():
                    name = item['path']
                    if name.startswith('snapshot/'):
                        continue
                    try:
                        path = existing(folder, name)
                    except (OSError, ValueError):
                        continue
                    if path:
                        kind = ('process_log' if name in ('logs/train.md', 'logs/test.md') else
                                'file' if item['kind'] == 'reports' else item['kind'])
                        run = item.get('run') or package_runs.get(item['package'], '')
                        if name.startswith('html/') and path.suffix == '.html':
                            run = path.stem
                        add(path, path.name, type=kind, relative=name, stamp=item['stamp'],
                            run='' if kind == 'process_log' else run,
                            readonly=name.startswith(('configs/', 'logs/', 'metadata/')), **common)

            for folder, manifest in self._batches('model_training'):
                host = manifest.get('host') or 'unknown'
                model = manifest.get('experiment') or manifest['task']
                experiments = experiment_members(manifest)
                common = dict(host=host, model=model, model_root=folder.parent, lock=None,
                              stamp=manifest.get('created_at', ''), batch=folder.name,
                              run=manifest['run_id'], historical=manifest.get('task') == BACKFILL_TASK)
                for item in manifest['files']:
                    relative = item['path']
                    if relative.startswith(('run-log/', 'snapshot/', 'results/factor_residual/')):
                        continue
                    try:
                        path = existing(folder, received_member(manifest, relative, experiments, folder=folder).as_posix())
                    except (OSError, ValueError):
                        continue
                    if path:
                        metadata = relative.startswith(('configs/', 'logs/', 'metadata/'))
                        add(path, path.name, type=('metadata_index' if relative == INVENTORY
                                                   else experiments.get(relative, 'file')),
                            relative=path.relative_to(folder).as_posix(), sha=item['sha256'],
                            readonly=metadata or relative == INVENTORY, **common)

            for identity in self.config.results.glob('external/models/*/*/run_logs/model.json'):
                try:
                    meta = read_json(identity)
                    for phase in LOG_PHASES:
                        if path := existing(identity.parent, f'{phase}.md'):
                            add(path, path.name, type='process_log', lock=None, model_root=identity.parent.parent,
                                relative=f'run_logs/{phase}.md', host=meta['host'], model=meta['model'])
                except (OSError, ValueError, KeyError, TypeError):
                    continue

            from src.proj import PATH
            from src.res.model.core.model_path import source_models
            from src.api.pkgs.dashboard import model_tensorboard

            studies = list(PATH.optuna.glob('*/*.sqlite3'))
            for model, base, archived in source_models(PATH.model):
                try:
                    build = read_properties(metadata_path(base, 'property.jsonl')).get('build', {}).get('name', '')
                    common = dict(host=self.config.source_host, model=model.full_name, lock=base,
                                  model_root=base, archive_stamp=archived, build=build or archived,
                                  physically_archived=bool(archived))
                    for relative in ('configs', 'metadata', 'logs', 'run_logs', 'results'):
                        for path in (base / relative).rglob('*'):
                            try:
                                real_tree(path)
                                if relative == 'results' and path.relative_to(base / relative).parts[0] in (
                                        'tensorboard', 'optuna', 'factor_residual'):
                                    continue
                                if not path.is_file() or any(part.startswith('.') for part in path.relative_to(base).parts):
                                    continue
                                phase_log = path.parent.name in ('run_logs', 'logs') and path.name in ('train.md', 'test.md')
                                add(path, path.name, type='process_log' if phase_log else 'file',
                                    run='', relative=path.relative_to(base).as_posix(),
                                    readonly=relative in ('configs', 'logs', 'metadata'), **common)
                            except (OSError, ValueError):
                                continue
                    events = real_tree(model_tensorboard(base))
                    if events.is_dir() and any(events.rglob('*tfevents*')):
                        add(events, 'TensorBoard', type='tensorboard', **common)
                    for study in (base / 'results/optuna').glob('*.sqlite3'):
                        add(real_tree(study), study.name, type='optuna', **common)
                    for study in studies:
                        if not (base / 'results/optuna' / study.name).exists() and study.stem.rpartition('@')[0] == model.full_name and not archived:
                            add(real_tree(study), study.name, type='optuna', **common)
                except (OSError, ValueError):
                    continue

        trash = self.state / 'trash'
        for meta_path in trash.glob('*/item.json'):
            try:
                record = read_json(meta_path)
                stored = real_tree(meta_path.parent / 'payload')
                if stored.exists():
                    key = meta_path.parent.name
                    catalog[key] = dict(record['row'], id=key, path=stored, trashed=True, original=Path(record['original']))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return catalog

    def listing(self, run='', *, catalog=None):
        rows = []
        annotations = self._mail_annotations() if self.kind == 'mail_archive' else {}
        tasks: TaskIndex = {}
        if self.kind == 'mail_archive':
            from src.proj import PATH

            tasks = task_index(self.config, PATH.runtime)
        records = (self.rows(tasks=tasks) if catalog is None else catalog).values()
        html_logs = describe_html_logs(records) if self.kind == 'model_preview' else {}
        for row in records:
            if row['type'] == 'metadata_index':
                continue
            if run:
                if self.kind == 'mail_archive':
                    if run not in row['metadata'].get('model_runs', []):
                        continue
                elif row.get('run') != run and (
                        row['type'] != 'process_log' or row.get('trashed') or not self.chapters(row, 0, run)['pages']):
                    continue
            public = {k: v for k, v in row.items()
                      if k not in ('path', 'files', 'lock', 'original', 'model_root', 'sha', 'runs')}
            if row['id'] in html_logs:
                public['html_log'] = html_logs[row['id']]
            if row.get('model'):
                public['model_id'] = self.model_id(row)
            files = row.get('files', [])
            public['files'] = [name for name, _ in files]
            if row['type'] == 'mail':
                classification = mail_classification(row['host'], row['metadata'], tasks)
                public['mail_type'] = classification.get('mail_type') or _mail_type(row['metadata'])
                if classification:
                    public['activity_status'] = classification['status']
                public['outbound'] = _mail_is_outbound(row)
                annotation = annotations.get(_mail_annotation_id(row), {})
                public.update(hidden=annotation.get('hidden', False), flagged=annotation.get('flagged', False))
                public['mail_parts'] = [{'body.txt': 'body', 'message.eml': 'original'}.get(
                    path.name, '') if path.parent == row['path'] / 'mail' or row.get('publisher_copy')
                    else '' for _, path in files]
            if row.get('type') == 'mail' and not row.get('trashed'):
                public['bytes'] = sum(path.stat().st_size for _, path in files)
            elif row['path'].is_file():
                public['bytes'] = row['path'].stat().st_size
            else:
                public['bytes'] = 0
            rows.append(public)
        if self.kind == 'mail_archive':
            return sorted(rows, key=lambda row: (_mail_timestamp(row.get('stamp')), row['id']), reverse=True)
        return sorted(rows, key=lambda r: (r.get('stamp', ''), r['label']), reverse=True)

    model_id = staticmethod(model_id)

    def model_folder(self, key, build=None):
        for row in self.rows().values():
            if (row.get('model_root') and not row.get('trashed') and self.model_id(row) == key
                    and (build is None or row.get('build', '') == build)):
                return real_tree(row['model_root'])
        raise ValueError('Model folder unavailable')

    def model_listing(self, run=''):
        from .model_catalog import describe_models

        catalog = self.rows()
        files = self.listing(run, catalog=catalog)
        models = describe_models(catalog.values(), self.model_id)
        from src.ops.model_management import inventory
        for entry in inventory(self.management_context()).values():
            key = entry['model_id']
            if key not in models:
                models[key] = dict(id=key, name=entry['name'], host=entry['host'], builds=[])
            builds = models[key]['builds']
            build = next((build for build in builds if build['build'] == entry['build']), None)
            if build is None:
                build = dict(id=key, name=entry['name'], host=entry['host'],
                    build=entry['build'], source_name=entry['source_name'], module_type=entry['module_type'],
                    module=entry['module'], stage=entry['stage'], short_test=entry['short']=='yes',
                    physically_archived=entry['archived'], experiments=[], versions=[], properties={})
                builds.append(build)
            build['created_at'] = entry['created_at']
        views = self._model_views()
        for key, model in models.items():
            for build in model['builds']:
                status = views.get(key, {}).get(build['build'], 'active')
                build['hidden'] = status != 'active'
        return {'files': files, 'models': models}

    def _model_views(self):
        from src.ops.model_management.inventory import model_views

        return model_views(self.state)

    def available_row(self, key):
        return self.rows()[key]

    def mail_headers(self, row):
        original = row['path'] / ('message.eml' if row.get('publisher_copy') else 'mail/message.eml')
        for index, (_, path) in enumerate(row.get('files', ())):
            if path == original:
                path, _, _ = self.file(row, index)
                message = _read_mail_headers(path)
                return {key: str(message.get(key, '')) for key in ('From', 'To', 'Cc', 'Date')}
        return {}

    def publisher_body(self, row):
        if not row.get('publisher_copy'):
            raise ValueError('Select a retained publisher message')
        from email.parser import BytesParser

        path, _, _ = self.file(row, 0)
        with path.open('rb') as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError('Message exceeds the browser preview limit')
        message = BytesParser(policy=policy.default).parsebytes(raw)
        for part in message.walk():
            if part.get_content_type() == 'text/plain' and not part.get_filename():
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    return payload.decode(part.get_content_charset() or 'utf-8', 'replace')
        return ''

    def open_mail_attachment(self, row, index):
        path, name, _ = self.file(row, index)
        if path.parent != row['path'] / 'mail/attachments':
            raise ValueError('Select a mail attachment')
        # Restrict OS handlers to data files; archived senders can supply any filename.
        if Path(name).suffix.lower() not in LOCAL_DATA_TYPES or path.suffix.lower() != Path(name).suffix.lower():
            raise ValueError('This attachment type cannot be opened on the host. Use Preview instead.')
        return open_local(path)

    def chapters(self, row, page, run=''):
        if row['type'] != 'process_log' or row.get('trashed'):
            raise ValueError('Select a model process log')
        path = real_tree(row['path'])
        offsets = []
        with path.open('rb') as stream:
            while line := stream.readline():
                if line.startswith(b'## '):
                    offsets.append((stream.tell() - len(line), line.decode(errors='replace').strip()[3:]))
            end = stream.tell()
            if not offsets:
                return {'chapters': [], 'pages': 0}
            order = sorted(range(len(offsets)), key=lambda i: offsets[i][1], reverse=True)
            if run:
                order = [i for i in order if offsets[i][1].endswith(' · ' + run)]
            result = []
            for index in order[page * 10:(page + 1) * 10]:
                offset, title = offsets[index]
                length = (offsets[index + 1][0] if index + 1 < len(offsets) else end) - offset
                stream.seek(offset)
                result.append({'title': title, 'content': stream.read(min(length, 256 * 1024)).decode(errors='replace'),
                               'truncated': length > 256 * 1024})
        return {'chapters': result, 'pages': (len(order) + 9) // 10}

    def file(self, row, index):
        if row.get('trashed'):
            raise ValueError('Restore the item to open it')
        if row['type'] == 'mail':
            if index < 0:
                raise ValueError('Invalid attachment index')
            name, path = row['files'][index]
        else:
            path = row['path']
            name = path.name
        path = real_tree(path)
        if not path.is_file():
            raise ValueError('This item is not a file')
        mime = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        if path.suffix.lower() in ('.yaml', '.yml', '.log', '.jsonl', '.toml', '.eml'):
            mime = 'text/plain'
        if row['type'] == 'mail' and mime in ('image/png', 'image/jpeg', 'image/gif', 'image/webp'):
            return path, name, mime
        if mime not in ('text/html', 'text/plain', 'text/markdown', 'application/json', 'application/pdf'):
            mime = 'application/octet-stream'
        return path, name, mime

    def spreadsheet(self, row, index, sheet=''):
        """Return a bounded, read-only worksheet preview."""
        from openpyxl import load_workbook
        from zipfile import ZipFile

        path, name, _ = self.file(row, index)
        from src.shared.model_report import REPORT_NAMES, ReportReader
        if self.kind == 'model_preview' and name in REPORT_NAMES:
            if path.stat().st_size > 128 * 1024**2:
                raise ValueError('模型结果包超过预览大小限制')
            with ReportReader(path) as report:
                return report.preview(sheet)
        if Path(name).suffix.lower() != '.xlsx':
            raise ValueError('请选择模型结果包或 XLSX 文件')
        fallback = '，请打开文件查看' if self.kind == 'model_preview' else '，请下载查看'
        if path.stat().st_size > 32 * 1024**2:
            raise ValueError('工作簿超过预览大小限制' + fallback)
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 128 * 1024**2:
                raise ValueError('工作簿解压后超过预览大小限制' + fallback)
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            names = [worksheet.title for worksheet in book.worksheets]
            if not names:
                raise ValueError('工作簿没有可预览的工作表')
            sheet = sheet or names[0]
            if sheet not in names:
                raise ValueError('工作表不存在')
            worksheet = book[sheet]
            worksheet.reset_dimensions()
            rows = [[str(value)[:1024] if value is not None else '' for value in values]
                    for values in worksheet.iter_rows(max_row=40, max_col=20, values_only=True)]
            while rows and not any(rows[-1]):
                rows.pop()
            width = max((i + 1 for values in rows for i, value in enumerate(values) if value), default=0)
            return {'sheets': names, 'sheet': sheet, 'rows': [values[:width] for values in rows]}
        finally:
            book.close()

    def _mail_annotations(self):
        try:
            return read_json(self.state / 'annotations.json')
        except FileNotFoundError:
            return {}

    def set_mail_annotation(self, key, field, value):
        if (self.kind != 'mail_archive' or not isinstance(key, str)
                or field not in ('hidden', 'flagged') or type(value) is not bool):
            raise ValueError('Expected a mail id, an annotation field, and a boolean value')
        with portalocker.Lock(str(self.state / 'operations.lock'), timeout=2):
            row = self.available_row(key)
            annotation_id = _mail_annotation_id(row)
            annotations = self._mail_annotations()
            annotation = annotations.setdefault(annotation_id, {})
            if value:
                annotation[field] = True
            else:
                annotation.pop(field, None)
            if not annotation:
                del annotations[annotation_id]
            atomic_json(self.state / 'annotations.json', annotations)
        return {'id': key, field: value}

    def manage(self, action, keys):
        with portalocker.Lock(str(self.state / 'operations.lock'), timeout=2):
            catalog = self.rows()
            marks_path = self.state / 'archived.json'
            marks = set(read_json(marks_path)) if marks_path.exists() else set()
            results = []
            for key in dict.fromkeys(keys):
                try:
                    row = catalog[key]
                    if row.get('readonly'):
                        raise ValueError('This archived item is read-only')
                    if action in ('archive', 'unarchive'):
                        if row.get('trashed'):
                            raise ValueError('Restore the item before archiving it')
                        (marks.add if action == 'archive' else marks.discard)(key)
                        atomic_json(marks_path, sorted(marks))
                    else:
                        self._move(action, row, marks, marks_path)
                    results.append({'id': key, 'ok': True})
                except (OSError, ValueError, KeyError, portalocker.exceptions.LockException) as exc:
                    results.append({'id': key, 'error': str(exc)})
            return results

    def _move(self, action, row, marks, marks_path):
        path = real_tree(row['path'])
        if row.get('trashed'):
            if action == 'purge':
                shutil.rmtree(path.parent)
                if self.kind == 'mail_archive':
                    annotations = self._mail_annotations()
                    if annotations.pop(_mail_annotation_id(row), None) is not None:
                        atomic_json(self.state / 'annotations.json', annotations)
                return
            if action != 'restore':
                raise ValueError('Choose restore or permanently delete')
            original = real_tree(row['original'])
            with self._write_guards(row):
                if original.exists():
                    raise ValueError('A newer file already occupies the original path')
                original.parent.mkdir(parents=True, exist_ok=True)
                path.rename(original)
                shutil.rmtree(path.parent)
                if row.get('archived'):
                    marks.add(sha256(str(original).encode()).hexdigest())
                    atomic_json(marks_path, sorted(marks))
            return
        if action != 'delete':
            raise ValueError('Move the item to Trash first')
        with self._write_guards(row):
            folder = self.state / 'trash' / uuid4().hex
            folder.mkdir(parents=True)
            saved = {k: str(v) if isinstance(v, Path) else v for k, v in row.items()
                     if k not in ('path', 'files')}
            atomic_json(folder / 'item.json', {'original': str(path), 'row': saved})
            try:
                path.rename(folder / 'payload')
            except OSError:
                shutil.rmtree(folder)
                raise
            fsync_dir(path.parent)
            fsync_dir(folder)
            marks.discard(row['id'])
            atomic_json(marks_path, sorted(marks))

    def _write_guards(self, row):
        from src.ops.artifact_exchange.core import locked

        with ExitStack() as setup:
            if base := row.get('lock'):
                setup.enter_context(portalocker.Lock(str(Path(base) / '.lifecycle.lock'), timeout=0))
            if self.config.role == 'receiver':
                setup.enter_context(locked(self.config, 'receive'))
            if self.instances and row['type'] in ('tensorboard', 'optuna'):
                setup.enter_context(portalocker.Lock(str(self.instances.state / 'operations.lock'), timeout=1))
                candidate = str(row.get('original', row['path']))
                if any(candidate in (item.get('source'), item.get('archive_source'))
                       for item in self.instances.discover()):
                    raise ValueError('Stop the experiment instance before moving its source')
            return setup.pop_all()

    def experiment(self, row, action, *, guest=False):
        if self.instances is None or row.get('trashed') or row['type'] not in ('tensorboard', 'optuna'):
            raise ValueError('Choose an experiment source')
        if action == 'start':
            return self.instances.act({'action': 'start', 'kind': row['type'], 'source': str(row['path'])}, guest=guest)
        if action != 'stop':
            raise ValueError('Unknown experiment action')
        candidates = [r for r in self.instances.discover()
                      if str(row['path']) in (r.get('source'), r.get('archive_source'))
                      and (not guest or r['origin'] == 'managed')]
        if not candidates:
            raise ValueError('This source has no running instance')
        instance = max(candidates, key=lambda item: item['created'])
        return self.instances.act({'action': 'stop', 'kind': instance['kind'],
                                   'pid': instance['pid'], 'created': instance['created']}, guest=guest)


def open_local(path):
    import subprocess
    import sys

    path = real_tree(path)
    command = ['open' if sys.platform == 'darwin' else 'xdg-open', str(path)]
    subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)
    return str(path)


def open_folder(path):
    path = real_tree(path)
    return open_local(path if path.is_dir() else path.parent)
