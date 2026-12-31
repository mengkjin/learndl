"""Publish one static daily storage summary and discover synced reports."""
from __future__ import annotations

import html
import json
import re
from datetime import datetime
from threading import Lock
from time import monotonic
from html.parser import HTMLParser
from pathlib import Path

import portalocker

from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.shared.file_ops import atomic_json
from .share import STORAGE_REPORTS, component

__all__ = ['metadata', 'embed_metadata', 'daily_storage_reports', 'refresh_daily_safe',
           'publish_daily', 'publish_daily_safe', 'ReportCatalog', 'run_scheduled', 'log_summary']


class _Metadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.capture = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        self.capture = tag == 'script' and dict(attrs).get('id') == 'storage-metadata'

    def handle_data(self, data):
        if self.capture:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == 'script':
            self.capture = False


def metadata(content):
    if '</html>' not in content.lower():
        raise ValueError('Incomplete storage report')
    parser = _Metadata()
    parser.feed(content)
    value = json.loads(''.join(parser.parts))
    if not isinstance(value, dict) or value.get('version') != 1:
        raise ValueError('Unsupported storage report')
    for field in ('root', 'started', 'finished', 'report_id'):
        if not isinstance(value.get(field), str):
            raise ValueError('Invalid storage report metadata')
    datetime.fromisoformat(value['started'])
    datetime.fromisoformat(value['finished'])
    return value


def embed_metadata(content, values):
    content = re.sub(r'<script id="storage-metadata" type="application/json">.*?</script>', '', content, flags=re.S)
    encoded = json.dumps(values, ensure_ascii=False).replace('<', '\\u003c')
    tag = f'<script id="storage-metadata" type="application/json">{encoded}</script>'
    if '</head>' in content:
        return content.replace('</head>', tag + '</head>', 1)
    return content.replace('<style>', tag + '<style>', 1)


def daily_storage_reports(root):
    from src.proj.env.path import storage_reports

    return storage_reports(root) / 'daily'


def log_summary(root: Path) -> None:
    """Log saved results and live free space without starting a new scan."""
    from src.proj import Logger
    from .storage_summary import log_storage_summary

    if sandboxed():
        return
    try:
        root = root.resolve(strict=True)
        log_storage_summary(root, daily_storage_reports(root))
    except Exception as exc:
        Logger.warning(f'Storage | Summary unavailable ({type(exc).__name__})')


def _scan_and_publish(root: Path, folder: Path) -> bool:
    from src.proj import Logger
    from src.proj.util.filesys.storage_report import generate_report

    receipt = folder / 'last_attempt.json'
    start = monotonic()
    started = datetime.now().astimezone().isoformat(timespec='seconds')
    atomic_json(receipt, {'started': started, 'status': 'scan started, no final result yet'})
    stage = 'scan'
    try:
        report_path = folder / f'storage_{datetime.now():%Y%m%d_%H%M%S_%f}.html'
        with Logger.Paragraph('Storage Insights Scan', 1):
            _, report = generate_report(root, report_path)
        stage = 'retention'
        # Keep two local pairs even when publication is unavailable.
        for stale in sorted(folder.glob('storage_*.html'), reverse=True)[2:]:
            stale.unlink(missing_ok=True)
            stale.with_suffix('.sqlite3').unlink(missing_ok=True)
        stage = 'publication'
        status = publish_daily(root, 0, force=True, report=report)
        if status != 'published':
            status = f'publication skipped ({status})'
    except Exception as exc:
        status = f'{stage} failed ({type(exc).__name__})'
    atomic_json(receipt, {'started': started, 'status': status, 'duration': monotonic() - start})
    if status != 'published':
        Logger.error(f'Storage | {status}')
        return False
    return True


def _refresh(root: Path) -> bool:
    from src.proj import Logger

    if sandboxed():
        return False
    try:
        root = root.resolve(strict=True)
        folder = daily_storage_reports(root)
        folder.mkdir(parents=True, exist_ok=True)
        with portalocker.Lock(str(folder / '.daily.lock'), timeout=0):
            return _scan_and_publish(root, folder)
    except portalocker.LockException:
        Logger.warning('Storage | Another scan holds the report lock')
    except Exception as exc:
        Logger.error(f'Storage | Local report unavailable ({type(exc).__name__})')
    return False


def refresh_daily_safe(root):
    """Compatibility entry point for older daily callers."""
    _refresh(Path(root))


def run_scheduled(root: Path) -> bool:
    """Build and publish one snapshot, then include the same summary as the daily log."""
    ok = _refresh(root)
    log_summary(root)
    return ok


def publish_daily(root, updated_at, *, config=None, now=None, force=False, report=None):
    from src.proj.env.path import storage_reports
    from src.proj.util.filesys.storage_report import scan_storage, render_html
    config = config or Config.load()
    if not config.enabled or config.role != 'publisher' or sandboxed():
        return 'disabled'
    root = Path(root).resolve(strict=True)
    now = now or datetime.now().astimezone()
    today = now.date().isoformat()
    target = STORAGE_REPORTS.root(config.shared_root) / component(config.source_host) / 'latest.html'
    private = config.state / 'storage_insights'
    private.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(str(private / 'publish.lock'), timeout=0):
            current = None
            try:
                current = metadata(target.read_text(encoding='utf-8'))
                if not force and current.get('day') == today and current['root'] == str(root) and current.get('source_host') == config.source_host:
                    return 'already published'
            except (OSError, ValueError):
                pass
            content = None
            if report is not None:
                content = Path(report).read_text(encoding='utf-8')
                proposed = metadata(content)
                if proposed['root'] != str(root):
                    raise ValueError('Storage report root does not match publication root')
                if (current and current['root'] == str(root) and current.get('source_host') == config.source_host
                        and datetime.fromisoformat(current['finished']).timestamp() >
                        datetime.fromisoformat(proposed['finished']).timestamp()):
                    return 'newer report already published'
            candidates = [] if content is not None else sorted(
                storage_reports(root).glob('*.html'), key=lambda p: p.stat().st_mtime, reverse=True)
            for candidate_path in candidates:
                try:
                    candidate = candidate_path.read_text(encoding='utf-8')
                    info = metadata(candidate)
                    if info['root'] == str(root) and datetime.fromisoformat(info['started']).timestamp() >= updated_at:
                        content = candidate
                        break
                except (OSError, ValueError):
                    continue
            if content is None:
                content = render_html(scan_storage(root))
            info = dict(metadata(content), source_host=config.source_host, day=today)
            content = embed_metadata(content, info)
            content = content.replace('<h1>Project Storage Report</h1>',
                                      '<h1>Project Storage Report</h1><p>Source: ' + html.escape(config.source_host) + '</p>', 1)
            STORAGE_REPORTS.publish_bytes(target, content.encode('utf-8'))
            return 'published'
    except portalocker.LockException:
        return 'publication in progress'


def publish_daily_safe(root, updated_at, *, force=False, report=None, quiet=False):
    from src.proj import Logger
    try:
        result = publish_daily(root, updated_at, force=force, report=report)
        if not quiet:
            Logger.stdout(f'Storage insights: {result}')
    except Exception as exc:
        Logger.error(f'Storage insights publication failed: {exc}')


class ReportCatalog:
    """Cache metadata and HTML by local replacement identity, retaining the last good report."""
    def __init__(self, shared_root):
        self.root = STORAGE_REPORTS.root(shared_root)
        self.entries = {}
        self.lock = Lock()

    def refresh(self):
        with self.lock:
            return self._refresh()

    def _refresh(self):
        found = set()
        for path in self.root.glob('*/latest.html'):
            identity = path.parent.name
            if identity.startswith('.') or not identity:
                continue
            found.add(identity)
            try:
                stat = path.stat()
                revision = f'{stat.st_ino}-{stat.st_mtime_ns}-{stat.st_size}'
                if self.entries.get(identity, {}).get('revision') == revision:
                    continue
                content = path.read_text(encoding='utf-8')
                info = metadata(content)
                if not isinstance(info.get('source_host'), str) or component(info['source_host']) != identity:
                    continue
                self.entries[identity] = dict(info, id=identity, revision=revision, content=content)
            except (OSError, ValueError):
                continue
        for identity in set(self.entries) - found:
            del self.entries[identity]
        return [{name: value for name, value in report.items() if name != 'content'}
                for report in self.entries.values()]
