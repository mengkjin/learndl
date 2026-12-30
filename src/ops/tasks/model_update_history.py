"""Match local runs, archived tasks and retained mail to non-production model updates."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal, TypeAlias, TypedDict

from src.ops.artifact_exchange.core import received_batches
from src.shared.artifact_config import Config
from src.shared.file_ops import atomic_json
from src.shared.model_update_activity import MODEL_UPDATE, MODEL_UPDATE_COMMAND, is_model_update

from .readonly_sqlite import read_connection
from .remote_archive import TaskArchive

__all__ = ['TaskIndex', 'HistorySummary', 'task_index', 'mail_classification', 'publisher_mail', 'review_history']

TaskIndex: TypeAlias = dict[tuple[str, str], str]


class HistorySummary(TypedDict):
    mode: Literal['apply', 'preview']
    tasks: int
    task_conflicts: int
    mail: dict[str, int]


_EVENT = re.compile(r'watchdog-event:([0-9a-f]{32}):(started|finished)')
_PREFIX = 'managed:scheduler:'
_INDEX = 'model_update_history.json'
_PHASES = {'complete': 'success', 'error': 'error', 'killed': 'error', 'failed': 'error',
           'paused': 'paused', 'skipped': 'skipped', 'cancelled': 'cancelled'}


def _read(path):
    return json.loads(path.read_text())


def _tasks(config: Config, runtime_dir: Path | None):
    if runtime_dir is not None:
        path = runtime_dir / 'scheduling/runs.sqlite'
        if path.is_file():
            with read_connection(path, timeout=5) as db:
                for (raw,) in db.execute("SELECT data FROM runs WHERE json_extract(data, '$.owner')='idle_worklist'"):
                    run = json.loads(raw)
                    if is_model_update(run):
                        yield config.source_host, _PREFIX + run['id'], run['phase']
    for item in TaskArchive(config).entries():
        row = item.task
        if row.get('cmd') == MODEL_UPDATE_COMMAND:
            yield item.host, row['task_id'], row.get('phase') or row['status']
    for path in (config.shared_root / 'runtime').glob('*/index.json'):
        try:
            packet = _read(path)
        except (OSError, ValueError):
            continue
        for row in packet.get('tasks', []):
            if row.get('cmd') == MODEL_UPDATE_COMMAND:
                yield packet['host'], row['task_id'], row.get('phase') or row['status']


def task_index(config: Config, runtime_dir: Path | None = None) -> TaskIndex:
    """Use verified current sources and retain prior matches across archive expiry."""
    target = config.state / _INDEX
    try:
        saved = _read(target)
    except FileNotFoundError:
        saved = []
    result = {(host, task): status for host, task, status in saved}
    observed: dict[tuple[str, str], set[str]] = {}
    for host, task, phase in _tasks(config, runtime_dir):
        if task.startswith(_PREFIX):
            observed.setdefault((host, task), set()).add(_PHASES.get(phase, 'unknown'))
    for key, states in observed.items():
        terminal = states - {'unknown'}
        if len(terminal) > 1:
            result[key] = 'conflict'
        elif terminal:
            result[key] = next(iter(terminal))
        else:
            result.setdefault(key, 'unknown')
    return result


def mail_classification(host: str, metadata: dict, tasks: TaskIndex) -> dict[str, str]:
    if metadata.get('task') == MODEL_UPDATE:
        return {'mail_type': MODEL_UPDATE, 'status': metadata.get('status', 'unknown')}
    if metadata.get('host') not in (None, host):
        return {}
    match = _EVENT.fullmatch(metadata.get('notification_id') or '')
    if not match:
        return {}
    run_id, event = match.groups()
    status = tasks.get((host, _PREFIX + run_id))
    if status is None or status == 'conflict':
        return {}
    return {'mail_type': MODEL_UPDATE, 'status': 'started' if event == 'started' else status}


def publisher_mail(outbox: Path):
    """Read original copies retained by the SMTP publisher, for display only."""
    for folder in (outbox / '.notifications').glob('*'):
        try:
            meta = _read(folder / 'notification.json')
            if folder.name != sha256(meta['notification_id'].encode()).hexdigest():
                continue
            source = folder / 'message.eml'
            if not source.is_file() or source.is_symlink():
                continue
            smtp = folder / 'smtp.json'
            if smtp.is_file():
                meta['smtp_status'] = _read(smtp)['status']
            yield folder, meta, source
        except (OSError, ValueError, KeyError, TypeError):
            continue


def review_history(config: Config, runtime_dir: Path, outbox: Path, *, apply: bool = False) -> HistorySummary:
    """Count unique notifications and optionally persist only the derived task index."""
    tasks = task_index(config, runtime_dir)
    counts: Counter[str] = Counter()
    seen = set()

    def count(host, meta):
        key = host, meta.get('notification_id')
        if not key[1] or key in seen:
            return
        seen.add(key)
        if mail_classification(host, meta, tasks):
            counts['matched'] += 1
        elif match := _EVENT.fullmatch(str(key[1])):
            state = tasks.get((host, _PREFIX + match[1]))
            if state == 'conflict':
                counts['conflict'] += 1
            elif state is None:
                counts['unverified_watchdog_events'] += 1

    for folder, manifest in received_batches(config, 'mail_archive'):
        path = folder / 'mail/mail.json'
        if path.is_file():
            count(manifest['host'], _read(path))
    if config.role == 'publisher':
        for _, meta, _ in publisher_mail(outbox):
            count(config.source_host, meta)
    if apply:
        path = config.state / _INDEX
        records = [[host, task, status] for (host, task), status in sorted(tasks.items())]
        if not path.exists() or records != _read(path):
            atomic_json(path, records)
    return {
        'mode': 'apply' if apply else 'preview',
        'tasks': sum(value != 'conflict' for value in tasks.values()),
        'task_conflicts': sum(value == 'conflict' for value in tasks.values()),
        'mail': dict(counts),
    }
