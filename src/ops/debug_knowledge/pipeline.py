"""Maintain an incremental, machine-local index of eligible troubleshooting rounds."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from typing import cast

from src.proj.env.path import PATH

from .screening import is_daily_answer, screen_turn
from .sources import CodexHistory, Thread, stable_id

__all__ = [
    'KnowledgeStore', 'batches', 'candidate_revision', 'ingest', 'inventory', 'objects', 'read_jsonl', 'screen', 'write_jsonl',
]

_REVISION = 4


def objects(value: object) -> list[dict[str, object]]:
    """Read a list of JSON records."""
    if not isinstance(value, list):
        return []
    return [cast(dict[str, object], item) for item in cast(list[object], value) if isinstance(item, dict)]


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Load a local JSON Lines file, rejecting a malformed record."""
    if not path.is_file():
        return []
    records: list[dict[str, object]] = []
    with path.open(encoding='utf-8') as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                obj: object = json.loads(text)
                if not isinstance(obj, dict):
                    raise ValueError('expected an object')
            except ValueError as error:
                raise ValueError(f'{path.name} line {line}: {error}') from None
            records.append(cast(dict[str, object], obj))
    return records


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    value: object = json.loads(path.read_text(encoding='utf-8'))
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _write_lines(path: Path, rows: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Iterable[object]) -> None:
    """Replace a machine-local JSON Lines file atomically."""
    _write_lines(path, rows)


class KnowledgeStore:
    """Machine-private files and read-only upstream source."""

    def __init__(self, root: Path, history: CodexHistory) -> None:
        self.root = root
        self.history = history
        self.cache = root / 'thread_cache'

    @classmethod
    def local(cls) -> KnowledgeStore:
        """Resolve the current machine's cache and the user's Codex source."""
        return cls(PATH.lc_machine / 'debug_knowledge', CodexHistory(Path.home() / '.codex', PATH.main))

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Serialize updates to indexes, batches and cursors."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = self.root / '.lock'
        lock_path.touch(mode=0o600, exist_ok=True)
        with lock_path.open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def write_receipt(self, name: str, receipt: dict[str, object] | dict[str, int]) -> None:
        """Replace a machine-private operation receipt."""
        _write_lines(self.root / f'{name}.json', [receipt])


def inventory(store: KnowledgeStore) -> dict[str, int]:
    """Count eligible conversation sources and the availability of optional import media."""
    with store.writing():
        _, counts = store.history.discover()
        counts['chatgpt_exports'] = sum(
            path.is_file() and not path.is_symlink()
            for path in (store.root / 'chatgpt_import').glob('*.json')
        )
        store.write_receipt('inventory', counts)
    return counts


def _thread_index(store: KnowledgeStore, thread: Thread) -> tuple[list[dict[str, object]], list[object]]:
    entries: list[dict[str, object]] = []
    candidates: list[object] = []
    for turn in store.history.turns(thread):
        if not (turn.users or turn.image or is_daily_answer(turn.final_reply)):
            continue
        source = f'codex:{thread.id}:{turn.id}'
        key = stable_id(thread.id, turn.id)
        candidate, reason = screen_turn(
            key=key, date=turn.date, user='\n'.join(turn.users), first=turn.first_reply,
            answer=turn.final_reply or turn.first_reply, image=turn.image, source=source,
        )
        entries.append({'id': key, 'date': turn.date, 'source': source, 'image': turn.image, 'reason': reason})
        if candidate is not None:
            candidates.append(candidate)
    return entries, candidates


def ingest(store: KnowledgeStore) -> dict[str, object]:
    """Refresh changed threads, committing each independently for restart safety."""
    with store.writing():
        threads, counts = store.history.discover()
        reused = refreshed = 0
        if not threads:
            raise ValueError('No eligible history found. Retaining the previous index.')
        for thread in threads:
            path = store.cache / f'{thread.id}.json'
            previous = _read_json(path)
            revision = [_REVISION, *thread.revision]
            if previous.get('revision') == revision:
                reused += 1
                continue
            entries, candidates = _thread_index(store, thread)
            _write_lines(path, [{'revision': revision, 'index': entries, 'candidates': candidates}])
            refreshed += 1
        store.write_receipt('ingest', {
            'threads': [thread.id for thread in threads], 'sources': counts, 'refreshed': refreshed, 'reused': reused,
        })
    return {'threads': len(threads), 'refreshed': refreshed, 'reused': reused}


def _int(value: object) -> int:
    return value if isinstance(value, int) else 0


def screen(store: KnowledgeStore) -> dict[str, object]:
    """Publish screened excerpts and an index with no low-signal conversation text."""
    with store.writing():
        receipt = _read_json(store.root / 'ingest.json')
        threads = receipt.get('threads')
        if not isinstance(threads, list):
            raise ValueError('Run ingest before screen')
        index: list[dict[str, object]] = []
        candidates: list[dict[str, object]] = []
        for thread_id in cast(list[object], threads):
            if not isinstance(thread_id, str) or not Path(thread_id).name == thread_id:
                raise ValueError('Invalid thread cache identifier')
            data = _read_json(store.cache / f'{thread_id}.json')
            if 'index' not in data or 'candidates' not in data:
                raise ValueError('Incomplete thread cache. Run ingest before screen.')
            index.extend(objects(data.get('index')))
            candidates.extend(objects(data.get('candidates')))
        candidates.sort(
            key=lambda row: (_int(row.get('score')), str(row.get('date')), str(row.get('id'))), reverse=True,
        )
        write_jsonl(store.root / 'index.jsonl', index)
        write_jsonl(store.root / 'candidates.jsonl', candidates)
        counts: dict[str, object] = {
            'rounds': len(index), 'candidates': len(candidates),
            'screenshots': sum(row.get('image') is True for row in index),
            'screenshot_candidates': sum(row.get('image') is True for row in candidates),
            'reasons': dict(Counter(str(row.get('reason')) for row in index)),
            'categories': dict(Counter(str(row.get('category')) for row in candidates)),
        }
        store.write_receipt('screen', counts)
    return counts


def candidate_revision(row: dict[str, object]) -> str:
    """Identify the exact screened material used for a triage decision."""
    return sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def batches(store: KnowledgeStore, *, size: int = 24, include_reviewed: bool = False) -> dict[str, object]:
    """Only enqueue new or changed excerpts unless explicitly rebuilding all batches."""
    if size < 1:
        raise ValueError('Batch size must be positive')
    with store.writing():
        path = store.root / 'candidates.jsonl'
        if not path.is_file():
            raise ValueError('Run screen before batches')
        candidates = read_jsonl(path)
        previous = {row['id']: row.get('revision') for row in read_jsonl(store.root / 'triage.jsonl')
                    if row.get('decision') in ('matched', 'pending', 'exclude')}
        queue: list[dict[str, object]] = []
        for row in candidates:
            revision = candidate_revision(row)
            if include_reviewed or previous.get(row['id']) != revision:
                queue.append({**row, 'revision': revision})
        directory = store.root / 'batches'
        written: list[str] = []
        for category in ('business', 'operations'):
            selected = [row for row in queue if row.get('category') == category]
            for start in range(0, len(selected), size):
                name = f'{category}-{start // size + 1:03d}.jsonl'
                write_jsonl(directory / name, selected[start:start + size])
                written.append(name)
        for path in directory.glob('*.jsonl'):
            prefix, _, number = path.stem.partition('-')
            if prefix in ('business', 'operations') and number.isdecimal() and path.name not in written:
                path.unlink()
        result: dict[str, object] = {'size': size, 'candidates': len(candidates), 'queued': len(queue), 'files': written}
        store.write_receipt('batches', result)
    return result
