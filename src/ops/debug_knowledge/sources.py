"""Read only public messages in top-level Learndl Codex conversation history."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, UTC
import json
from pathlib import Path
import re
from typing import cast

from src.ops.tasks.readonly_sqlite import read_rows

from .screening import scrub

__all__ = ['CodexHistory', 'Thread', 'Turn', 'stable_id']

_ID = re.compile(r'^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$', re.I)
_DONE = frozenset({'task_complete', 'turn_complete'})
_STARTED = frozenset({'task_started', 'turn_started'})
_IMAGE = frozenset({'image', 'localImage', 'input_image'})


@dataclass(frozen=True)
class Thread:
    id: str
    date: str
    state_revision: int = 0
    projection_revision: tuple[object, ...] = ()
    rollout: Path | None = None
    rollout_revision: tuple[int, int] | None = None
    archived: bool = False

    @property
    def revision(self) -> list[object]:
        return [self.state_revision, *self.projection_revision, *(self.rollout_revision or ())]


@dataclass
class Turn:
    id: str
    date: str
    users: list[str] = field(default_factory=list)
    image: bool = False
    first_reply: str = ''
    final_reply: str = ''

    def add_user(self, content: object) -> None:
        if not isinstance(content, list):
            return
        blocks: list[str] = []
        for block in cast(list[object], content):
            values = _object(block)
            kind = _text(values.get('type'))
            if kind in _IMAGE:
                self.image = True
            if kind in ('text', 'input_text'):
                text = scrub(_text(values.get('text')))
                if text:
                    blocks.append(text)
        message = '\n'.join(blocks)
        if message and message not in self.users:
            self.users.append(message)

    def add_reply(self, text: str, *, final: bool) -> None:
        text = scrub(text)
        if text and not self.first_reply:
            self.first_reply = text
        if text and final:
            self.final_reply = text


def _object(obj: object) -> dict[str, object]:
    return cast(dict[str, object], obj) if isinstance(obj, dict) else {}


def _text(value: object) -> str:
    return value if isinstance(value, str) else ''


def _date(value: object) -> str:
    try:
        if isinstance(value, (int, float)) and value > 0:
            return datetime.fromtimestamp(value / 1000 if value > 10**11 else value, UTC).date().isoformat()
        if isinstance(value, str):
            return datetime.fromisoformat(value.removesuffix('Z')).date().isoformat()
    except (ValueError, OSError, OverflowError):
        pass
    return ''


def _json(line: str | bytes) -> dict[str, object]:
    try:
        return _object(json.loads(line))
    except (ValueError, UnicodeError):
        return {}


def _chunks(keys: list[str]) -> Iterable[list[str]]:
    for start in range(0, len(keys), 450):
        yield keys[start:start + 450]


def stable_id(thread_id: str, turn_id: str) -> str:
    """Give a conversation round a short stable local identifier."""
    from hashlib import blake2b

    return blake2b(f'{thread_id}/{turn_id}'.encode(), digest_size=8).hexdigest()


class CodexHistory:
    """Discover eligible conversations across Codex's projections and local rollouts."""

    def __init__(self, home: Path, project: Path) -> None:
        self.home = home
        self.project = project
        self.state = home / 'state_5.sqlite'
        self.projection = home / 'thread_history_1.sqlite'

    def _project_scope(self) -> tuple[str, str]:
        historical = self.home / 'worktrees' / 'learndl-architecture' / self.project.name
        return str(self.project), str(historical)

    def _state_rows(self) -> tuple[list[tuple[str, str, int, str, bool]], set[str], int]:
        paths = self._project_scope()
        children = {str(row[0]) for row in read_rows(
            self.state, 'SELECT child_thread_id FROM thread_spawn_edges', strict=True,
        )}
        scoped = read_rows(
            self.state,
            '''SELECT id, rollout_path, updated_at, created_at, source, archived
               FROM threads WHERE cwd IN (?, ?)''', paths, strict=True,
        )
        selected: list[tuple[str, str, int, str, bool]] = []
        for thread_id, path, updated, created, source, archived in scoped:
            if 'subagent' in str(source).casefold():
                children.add(str(thread_id))
            if str(thread_id) not in children and _ID.fullmatch(str(thread_id)):
                selected.append((str(thread_id), str(path), int(updated), _date(created), bool(archived)))
        return selected, children, len(scoped) - len(selected)

    def discover(self) -> tuple[list[Thread], dict[str, int]]:
        """Enumerate using state metadata, reading only headers for unindexed rollouts."""
        scoped, children, excluded = self._state_rows()
        known_ids = {item[0] for item in scoped}
        stats = {
            'state_threads': len(scoped), 'excluded_state_threads': excluded,
            'rollout_files': 0, 'orphan_project_rollouts': 0, 'rollout_headers_checked': 0,
        }
        rollout_index: dict[str, tuple[Path, tuple[int, int], bool]] = {}
        orphan_dates: dict[str, str] = {}
        for directory in ('sessions', 'archived_sessions'):
            base = self.home / directory
            for file in sorted(base.rglob('rollout-*.jsonl')):
                stats['rollout_files'] += 1
                thread_id = file.stem[-36:]
                if not _ID.fullmatch(thread_id) or thread_id in children or file.is_symlink():
                    continue
                try:
                    stat = file.stat()
                    if thread_id not in known_ids:
                        stats['rollout_headers_checked'] += 1
                        with file.open('rb') as stream:
                            header = _json(stream.readline(512 * 1024))
                        payload = _object(header.get('payload'))
                        if (
                            header.get('type') != 'session_meta'
                            or payload.get('id') != thread_id
                            or payload.get('cwd') not in self._project_scope()
                            or 'subagent' in str(payload.get('source', '')).casefold()
                        ):
                            continue
                        orphan_dates[thread_id] = _date(payload.get('timestamp') or header.get('timestamp'))
                except FileNotFoundError:
                    continue
                revision = (stat.st_size, stat.st_mtime_ns)
                cached = rollout_index.get(thread_id)
                if cached is None or revision[1] > cached[1][1]:
                    rollout_index[thread_id] = file, revision, directory == 'archived_sessions'
        stats['orphan_project_rollouts'] = len(orphan_dates)
        profiles = {key: (updated, date, archived) for key, _, updated, date, archived in scoped}
        profiles.update({key: (0, date, False) for key, date in orphan_dates.items()})
        revisions: dict[str, tuple[object, ...]] = {}
        for part in _chunks(sorted(profiles)):
            marks = ','.join('?' for _ in part)
            rows = read_rows(
                self.projection,
                f'''SELECT thread_id, next_rollout_byte_offset, next_rollout_ordinal,
                           items_revision, items_revision_byte_offset
                    FROM thread_history_projection_state WHERE thread_id IN ({marks})''',
                part, strict=True,
            )
            revisions.update({str(row[0]): tuple(row[1:]) for row in rows})
        threads: list[Thread] = []
        for key, (updated, date, archived) in profiles.items():
            file, revision, file_archived = rollout_index.get(key, (None, None, False))
            threads.append(
                Thread(key, date, updated, revisions.get(key, ()), file, revision, archived or file_archived)
            )
        stats['eligible_threads'] = len(threads)
        stats['projected_threads'] = len(revisions)
        stats['eligible_rollouts'] = len(rollout_index)
        stats['archived_threads'] = sum(thread.archived for thread in threads)
        return sorted(threads, key=lambda thread: (thread.date, thread.id)), stats

    def _projected_turns(self, thread: Thread) -> dict[str, Turn]:
        rows = read_rows(
            self.projection,
            '''SELECT i.turn_id, i.item_type,
                      CASE WHEN i.item_type = 'userMessage' THEN (
                          SELECT json_group_array(json_object(
                              'type', json_extract(value, '$.type'),
                              'text', CASE WHEN json_extract(value, '$.type') = 'text'
                                           THEN json_extract(value, '$.text') END
                          )) FROM json_each(json_extract(i.item_json, '$.content'))
                      ) END,
                      CASE WHEN i.item_type = 'agentMessage'
                           THEN json_extract(i.item_json, '$.text') END,
                      CAST(i.item_id = t.final_agent_item_id OR
                           json_extract(i.item_json, '$.phase') = 'final_answer' AS INTEGER),
                      COALESCE(t.started_at, i.created_at_ms)
               FROM thread_items i LEFT JOIN thread_turns t
               ON i.thread_id = t.thread_id AND i.turn_id = t.turn_id
               WHERE i.thread_id = ? AND i.item_type IN ('userMessage', 'agentMessage')
               ORDER BY i.rollout_ordinal''',
            (thread.id,), strict=True,
        )
        turns: dict[str, Turn] = {}
        for turn_id, kind, content, reply, final, started in rows:
            key = str(turn_id)
            turn = turns.setdefault(key, Turn(key, _date(started) or thread.date))
            if kind == 'userMessage':
                try:
                    turn.add_user(json.loads(str(content)))
                except ValueError:
                    continue
            elif isinstance(reply, str):
                turn.add_reply(reply, final=bool(final))
        return turns

    def turns(self, thread: Thread) -> list[Turn]:
        """Use projected public rounds and fill missing fields from local JSONL."""
        turns = self._projected_turns(thread)
        if thread.rollout is None:
            return list(turns.values())
        fallback_turns = _rollout_turns(thread.rollout, thread.date)
        matching_users = {
            (tuple(turn.users), turn.image): turn
            for turn in turns.values() if turn.users
        }
        for key, fallback in fallback_turns.items():
            projected = turns.get(key)
            if projected is None and not _ID.fullmatch(key):
                projected = matching_users.get((tuple(fallback.users), fallback.image))
            if projected is None:
                turns[key] = fallback
                continue
            if not projected.users:
                projected.users = fallback.users
            projected.image |= fallback.image
            if not projected.first_reply:
                projected.first_reply = fallback.first_reply
            if not projected.final_reply:
                projected.final_reply = fallback.final_reply
        return list(turns.values())


def _message_text(content: object) -> str:
    if not isinstance(content, list):
        return ''
    return '\n'.join(
        _text(block.get('text')) for block in map(_object, cast(list[object], content))
        if block.get('type') in ('output_text', 'text')
    )


def _rollout_turns(file: Path, fallback_date: str) -> dict[str, Turn]:
    turns: dict[str, Turn] = {}
    active: Turn | None = None
    with file.open('rb') as stream:
        for line, raw in enumerate(stream, 1):
            record = _json(raw)
            payload = _object(record.get('payload'))
            record_type = record.get('type')
            kind = _text(payload.get('type'))
            date = _date(record.get('timestamp')) or fallback_date
            key = _text(payload.get('turn_id'))
            if record_type == 'event_msg' and kind in _STARTED:
                key = key or f'line-{line}'
                active = turns.setdefault(key, Turn(key, date))
                continue
            if record_type == 'turn_context' and key and active is not None and active.id.startswith('line-'):
                del turns[active.id]
                active.id = key
                turns[key] = active
                continue
            if record_type == 'event_msg' and kind == 'item_completed':
                item = _object(payload.get('item'))
                item_kind = item.get('type')
                if item_kind not in ('userMessage', 'agentMessage'):
                    continue
                if key:
                    active = turns.setdefault(key, Turn(key, date))
                if active is None:
                    continue
                if item_kind == 'userMessage':
                    active.add_user(item.get('content'))
                else:
                    active.add_reply(_text(item.get('text')), final=item.get('phase') == 'final_answer')
            elif record_type == 'response_item' and kind == 'message':
                role = payload.get('role')
                if role == 'user':
                    if active is None:
                        key = f'line-{line}'
                        active = turns.setdefault(key, Turn(key, date))
                    active.add_user(payload.get('content'))
                elif role == 'assistant' and active is not None:
                    phase = payload.get('phase')
                    if phase in (None, 'commentary', 'final_answer'):
                        active.add_reply(_message_text(payload.get('content')), final=phase != 'commentary')
            elif record_type == 'event_msg' and kind == 'user_message':
                if active is None:
                    key = f'line-{line}'
                    active = turns.setdefault(key, Turn(key, date))
                active.add_user([{'type': 'text', 'text': payload.get('message')}])
                active.image |= bool(payload.get('images') or payload.get('local_images'))
            elif record_type == 'event_msg' and kind in _DONE:
                turn = turns.get(key) if key else active
                if turn is not None and not turn.final_reply:
                    turn.add_reply(_text(payload.get('last_agent_message')), final=True)
                active = None
    return turns
