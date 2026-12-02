"""Session-local range cache independent of transport file compaction."""
from __future__ import annotations

import codecs
import json
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from zipfile import BadZipFile, ZipFile

from .remote import CHUNK_BYTES, task_key

if TYPE_CHECKING:
    from .output import OutputStyle

__all__ = ['RemoteCache']


class _Segment(TypedDict):
    generation: int
    start: int
    end: int
    file: str


def volume_segments(task):
    if task.get('segments') is not None:
        return task['segments']
    return [_Segment(generation=history['generation'], start=offset,
                     end=min(offset + CHUNK_BYTES, history['offset']),
                     file=f"{history['generation']}-{offset // CHUNK_BYTES:08d}.bin")
            for history in [*task.get('previous', ()), task]
            for offset in range(0, history['offset'], CHUNK_BYTES)]


class RemoteCache:
    def __init__(self, max_bytes=64 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.ranges = OrderedDict()
        self.total = 0
        self.documents = {}
        self.rendered = OrderedDict()

    def document(self, path, *, member=None):
        try:
            stat = path.stat()
            token = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            previous = self.documents.get(str(path))
            if previous is None or previous[0] != token:
                if member is None:
                    value = json.loads(path.read_text())
                else:
                    with ZipFile(path) as archive:
                        value = json.loads(archive.read(member))
                if not isinstance(value, dict):
                    raise ValueError('Invalid remote monitor document')
                self.documents[str(path)] = (token, value)
            return self.documents[str(path)][1]
        except (OSError, ValueError, BadZipFile, KeyError):
            previous = self.documents.get(str(path))
            return previous[1] if previous else None

    def _trim(self):
        while self.total > self.max_bytes and (self.rendered or self.ranges):
            if self.rendered:
                _, text = self.rendered.popitem(last=False)
                self.total -= len(text.encode('utf-8'))
            else:
                _, data = self.ranges.popitem(last=False)
                self.total -= len(data)

    def render(self, root, task, start, end, style: OutputStyle = 'text', *, compact=False):
        identity = (str(root), task['task_id'], task['generation'], start, end, style, compact)
        if identity in self.rendered:
            self.rendered.move_to_end(identity)
            return self.rendered[identity]
        text = self.text(root, task, start, end)
        if text is None:
            return None
        from .output import format_live_output, sanitize_inline_html

        text = format_live_output(text, style) if compact else sanitize_inline_html(text, style)
        self.rendered[identity] = text
        self.total += len(text.encode('utf-8'))
        self._trim()
        return text

    def clear_task(self, root, task_id):
        prefix = (str(root), task_id)
        for identity in list(self.ranges):
            if identity[:2] == prefix:
                self.total -= len(self.ranges.pop(identity))
        for identity in list(self.rendered):
            if identity[:2] == prefix:
                self.total -= len(self.rendered.pop(identity).encode('utf-8'))
        document = root if root.suffix == '.zip' else root / 'tasks' / task_key(task_id) / 'manifest.json'
        self.documents.pop(str(document), None)

    def prune(self, root, task_ids):
        for identity in list(self.ranges):
            if identity[0] == str(root) and identity[1] not in task_ids:
                self.total -= len(self.ranges.pop(identity))
        for identity in list(self.rendered):
            if identity[0] == str(root) and identity[1] not in task_ids:
                self.total -= len(self.rendered.pop(identity).encode('utf-8'))
        live = {task_key(task_id) for task_id in task_ids}
        for name in list(self.documents):
            path = Path(name)
            if path.parent.parent == root / 'tasks' and path.parent.name not in live:
                del self.documents[name]

    def read(self, root, task, start, end):
        with ExitStack() as resources:
            return self._read(root, task, start, end, resources)

    def _read(self, root, task, start, end, resources):
        identity = (str(root), task['task_id'], task['generation'])
        position = start
        parts = []
        segments = volume_segments(task)
        archive = None
        while position < end:
            cached = next((key for key in self.ranges if key[:3] == identity and key[3] <= position < key[4]), None)
            if cached is not None:
                data = self.ranges[cached]
                stop = min(end, cached[4])
                parts.append(data[position - cached[3]:stop - cached[3]])
                self.ranges.move_to_end(cached)
            else:
                segment = next((s for s in segments if s['generation'] == task['generation'] and s['start'] <= position < s['end']), None)
                if segment is None:
                    return None
                stop = min(end, segment['end'])
                starts = [key[3] for key in self.ranges if key[:3] == identity and position < key[3] < stop]
                if starts:
                    stop = min(starts)
                filename = segment['file']
                if Path(filename).name != filename:
                    raise ValueError('Invalid remote log filename')
                try:
                    if root.suffix == '.zip':
                        if archive is None:
                            archive = resources.enter_context(ZipFile(root))
                        source = archive.open(filename)
                    else:
                        source = (root / 'tasks' / task_key(task['task_id']) / filename).open('rb')
                    with source as stream:
                        stream.seek(position - segment['start'])
                        data = stream.read(stop - position)
                except (OSError, BadZipFile, KeyError):
                    return None
                if len(data) != stop - position:
                    return None
                cache_key = (*identity, position, stop)
                self.ranges[cache_key] = data
                self.total += len(data)
                self._trim()
                parts.append(data)
            position = stop
        return b''.join(parts)

    def text(self, root, task, start, end):
        prefix = max(0, start - 3)
        raw = self.read(root, task, prefix, end)
        if raw is None:
            # A neighboring segment may still be syncing. The requested bytes can
            # already be displayed, minus any orphaned UTF-8 continuation bytes.
            raw = self.read(root, task, start, end)
            if raw is None:
                return None
            leading = 0
            while leading < min(3, len(raw)) and raw[leading] & 0xc0 == 0x80:
                leading += 1
            return codecs.getincrementaldecoder('utf-8')(errors='replace').decode(raw[leading:], final=False)
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        decoder.decode(raw[:start - prefix], final=False)
        return decoder.decode(raw[start - prefix:], final=False)
