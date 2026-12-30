"""Cache formatted remote output within the same memory budget as its input bytes."""
from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

from src.ops.tasks.remote_reader import DEFAULT_CACHE_BYTES, RemoteCache

if TYPE_CHECKING:
    from src.ops.tasks.output import OutputStyle

__all__ = ['RemoteOutputCache']


class RemoteOutputCache(RemoteCache):
    def __init__(self, max_bytes=DEFAULT_CACHE_BYTES):
        super().__init__(max_bytes=max_bytes)
        self.rendered = OrderedDict()

    def _trim(self):
        while self.total > self.max_bytes and self.rendered:
            _, text = self.rendered.popitem(last=False)
            self.total -= len(text.encode('utf-8'))
        super()._trim()

    def render(self, root, task, start, end, style: OutputStyle = 'text', *, compact=False):
        identity = (str(root), task['task_id'], task['generation'], start, end, style, compact)
        if identity in self.rendered:
            self.rendered.move_to_end(identity)
            return self.rendered[identity]
        text = self.text(root, task, start, end)
        if text is None:
            return None
        from src.ops.tasks.output import format_live_output, sanitize_inline_html

        text = format_live_output(text, style) if compact else sanitize_inline_html(text, style)
        self.rendered[identity] = text
        self.total += len(text.encode('utf-8'))
        self._trim()
        return text

    def clear_task(self, root, task_id):
        super().clear_task(root, task_id)
        prefix = (str(root), task_id)
        for identity in list(self.rendered):
            if identity[:2] == prefix:
                self.total -= len(self.rendered.pop(identity).encode('utf-8'))

    def prune(self, root, task_ids):
        super().prune(root, task_ids)
        for identity in list(self.rendered):
            if identity[0] == str(root) and identity[1] not in task_ids:
                self.total -= len(self.rendered.pop(identity).encode('utf-8'))
