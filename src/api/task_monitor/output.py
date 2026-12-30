"""Read a page of the bounded output cache for the selected task."""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from src.ops.tasks.output import OutputStore, OutputStyle

__all__ = ['CachedOutputPage', 'OutputCache']


@dataclass(frozen=True)
class CachedOutputPage:
    """One bounded output page loaded from the on-disk cache."""

    content: str
    page: int
    total_pages: int
    record_count: int
    cache_hit: bool


class OutputCache(OutputStore):
    """Read cached output, building a missing page on demand."""

    def load_page(
        self, task_id: str, source: Path, style: OutputStyle, page: int | None = None,
    ) -> CachedOutputPage | None:
        cached_before, _ = self._find_cache(task_id, source, style)
        cache_dir = self.ensure(task_id, source, style)
        if cache_dir is None:
            return None
        try:
            manifest = json.loads((cache_dir / 'manifest.json').read_text(encoding='utf-8'))
            total_pages = int(manifest['chunk_count'])
            if total_pages == 0:
                return CachedOutputPage('', 0, 0, int(manifest['record_count']), cached_before is not None)
            selected_page = total_pages - 1 if page is None else min(max(page, 0), total_pages - 1)
            with gzip.open(cache_dir / f'chunk-{selected_page:06d}.json.gz', 'rt', encoding='utf-8') as cached:
                records: list[str] = json.load(cached)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return None
        separator = '\n' if style == 'text' else ''
        return CachedOutputPage(
            separator.join(records), selected_page, total_pages,
            int(manifest['record_count']), cached_before is not None,
        )
