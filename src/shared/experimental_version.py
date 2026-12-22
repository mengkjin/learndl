"""Read the optional cumulative experiment history without changing release semantics."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re

__all__ = ['MANIFEST', 'history', 'display_version', 'local_revision']

MANIFEST = 'src/experimental_revision.json'


def _oid(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', value))


def history(base: str, source: str | None) -> list[dict]:
    """Only absence means revision zero. A published experiment cannot be empty."""
    if source is None:
        return []
    data = json.loads(source)
    if not isinstance(data, dict) or data.get('base_version') != base:
        raise ValueError('Experiment base differs from the formal version')
    entries = data.get('history')
    if (not isinstance(entries, list) or not entries or type(data.get('experimental_revision')) is not int
            or len(entries) != data['experimental_revision']):
        raise ValueError('Invalid experimental revision or incomplete history')
    seen: set[str] = set()
    active: set[str] = set()
    for row in entries:
        if not isinstance(row, dict) or not _oid(row.get('parent')):
            raise ValueError('Missing experiment parent')
        name = row.get('id')
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError('Invalid or repeated experiment ID')
        seen.add(name)
        if 'reverts' in row:
            undo = row['reverts']
            if not isinstance(undo, str) or undo not in active:
                raise ValueError('Unknown or already reverted experiment')
            active.remove(undo)
        else:
            active.add(name)
        changes = row.get('changes')
        if not isinstance(changes, dict) or not changes:
            raise ValueError('Empty experiment')
        for path, blob in changes.items():
            if (not path or PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts
                    or path in {MANIFEST, 'src/__version__.py'} or not _oid(blob)):
                raise ValueError('Invalid experimental file or blob identity')
    return entries


def local_revision(root: Path, base: str) -> int:
    try:
        source = (root / MANIFEST).read_text(encoding='utf-8')
    except FileNotFoundError:
        return 0
    return len(history(base, source))


def display_version(base: str, revision: int) -> str:
    return f'{base}.{revision}' if revision else base
