"""Apply deletion receipts and migrate old model copies under the receiver lock."""
from __future__ import annotations

from contextlib import ExitStack
import shutil

import portalocker

from src.automation.artifact_exchange.core import locked
from src.automation.artifact_exchange.model_builds import archived_builds, deletion_record
from src.shared.file_ops import atomic_json, fsync_dir, real_tree
from .operations import _ensure_idle, manage, MOVE_JOURNAL

__all__ = ['delete_received', 'migrate_copies']


def delete_received(config, request, context=None):
    host, fingerprint = request['host'], request['fingerprint']
    marker = deletion_record(config, host, fingerprint)
    root = real_tree(config.results / 'external/models')
    staged = root / ('.purge-' + request['id'])
    with ExitStack() as locks:
        locks.enter_context(locked(config, 'receive'))
        if context:
            locks.enter_context(portalocker.Lock(str(context.state / 'operations.lock'), timeout=0))
            if context.instance_lock:
                locks.enter_context(portalocker.Lock(str(context.instance_lock), timeout=0))
            if (context.state / MOVE_JOURNAL).exists() or (context.state / 'undo_move.json').exists():
                raise BlockingIOError('Pending model move')
        paths = []
        for folder, index in archived_builds(config, pending=True):
            if index['host'] != host or index['build'].get('fingerprint') != fingerprint:
                continue
            if folder.name != request['build']:
                raise ValueError('Local build identity changed')
            if context:
                _ensure_idle(context, folder)
            paths.append(real_tree(folder))
        atomic_json(marker, dict(host=host, build=request['build'], fingerprint=fingerprint, id=request['id']))
        if real_tree(staged).exists():
            shutil.rmtree(staged)
        for path in paths:
            path.rename(staged)
            fsync_dir(path.parent)
            fsync_dir(root)
            shutil.rmtree(staged)
            fsync_dir(root)


def migrate_copies(context):
    """Hide before moving so an interrupted migration never exposes an old build."""
    from .inventory import inventory

    # After the final rename the archive can be empty while its receipts still point there.
    if (context.state / MOVE_JOURNAL).is_file():
        if not manage(context, 'recover', [], apply=True, entry='migration'):
            return
    root = context.config.results / 'external/models/archive'
    if not next(root.glob('*/*/build*/build.json'), None):
        return
    rows = [row for row in inventory(context).values() if row['external'] and row['archived']]
    for row in rows:
        if not row['hidden']:
            hidden, = manage(context, 'hide', [{'id': row['id']}], apply=True, entry='migration')
            if not hidden['ok']:
                continue
        plan, = manage(context, 'restore_archive', [{'id': row['id']}], entry='migration')
        if plan['ok']:
            manage(context, 'restore_archive', [plan], apply=True, entry='migration')
