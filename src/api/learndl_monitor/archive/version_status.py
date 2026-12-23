"""Serve read-only project versions from the local checkout and synced snapshots."""
from __future__ import annotations

import math
from pathlib import Path
import socket
import time
from typing import NotRequired, TypedDict

from src.api.task_monitor.patch_progress import FILENAME, project_snapshot
from src.api.task_monitor.remote_transport import task_key
from src.ops.artifact_exchange.core import Config
from src.ops.artifact_exchange.share import RUNTIME_STATE
from .host_summary import VisibleSummary, summary

__all__ = ['HostVersion', 'project_status']


class HostVersion(TypedDict):
    host: str
    local: bool
    stale: bool
    version: dict[str, object]
    summary: NotRequired[VisibleSummary]


def _visible_fields(data: dict, guest: bool) -> dict[str, object]:
    fields = ('status', 'applied', 'target', 'full_version', 'remaining', 'sampled_at', 'patch', 'script',
              'attempt', 'started', 'finished', 'last_applied_patch', 'last_patch_at')
    result = {key: data[key] for key in fields if key in data and
              (data[key] is None or type(data[key]) in (str, int)
               or type(data[key]) is float and math.isfinite(data[key]))}
    if isinstance(data.get('error'), str) and not guest:
        result['error'] = data['error']
    git = data.get('git')
    if isinstance(git, dict):
        result['git'] = {
            **{key: git[key] for key in ('revision', 'branch', 'summary') if isinstance(git.get(key), str)},
            **{key: git[key] for key in ('commit_at', 'checkout_at') if type(git.get(key)) is int},
        }
    pending = _visible_patches(data.get('pending_patches'))
    if pending is not None:
        result['pending_patches'] = pending
    upstream = data.get('upstream')
    if isinstance(upstream, dict):
        details: dict[str, object] = {
            key: upstream[key] for key in ('status', 'version', 'full_version', 'revision', 'applied')
            if isinstance(upstream.get(key), str)
        }
        for key in ('sampled_at', 'checked_at'):
            value = upstream.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                details[key] = value
        patches = _visible_patches(upstream.get('pending_patches'))
        if patches is not None:
            details['pending_patches'] = patches
        result['upstream'] = details
    return result


def _visible_patches(pending):
    if isinstance(pending, list):
        return [
            {'id': row['id'], 'script': row['script']} for row in pending if isinstance(row, dict)
            and isinstance(row.get('id'), str) and isinstance(row.get('script'), str)
        ]
    return None


def project_status(root: Path, runtime: Path, *, guest: bool = False, local_server: bool = False) -> list[HostVersion]:
    """Return host snapshots with stale remote data explicitly identified."""
    try:
        config = Config.load()
    except (OSError, ValueError, TypeError, KeyError):
        config = None
    local_host = config.source_host if config else socket.gethostname()
    local = project_snapshot(root, runtime)
    rows: list[HostVersion] = [{'host': local_host, 'local': True, 'stale': False,
                               'version': _visible_fields(dict(local), guest)}]
    now = time.time()
    if local_server and config is not None and config.enabled and config.role == 'publisher':
        if observation := summary(config.shared_root, local_host, now=now, guest=guest):
            rows[0]['summary'] = observation
    if local_server or config is None:
        return rows
    for path in sorted(RUNTIME_STATE.root(config.shared_root).glob('*/' + FILENAME)):
        if path.parent.name == task_key(local_host):
            continue
        try:
            data = RUNTIME_STATE.document(path)
        except OSError:
            continue
        if data is None or not isinstance(host := data.get('host'), str) or not host or host == local_host:
            continue
        sampled = data.get('sampled_at')
        stale = not isinstance(sampled, (int, float)) or not math.isfinite(sampled) or now - sampled > 60
        if path.parent.name != task_key(host):
            continue
        row: HostVersion = {'host': host, 'local': False, 'stale': stale, 'version': _visible_fields(data, guest)}
        if observation := summary(config.shared_root, host, now=now, guest=guest):
            row['summary'] = observation
        rows.append(row)
    return rows
