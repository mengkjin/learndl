"""Read and age bounded server summaries arriving through the runtime share."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, TypedDict

from src.ops.scheduling.host_status import FILENAME, HostStatus, host_directory, read_host_status

__all__ = ['VisibleSummary', 'summary']

_FRESH_SECONDS = 60
_STALE_SECONDS = 180
_MAX_HOSTS = 128
_lock = Lock()


class VisibleSummary(TypedDict):
    freshness: Literal['current', 'waiting', 'stale']
    received_at: float
    status: HostStatus


@dataclass
class _Cached:
    signature: tuple[int, int, int, int]
    document: HostStatus | None
    received_at: float


_cache: OrderedDict[tuple[Path, str], _Cached] = OrderedDict()


def summary(shared: Path, host: str, *, now: float, guest: bool) -> VisibleSummary | None:
    """Keep the latest valid observation while a replacement is old or unreadable."""
    path = host_directory(shared, host) / FILENAME
    key = (path, host)
    with _lock:
        cached = _cache.get(key)
        try:
            info = path.stat(follow_symlinks=False)
        except OSError:
            if cached is None:
                return None
            signature = cached.signature
        else:
            signature = info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size
        if cached is None or cached.signature != signature:
            observation = read_host_status(path, host=host, now=now)
            last = cached.document if cached else None
            if observation is not None and (last is None or
                    (observation['generation'] >= last['generation'] and
                     (observation['generation'], observation['sampled_at']) > (last['generation'], last['sampled_at']))):
                cached = _Cached(signature, observation, now)
            elif cached is not None:
                cached.signature = signature
            else:
                cached = _Cached(signature, None, now)
            _cache[key] = cached
        _cache.move_to_end(key)
        if len(_cache) > _MAX_HOSTS:
            _cache.popitem(last=False)
        if cached.document is None:
            return None
        received_at = cached.received_at
        status = cached.document
    age = now - status['sampled_at']
    freshness: Literal['current', 'waiting', 'stale'] = 'stale' if age > _STALE_SECONDS or age < -10 else 'waiting' if age > _FRESH_SECONDS else 'current'
    if guest:
        status = status.copy()
        status['installation'] = {key: status['installation'].get(key) for key in ('state', 'checked_at')}
        status['rollback'] = {**status['rollback'], 'request_id': None}
    return {'freshness': freshness, 'received_at': received_at, 'status': status}
