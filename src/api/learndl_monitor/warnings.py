"""Deferred, read-only warning data shared by Monitor pages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import math
from threading import Lock
import time

__all__ = ['common_warnings', 'warning_response']

_REFRESH_SECONDS = 12
_PATCH_TITLES = {
    'uninitialized': ('尚未建立升级基线', 'Upgrade baseline not initialized'),
    'pending': ('等待升级', 'Upgrade pending'),
    'partial': ('升级尚未完成', 'Upgrade incomplete'),
    'running': ('正在执行补丁', 'Applying patch'),
    'unconfirmed': ('补丁执行状态待核对', 'Awaiting patch reconciliation'),
    'failed': ('补丁执行失败', 'Patch failed'),
    'interrupted': ('补丁执行中断', 'Patch interrupted'),
    'unavailable': ('无法读取补丁状态', 'Patch status unavailable'),
}
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='monitor-warnings')
_lock = Lock()
_pending = None
_last_warnings = None
_next_read = 0.0


def _upgrade(identity, host, progress, *, remote, now):
    phase = progress.get('status') if progress else None
    if not isinstance(phase, str) or phase not in _PATCH_TITLES:
        return None
    sampled = progress.get('sampled_at')
    sampled = sampled if type(sampled) in (int, float) and math.isfinite(sampled) else None
    stale = remote and (sampled is None or now - sampled > 60)
    zh, en = _PATCH_TITLES[phase]
    title = (f'上次同步时{zh}', f'{en} at last sync') if stale else (zh, en)
    fields = [
        (('当前数据版本', 'Current data version'), progress.get('applied')),
        (('目标版本', 'Target version'), progress.get('target')),
        (('待处理补丁数', 'Patches remaining'), progress.get('remaining')),
        (('补丁', 'Patch'), progress.get('patch')),
        (('补丁脚本', 'Patch script'), progress.get('script')),
        (('尝试次数', 'Attempt'), progress.get('attempt')),
        (('原因', 'Reason'), progress.get('error') or None),
    ]
    return {
        'id': f'upgrade:{identity}',
        'level': 'error' if phase in ('failed', 'interrupted', 'unavailable') else 'warning',
        'title': title,
        'source': (host, host) if remote else ('本机', 'Local'),
        'fields': [{'label': label, 'value': value} for label, value in fields
                   if type(value) in (str, int)],
        'sampled_at': sampled,
    }


def _collect(root, runtime, shared_root=None, source_host=None, *, now=None):
    from src.api.task_monitor import patch_progress
    from src.api.task_monitor.remote_transport import task_key

    now = time.time() if now is None else now
    result = []
    local = _upgrade('local', None, patch_progress.snapshot(root, runtime), remote=False, now=now)
    if local:
        result.append(local)
    if shared_root is None:
        return result
    local_directory = task_key(source_host) if source_host else None
    for path in sorted((shared_root / 'runtime').glob('*/' + patch_progress.FILENAME)):
        try:
            progress = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(progress, dict) or not isinstance(host := progress.get('host'), str) or not host:
            continue
        if host == source_host or path.parent.name == local_directory:
            continue
        if warning := _upgrade(path.parent.name, host, progress, remote=True, now=now):
            result.append(warning)
    return result


def _read():
    from src.automation.artifact_exchange.core import Config
    from src.automation.scheduling.config import runtime_dir
    from .services import ROOT

    try:
        config = Config.load()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        from src.proj.log import Logger
        Logger.warning(f'Could not read synced Monitor warning sources: {exc}')
        return _collect(ROOT, runtime_dir().parent)
    return _collect(ROOT, runtime_dir().parent, config.shared_root, config.source_host)


def common_warnings(*, wait=False):
    """Schedule one read per process. Streamlit polls the result without blocking."""
    global _pending, _last_warnings, _next_read
    with _lock:
        if _pending is None and time.monotonic() >= _next_read:
            _pending = _executor.submit(_read)
            _next_read = time.monotonic() + _REFRESH_SECONDS
        future = _pending
        if future is None or (not wait and not future.done()):
            return _last_warnings

    try:
        warnings = future.result(timeout=4 if wait else 0)
    except TimeoutError:
        if not future.done():
            return _last_warnings
        warnings = None
    except Exception as exc:
        from src.proj.log import Logger
        Logger.error(f'Could not read Monitor warnings: {exc}')
        warnings = None

    with _lock:
        if _pending is future:
            if warnings is not None:
                _last_warnings = warnings
            _pending = None
        return _last_warnings


def warning_response():
    warnings = common_warnings(wait=True)
    if warnings is None:
        return {'error': 'Warning data is temporarily unavailable'}, 503
    return {'warnings': warnings}, 200
