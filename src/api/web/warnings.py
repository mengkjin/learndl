"""Deferred, read-only warning data shared by Monitor pages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import math
import subprocess
from threading import Lock
import time

from src.ops.artifact_exchange.share import RUNTIME_STATE
from .warning import MonitorWarning, WarningField, WarningSolution

__all__ = ['installation_status', 'common_warnings', 'warning_response']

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
_UPGRADE = WarningSolution('upgrade', ('升级', 'Upgrade'), 'version_patch')
_RETRY = WarningSolution('retry', ('重试补丁', 'Retry patch'), 'version_patch')
_INSTALLATION = WarningSolution('installation', ('查看安装差异', 'View installation changes'), 'installation_preview')
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='monitor-warnings')
_lock = Lock()
_pending = None
_last_warnings = None
_next_read = 0.0


def _git_warning(root, now):
    """Compare committed revisions against the locally known remote-tracking ref."""
    def git(*args):
        return subprocess.check_output(
            ['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, text=True, timeout=1,
        ).strip()

    try:
        remote_ref = git('rev-parse', '--symbolic-full-name', '@{upstream}')
        if not remote_ref.startswith('refs/remotes/'):
            return None
        head, upstream = git('rev-parse', 'HEAD', remote_ref).splitlines()
        if head == upstream:
            return None
        ahead, behind = map(int, git('rev-list', '--left-right', '--count', f'{head}...{upstream}').split())
    except (OSError, subprocess.SubprocessError, ValueError):
        # A checkout may have no upstream, for example on a detached HEAD.
        return None

    if ahead and behind:
        title = ('Git 本机与远端分支已分叉', 'Local and upstream Git branches have diverged')
    elif behind:
        title = ('Git 本机落后于远端分支', 'Local Git HEAD is behind upstream')
    else:
        title = ('Git 本机领先于远端分支', 'Local Git HEAD is ahead of upstream')
    return MonitorWarning('git:local', title, sampled_at=now, fields=[
        WarningField(('本机 HEAD', 'Local HEAD'), head[:12]),
        WarningField(('远端跟踪分支', 'Remote-tracking branch'), remote_ref.removeprefix('refs/remotes/')),
        WarningField(('远端跟踪提交', 'Remote-tracking commit'), upstream[:12]),
        WarningField(('本机领先提交数', 'Commits ahead'), ahead),
        WarningField(('本机落后提交数', 'Commits behind'), behind),
    ])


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
    solutions = []
    if remote:
        fields.append((('操作位置', 'Where to act'), ('请在目标主机操作', 'Use Monitor on the target host')))
    elif phase in ('pending', 'partial', 'failed', 'interrupted'):
        solutions.append(_RETRY if phase in ('failed', 'interrupted') else _UPGRADE)
    elif phase in ('uninitialized', 'unconfirmed', 'unavailable'):
        instructions = {
            'uninitialized': ('先在本机终端核实数据版本，再登记升级基线。', 'Verify the data version and initialize the baseline in the local terminal.'),
            'unconfirmed': ('等待维护程序核对账本。无 Watchdog 的主机可以在本机终端运行 version_patch apply 核对。',
                            'Wait for maintenance to reconcile the ledger. On a host without Watchdog, run version_patch apply locally to reconcile.'),
            'unavailable': ('在本机终端运行 version_patch status 查看原因。', 'Run version_patch status in the local terminal to inspect the problem.'),
        }
        fields.append((('处理指引', 'Next step'), instructions[phase]))
    return MonitorWarning(
        f'upgrade:{identity}', title, source=(host, host) if remote else ('本机', 'Local'),
        level='error' if phase in ('failed', 'interrupted', 'unavailable') else 'warning',
        fields=[WarningField(label, value) for label, value in fields if type(value) in (str, int, tuple)],
        sampled_at=sampled, solutions=solutions,
    )


_INSTALLATION_PHASES = {
    'registering': ('正在登记安装', 'Registering installation'),
    'waiting': ('等待空闲', 'Waiting for an idle window'),
    'draining': ('正在排空任务', 'Draining tasks'),
    'installing': ('正在安装', 'Installing'),
    'repair_required': ('需要修复安装', 'Installation repair required'),
    'success': ('安装已完成', 'Installation completed'),
    'cancelled': ('安装已取消或过期', 'Installation cancelled or expired'),
    'failed': ('安装失败', 'Installation failed'),
}


def installation_status(directory):
    from src.ops import upgrade_requests
    from src.ops.scheduling import install_request

    check = upgrade_requests.read(directory, 'installation-check.json')
    row = install_request.current()
    event = check.get('event')
    phase = row.get('phase')
    if event in (None, 'current', 'retiming completed') and phase not in install_request.ACTIVE:
        return None
    latest_request = phase in install_request.ACTIVE or row.get('updated_at', 0) >= check.get('checked_at', 0)
    if (phase == 'success' and row.get('verification', {}).get('result') == 'verified'
            and event in {'authorization required', 'blocked by installation transaction'}
            and check.get('checked_at') and latest_request):
        return None
    label = _INSTALLATION_PHASES.get(phase) if latest_request and phase is not None else None
    return {'label': label or ('安装差异待核对', 'Installation changes to review'),
            'phase': phase if latest_request else None, 'reason': row.get('reason') if latest_request else event,
            'expires_at': row.get('expires_at') if latest_request else None}


def _collect(root, runtime, shared_root=None, source_host=None, *, now=None):
    from src.ops.tasks import patch_progress
    from src.ops.tasks.log_handoff import task_key

    now = time.time() if now is None else now
    result = []
    from src.ops import upgrade_requests

    progress = patch_progress.snapshot(root, runtime)
    local = _upgrade('local', None, progress, remote=False, now=now)
    directory = runtime / 'scheduling'
    if local and progress is not None:
        row = upgrade_requests.read(directory)
        if row.get('target') == progress.get('target') and row.get('phase') in upgrade_requests.ACTIVE | {'failed', 'cancelled'}:
            phase = row['phase']
            request = {key: row[key] for key in ('id', 'phase', 'updated_at')}
            local.request = request
            if phase in upgrade_requests.ACTIVE:
                local.solutions.clear()
                if progress['status'] == 'running':
                    request['phase'] = 'running'
                else:
                    local.title = ('已排队升级', 'Upgrade queued') if phase == 'queued' else ('升级中', 'Upgrading')
            reason = row.get('reason')
            if row.get('mode') == 'watchdog' and phase == 'queued':
                reason = (upgrade_requests.watchdog_blocker(directory) or
                          upgrade_requests.read(directory, 'git-channel.json').get('reason') or reason)
            localized = {
                'watchdog_not_configured': ('服务器维护通道尚未启用', 'The server maintenance channel is not configured'),
                'watchdog_stale': ('服务器维护 worker 状态过期', 'The server maintenance worker has not checked in'),
                'checkout_changed': ('代码修订已改变，请重新确认', 'The checkout changed. Review and confirm again.'),
                'execution_mode_changed': ('升级执行端已改变，请重新确认', 'The upgrade worker changed. Review and confirm again.'),
                'patch_changed': ('补丁状态已改变，请重新核对', 'Patch status changed. Review it again.'),
            }
            local.fields.append(WarningField(('更新时间', 'Updated'), timestamp=row['updated_at']))
            if reason:
                local.fields.append(WarningField(('请求详情', 'Request details'), localized.get(reason, reason)))
        result.append(local.payload())
    if git_warning := _git_warning(root, now):
        result.append(git_warning.payload())
    if (directory / 'installed.json').is_file() or (directory / 'installation-check.json').is_file():
        try:
            installation = installation_status(directory)
        except (OSError, ValueError):
            installation = {'label': ('无法读取安装状态', 'Installation status unavailable'), 'reason': None}
        if installation:
            fields = [WarningField(('安装状态', 'Installation status'), installation['label'])]
            if installation.get('expires_at') and installation['phase'] == 'waiting':
                fields.append(WarningField(('授权截止', 'Authorization expires'), timestamp=installation['expires_at']))
            if installation['reason']:
                fields.append(WarningField(('原因', 'Reason'), installation['reason']))
            result.append(MonitorWarning(
                'installation:local', ('调度与 Watchdog 安装', 'Scheduling and Watchdog installation'),
                fields=fields, solutions=[_INSTALLATION],
            ).payload())
    if shared_root is None:
        return result
    local_directory = task_key(source_host) if source_host else None
    for path in sorted(RUNTIME_STATE.root(shared_root).glob('*/' + patch_progress.FILENAME)):
        try:
            progress = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(progress, dict) or not isinstance(host := progress.get('host'), str) or not host:
            continue
        if host == source_host or path.parent.name == local_directory:
            continue
        if warning := _upgrade(path.parent.name, host, progress, remote=True, now=now):
            result.append(warning.payload())
    return result


def _read():
    from src.shared.artifact_config import Config
    from src.ops.scheduling.config import runtime_dir
    from src.ops.paths import ROOT

    try:
        config = Config.load()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        from src.proj.log import Logger
        Logger.warning(f'Could not read synced Monitor warning sources: {exc}')
        return _collect(ROOT, runtime_dir().parent)
    return _collect(ROOT, runtime_dir().parent, config.shared_root, config.source_host)


def common_warnings(*, wait=False):
    """Schedule one background read per process."""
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
