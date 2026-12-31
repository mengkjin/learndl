"""Show the configured server's installation receipt and launch a pinned local Terminal session."""
from __future__ import annotations

from collections.abc import Mapping
import re
import sys
from threading import Lock
import time

from src.api.web.warning import MonitorWarning, WarningField, WarningSolution
from src.ops.remote_operations.managed import UPGRADE_CLIENT, UPGRADE_HOST
from src.ops.scheduling.host_status import FILENAME, HostStatus, host_directory, read_host_status
from src.shared.artifact_config import Config
from .host_summary import summary

__all__ = ['installation_warning', 'open_terminal']

_TITLES = {
    'authorization_required': ('Watchdog 安装需要授权', 'Watchdog installation needs approval'),
    'registering': ('正在登记 Watchdog 安装', 'Registering Watchdog installation'),
    'waiting': ('Watchdog 已授权，等待安装', 'Watchdog approved, waiting to install'),
    'installing': ('正在安装 Watchdog', 'Installing Watchdog'),
    'success': ('Watchdog 安装已核验', 'Watchdog installation verified'),
    'failed': ('Watchdog 安装失败', 'Watchdog installation failed'),
    'cancelled': ('Watchdog 安装已取消或过期', 'Watchdog installation cancelled or expired'),
    'blocked': ('Watchdog 安装受阻', 'Watchdog installation blocked'),
}
_REASONS = {
    'busy': ('等待任务或维护锁释放', 'Waiting for tasks or maintenance locks'),
    'draining': ('等待受影响的任务退出', 'Waiting for affected tasks to exit'),
    'expired': ('授权已过期，等待重新核验', 'Approval expired, awaiting a fresh check'),
    'repair_required': ('请在服务器检查安装恢复状态', 'Review installation recovery on the server'),
    'patch': ('等待版本补丁处理', 'Waiting for version patches'),
    'transaction': ('请在服务器核对未完成的安装事务', 'Check the unfinished installation on the server'),
    'check_failed': ('服务器安装核验失败', 'Server installation check failed'),
    'conflicts': ('请先在服务器解决安装冲突', 'Resolve installation conflicts on the server first'),
    'unverified': ('等待服务器核验安装结果', 'Waiting for server verification'),
}
_launch_lock = Lock()
_retry_after = 0.0


def _admin_mac() -> bool:
    from src.proj import MACHINE

    return sys.platform == 'darwin' and MACHINE.name == UPGRADE_CLIENT


def _receiver() -> Config | None:
    try:
        config = Config.load()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if config.enabled and config.role == 'receiver' and config.source_host != UPGRADE_HOST:
        return config
    return None


def _pins(status: HostStatus, now: float) -> dict[str, str] | None:
    row = status['installation']
    revision, digest, checked = row.get('revision'), row.get('digest'), row.get('checked_at')
    if (row.get('phase') == 'authorization_required' and row.get('state') == 'drift'
            and -10 <= now - status['sampled_at'] <= 60
            and isinstance(checked, (int, float)) and -10 <= now - checked <= 180
            and isinstance(revision, str) and re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', revision)
            and revision == status['git'].get('checkout')
            and isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)):
        return {'revision': revision, 'digest': digest}
    return None


def installation_warning(*, guest: bool) -> MonitorWarning | None:
    """Keep observations visible when offline but never authorize from stale evidence."""
    config = _receiver()
    if config is None:
        return None
    now = time.time()
    observation = summary(config.shared_root, UPGRADE_HOST, now=now, guest=False)
    if observation is None:
        return None
    status = observation['status']
    row = status['installation']
    phase = row.get('phase')
    if not isinstance(phase, str) or phase not in _TITLES:
        return None
    updated = row.get('updated_at')
    if phase == 'success' and (not isinstance(updated, (int, float)) or not -10 <= now - updated <= 90):
        return None
    stale = observation['freshness'] != 'current'
    zh, en = _TITLES[phase]
    warning = MonitorWarning(
        'installation:remote', (f'上次同步时 · {zh}', f'Last sync · {en}') if stale else (zh, en),
        source=(UPGRADE_HOST, UPGRADE_HOST), sampled_at=status['sampled_at'],
        level='error' if phase in ('failed', 'blocked') else 'warning' if stale or phase in (
            'authorization_required', 'cancelled') else 'info',
    )
    fields = warning.fields
    checked = row.get('checked_at')
    if isinstance(checked, (int, float)):
        fields.append(WarningField(('安装核验时间', 'Installation checked'), timestamp=checked, transient=True))
    if guest:
        return warning
    revision = row.get('revision')
    if isinstance(revision, str):
        fields.append(WarningField(('核验提交', 'Checked revision'), revision[:12]))
    changes, count = row.get('changes'), row.get('change_count')
    if isinstance(count, int) and count > 0:
        fields.append(WarningField(('变更数量', 'Change count'), count))
    if isinstance(changes, list) and changes:
        fields.append(WarningField(('变更摘要', 'Changes'), ', '.join(changes)))
    reason = row.get('reason')
    if isinstance(reason, str) and reason in _REASONS:
        fields.append(WarningField(('原因', 'Reason'), _REASONS[reason]))
    expires = row.get('expires_at')
    if isinstance(expires, (float, int)) and phase in ('waiting', 'registering'):
        fields.append(WarningField(('授权截止', 'Approval expires'), timestamp=expires))
    if stale:
        fields.append(WarningField(('下一步', 'Next step'), ('等待新快照后再操作', 'Wait for a fresh snapshot')))
    elif phase == 'authorization_required' and _admin_mac():
        if target := _pins(status, now):
            fields.append(WarningField(('授权方式', 'Approval'), (
                '只安装当前提交。请在独立的 Mac 终端核对差异并输入 sudo 密码。',
                'Install this revision only. Review the changes and enter the sudo password in Mac Terminal.')))
            warning.solutions.append(WarningSolution('remote-install', ('在终端授权安装', 'Authorize in Terminal'),
                                                     'remote_install', target))
        else:
            fields.append(WarningField(('下一步', 'Next step'), (
                '等待服务器重新核验当前提交和变更', 'Waiting for a fresh check of this revision and its changes')))
    elif phase in ('failed', 'blocked'):
        fields.append(WarningField(('服务器检查命令', 'Check on server'), 'bash runs/install_schedules.sh pending'))
    return warning


def open_terminal(data: Mapping[str, object]) -> None:
    """The client can only echo the two identifiers from the current server observation."""
    global _retry_after
    if not _admin_mac():
        raise PermissionError('Requires the registered administrator Mac.')
    with _launch_lock:
        config = _receiver()
        if config is None:
            raise PermissionError('Remote monitoring is unavailable.')
        now = time.time()
        path = host_directory(config.shared_root, UPGRADE_HOST) / FILENAME
        status = read_host_status(path, host=UPGRADE_HOST, now=now)
        observation = summary(config.shared_root, UPGRADE_HOST, now=now, guest=False)
        pins = _pins(status, now) if status else None
        if pins is None or not observation or status != observation['status'] or pins != data:
            raise ValueError('Installation evidence has changed or expired. Refresh the warning.')
        if time.monotonic() < _retry_after:
            raise RuntimeError('Check the existing Terminal window before retrying.')
        from src.ops.remote_operations.terminal import launch_install_terminal

        launch_install_terminal(pins['revision'], pins['digest'])
        _retry_after = time.monotonic() + 15
