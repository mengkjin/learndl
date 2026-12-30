"""Shared ordinary-task / exclusive maintenance admission, including nested calls."""
from __future__ import annotations

__all__ = [
    'MaintenanceBusy',
    'MaintenanceLockBusy',
    'PatchAdmissionStopped',
    'ScriptStartDeferred',
    'configured',
    'sandbox_request',
    'inherited_fd',
    'pass_fds',
    'child_env',
    'pending',
    'permit',
    'script_permit',
    'require_outer_admission',
]

import contextvars
import json
import os
import time
from contextlib import contextmanager, ExitStack, nullcontext
from pathlib import Path

import portalocker
import psutil

from src.ops.console import logger
from .autofix_store import ROOT, Store, state_dir

_depth = contextvars.ContextVar('maintenance_depth', default=0)
_fd: contextvars.ContextVar[int | None] = contextvars.ContextVar('maintenance_fd', default=None)
_lane_fds = contextvars.ContextVar('lane_fds', default=())
_kind = contextvars.ContextVar('maintenance_kind', default='shared')


class MaintenanceBusy(RuntimeError):
    pass


class MaintenanceLockBusy(MaintenanceBusy):
    """A physical lock conflict that can be retried after releasing admission."""


class PatchAdmissionStopped(MaintenanceBusy):
    """A patch needs recovery before new business can enter."""


class ScriptStartDeferred(SystemExit):
    """A foreground script exited before starting its business work."""

    def __init__(self, reason):
        self.reason = str(reason)
        super().__init__(75)


@contextmanager
def _script_code_lease():
    from .config import runtime_dir
    from src.ops import patch_admission

    if patch_admission.has_code_lease():
        yield
        return
    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(patch_admission.code_lease(directory, shared=True))
        except patch_admission.CodeBusy as exc:
            raise MaintenanceBusy(str(exc)) from None
        yield


@contextmanager
def script_permit():
    # Catch only admission errors. Once started, a script's own exceptions
    # belong to its normal recorder and exit path.
    with ExitStack() as stack:
        try:
            stack.enter_context(permit(code=True))
        except MaintenanceBusy as exc:
            logger.warning('Script not started: %s', exc, extra={'console_stderr': True})
            raise ScriptStartDeferred(exc) from None
        yield


def configured() -> bool:
    # The activation authority is outside the sandbox's writable project.
    directory = state_dir()
    if directory.exists():
        return Store(directory).enabled()
    from .config import installed_config
    config = installed_config() or {}
    if config.get('autofix_initialized'):
        raise RuntimeError('Autofix control state disappeared; refusing unguarded execution')
    return False


def sandbox_request():
    """Only present as a read-only mount inside the fixed autofix sandbox."""
    if not os.environ.get('LEARNDL_AUTOFIX_ID'):
        return None
    path = Path('/run/learndl-autofix.json')
    value = json.loads(path.read_text())
    if value['id'] != os.environ['LEARNDL_AUTOFIX_ID'] or value['nonce'] != os.environ.get('LEARNDL_AUTOFIX_NONCE'):
        raise RuntimeError('Invalid autofix execution context')
    return value


def inherited_fd(directory):
    try:
        if int(os.environ.get('LEARNDL_MAINTENANCE_OWNER', os.getpid())) == os.getpid():
            return None  # Another thread's environment is not an inherited lease.
        fd = int(os.environ['LEARNDL_MAINTENANCE_FD'])
        actual, expected = os.fstat(fd), (directory / 'gate.lock').stat()
        if (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino):
            return fd
    except (KeyError, ValueError, OSError):
        pass
    return None


def pass_fds() -> tuple[int, ...]:
    fd = _fd.get()
    return (() if fd is None else (fd,)) + _lane_fds.get()


def child_env():
    fd = _fd.get()
    return {} if fd is None else {'LEARNDL_MAINTENANCE_FD': str(fd), 'LEARNDL_MAINTENANCE_OWNER': str(os.getpid())}


def require_outer_admission(directory: Path) -> None:
    '''Reject an operation that cannot safely upgrade inherited business leases.'''
    if _depth.get() or inherited_fd(directory) is not None or sandbox_request() is not None:
        raise MaintenanceBusy('Rollback cannot run inside an admitted business task')


def pending(directory, *, include_autofix=True):
    return (include_autofix and (directory / 'pending').exists()) or bool(Store(directory).scheduled())


@contextmanager
def permit(*, exclusive=False, blocking=True, directory=None, priority=False, installation_id=None,
           task_class=None, exclusive_groups=None, code=False, automatic=False):
    from .rollback_control import blocks, ROLLBACK_REASON, ROLLBACK_TASK, ROLLBACK_GROUPS

    if task_class == ROLLBACK_TASK and (exclusive_groups != ROLLBACK_GROUPS or _depth.get()):
        raise MaintenanceBusy('Rollback requires its own outer admission and all affected lane leases')
    code_guard = _script_code_lease if code else nullcontext
    if _depth.get():
        if exclusive and _kind.get() != 'exclusive':
            raise MaintenanceBusy('Cannot upgrade an existing shared lease')
        with code_guard():
            yield
        return
    if sandbox_request() is not None:
        if exclusive and _kind.get() != 'exclusive':
            raise MaintenanceBusy('Cannot upgrade an existing shared lease')
        yield
        return
    if directory is None and not state_dir().exists() and not configured():
        if blocks(task_class or 'manual'):
            raise MaintenanceBusy(ROLLBACK_REASON)
        with code_guard():
            yield
        return
    directory = directory or state_dir(ROOT)
    store = Store(directory)  # Missing/corrupt control state fails closed.
    inherited = inherited_fd(directory)
    if inherited is not None and not exclusive:
        token, fd_token = _depth.set(1), _fd.set(inherited)
        try:
            with code_guard():
                yield
        finally:
            _fd.reset(fd_token)
            _depth.reset(token)
        return
    from . import channels
    modern_channels = channels.enabled()
    task_class = task_class or ('installation' if exclusive else 'calendar' if priority else 'manual' if modern_channels else 'training')
    lane_leases = ExitStack()
    lane_token = None
    stream = (directory / 'gate.lock').open('r+')
    waiter = directory / f'waiting-{os.getpid()}.json'
    previous = os.environ.get('LEARNDL_MAINTENANCE_FD')
    previous_owner = os.environ.get('LEARNDL_MAINTENANCE_OWNER')
    last_wait_reason = None
    from src.ops.patch_admission import has_code_lease
    borrowed_code = blocking and has_code_lease()
    manual_wait = modern_channels and task_class == 'manual' and blocking
    try:
        while True:
            try:
                # A waiter must leave the admission and code locks free for the verifier.
                # blocker() below rechecks under admission.lock before granting access.
                if manual_wait and (reason := channels.checkout_blocker(store, task_class, unverified_only=True)):
                    raise MaintenanceBusy(reason)
                with portalocker.Lock(str(directory / 'admission.lock'), mode='r+', timeout=0):
                    from .task_pause import PAUSE_REASON, pause_scope, paused
                    if blocks(task_class, directory):
                        raise MaintenanceBusy(ROLLBACK_REASON)
                    if automatic and paused(directory, scope=pause_scope(task_class), admission_locked=True):
                        raise MaintenanceBusy(PAUSE_REASON)
                    from .install_request import reconcile
                    installation = reconcile()
                    if installation.get('phase') in {'draining', 'installing', 'repair_required'} and installation.get('id') != installation_id and (
                            installation.get('groups') is None or exclusive or task_class == 'git' or
                            channels.group_for(task_class) in installation.get('groups', []) or
                            task_class.startswith('autofix:')):
                        raise MaintenanceBusy('Installation is applying changes or draining approved tasks')
                    if (not modern_channels or exclusive) and any(r['phase'] in {'starting', 'running'} for r in store.rows()):
                        raise MaintenanceBusy('Autofix execution or crash reconciliation is outstanding')
                    from .priority import enabled, blocker
                    modern = enabled()
                    if not modern and not exclusive and not priority and pending(
                            directory, include_autofix=not paused(directory, scope='system', admission_locked=True)):
                        raise MaintenanceBusy('Autofix is waiting for maintenance access')
                    if modern_channels and automatic:
                        from .upgrade_window import blocker as upgrade_blocker
                        if reason := upgrade_blocker(store, task_class):
                            raise MaintenanceBusy(reason)
                    preferred = channels.preferred_maintenance(store, task_class) if modern_channels else None
                    if preferred:
                        raise MaintenanceBusy(preferred)
                    portalocker.lock(stream, (portalocker.LOCK_EX if exclusive else portalocker.LOCK_SH) | portalocker.LOCK_NB)
                    try:
                        lane_leases.enter_context(code_guard())
                        if code and modern:
                            from .config import installed_config, runtime_dir
                            from src.ops.patch_admission import activation, admission_block
                            if activation(installed_config()):
                                block = admission_block(ROOT, runtime_dir().parent, announce_pending=blocking)
                                if block:
                                    error = PatchAdmissionStopped if block.terminal else MaintenanceBusy
                                    raise error(block.reason)
                        reason = blocker(store, task_class) if modern else None
                        if reason:
                            raise MaintenanceBusy(reason)
                        if modern_channels:
                            descriptors = lane_leases.enter_context(channels.leases(store, task_class, exclusive_groups))
                        if not code and modern and task_class not in {'git', 'installation'}:
                            from .config import installed_config, runtime_dir
                            from src.ops.patch_admission import activation, admission_reason
                            if activation(installed_config()):
                                if reason := admission_reason(ROOT, runtime_dir().parent, announce_pending=blocking):
                                    raise MaintenanceBusy(reason)
                        if modern_channels:
                            lane_token = _lane_fds.set(descriptors)
                    except BaseException:
                        lane_leases.close()
                        portalocker.unlock(stream)
                        raise
                break
            except PatchAdmissionStopped:
                raise
            except (portalocker.LockException, MaintenanceBusy) as exc:
                if not blocking or borrowed_code:
                    if isinstance(exc, portalocker.LockException):
                        from .maintenance_notice import lock_reason
                        name = getattr(exc.fh, 'name', None)
                        if isinstance(name, str):
                            mode = 'shared' if name == stream.name and not exclusive else 'exclusive'
                            raise MaintenanceLockBusy(lock_reason(Path(name), mode)) from None
                        raise MaintenanceLockBusy(str(exc)) from None
                    raise
                reason = str(exc) if isinstance(exc, MaintenanceBusy) else 'Maintenance admission or execution lock occupied'
                if reason != last_wait_reason:
                    logger.info('Waiting for maintenance access: %s', reason, extra={'console_stderr': True})
                    last_wait_reason = reason
                # Distinguish a parked legacy wrapper from unguarded live work.
                waiter.write_text(json.dumps({'pid': os.getpid(), 'created': psutil.Process().create_time()}))
                time.sleep(.5)
        waiter.unlink(missing_ok=True)
        token, fd_token = _depth.set(1), _fd.set(stream.fileno())
        kind_token = _kind.set('exclusive' if exclusive else 'shared')
        os.set_inheritable(stream.fileno(), True)
        os.environ.update(child_env())
        try:
            yield
        finally:
            _fd.reset(fd_token)
            _depth.reset(token)
            _kind.reset(kind_token)
            if previous_owner is None:
                os.environ.pop('LEARNDL_MAINTENANCE_OWNER', None)
            else:
                os.environ['LEARNDL_MAINTENANCE_OWNER'] = previous_owner
            if previous is None:
                os.environ.pop('LEARNDL_MAINTENANCE_FD', None)
            else:
                os.environ['LEARNDL_MAINTENANCE_FD'] = previous
            # flock belongs to the open file description. Explicit LOCK_UN
            # would also revoke children still holding an inherited descriptor.
            # Closing only this copy retains protection until the last child exits.
    finally:
        waiter.unlink(missing_ok=True)
        if lane_token is not None:
            _lane_fds.reset(lane_token)
        lane_leases.close()
        stream.close()
