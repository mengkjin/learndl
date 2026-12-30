"""Run only installed project entrypoints with shared locks and durable identity."""
from __future__ import annotations

__all__ = [
    'run',
    'run_deferred',
    'deferred_worker',
    'inherited_lock',
    'supervise_nightly_script',
    'legacy',
    'main',
]

import argparse
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

from .config import resolve_entrypoint, installed_config, runtime_dir
from .nightly_window import NIGHTLY_ENTRYPOINTS, latest_nightly_slot, load_window, manual_nightly_slot
from .process_scope import members
from .run_store import RunStore, nightly_hard_deadline
from .runtime import CalendarExit, calendar_exit

from src.ops import patch_admission
from src.ops.console import logger


def run(task_id: str, *, deferred: bool = False) -> int:
    from .maintenance_gate import MaintenanceBusy, permit
    from .autofix_store import Store, state_dir
    from .priority import enabled
    from .channels import enabled as channels_enabled
    if channels_enabled() and not deferred:
        from .calendar_lanes import register
        return register(task_id)
    if enabled() and not deferred:
        import portalocker
        controls = Store(state_dir())
        # Register before admission. The same minute slot never launches twice.
        with portalocker.Lock(str(controls.directory / 'admission.lock'), mode='r+', timeout=10):
            controls.enqueue(task_id, int(os.environ.get('LEARNDL_SCHEDULE_SLOT', int(time.time() // 60))))
        try:
            with portalocker.Lock(str(controls.directory / 'worker.lock'), mode='r+', timeout=0):
                run_deferred(controls)
        except portalocker.LockException:
            pass
        return 0
    # Drain on existing triggers too: a first deferred install can be cancelled
    # before its dedicated drain timer exists. Each replay still acquires admission.
    if not deferred and state_dir().exists():
        import portalocker
        controls = Store(state_dir())
        if controls.scheduled():
            try:
                with portalocker.Lock(str(controls.directory / 'worker.lock'), mode='r+', timeout=0):
                    run_deferred(controls)
            except portalocker.LockException:
                pass
    try:
        with permit(blocking=False, priority=deferred, automatic=True), patch_admission.business_lease(runtime_dir()) as code_fd:
            return _run(task_id, code_fd=code_fd, retry_busy=deferred).code
    except (MaintenanceBusy, patch_admission.CodeBusy) as exc:
        logger.info('Calendar task %s waiting: %s', task_id, exc)
        if state_dir().exists() and not deferred:
            # Calendar slots in the existing scheduler have minute precision.
            Store(state_dir()).enqueue(task_id, int(time.time() // 60))
            return 0
        return 75


def run_deferred(store) -> None:
    from .maintenance_gate import MaintenanceBusy, permit
    for key, task in store.scheduled():
        try:
            with (permit(blocking=False, priority=True, task_class='calendar', automatic=True),
                  patch_admission.business_lease(runtime_dir()) as code_fd):
                store.schedule_state(key, 'starting')
                try:
                    result = _run(task, code_fd=code_fd, retry_busy=True, scheduled_at=int(key.rsplit(':', 1)[1]) * 60)
                except BaseException:
                    store.schedule_state(key, 'unknown')
                    raise
                state = result.queue_state
                store.schedule_state(key, state)
                if state == 'queued':
                    break
        except (MaintenanceBusy, patch_admission.CodeBusy) as exc:
            logger.info('Calendar task %s waiting: %s', task, exc)
            break


def deferred_worker() -> int:
    from .channels import enabled as channels_enabled
    if channels_enabled():
        return 0  # Version 3 per-task services own deferred requests.
    import portalocker
    from .autofix_store import Store, state_dir
    from .process_scope import process_cgroup
    if not state_dir().exists():
        return 0
    if not (process_cgroup(os.getpid()) or '').endswith('/learndl-deferred.service'):
        raise RuntimeError('Deferred worker must run in its installed systemd service')
    store = Store(state_dir())
    try:
        with portalocker.Lock(str(store.directory / 'worker.lock'), mode='r+', timeout=0):
            from .autofix import reconcile
            if not reconcile(store):
                run_deferred(store)
    except portalocker.LockException:
        pass
    return 0


def supervise_nightly_script(entrypoint: str, *, script_args: list[str] | None = None) -> None:
    """Only the registered child continues into ScriptTool. Direct launches supervise that child."""
    if entrypoint not in NIGHTLY_ENTRYPOINTS:
        raise ValueError(f'Unknown nightly entrypoint {entrypoint}')
    if inherited_lock('rcquant_sec_backfill'):
        return
    from src.proj import MACHINE, PATH
    from .config import load_config
    from .maintenance_gate import MaintenanceBusy, permit
    from .data_maintenance import configured as continuous_configured, priority_scope
    if MACHINE.name != 'mengkjin-server':
        raise RuntimeError('Nightly maintenance is configured for mengkjin-server')
    if continuous_configured():
        from src.ops.maintenance_work import nightly_idle
        if nightly_idle(load_window(PATH.main, time.time(), manual=True).tasks):
            raise SystemExit(0)
    try:
        with (priority_scope(entrypoint), patch_admission.business_lease(runtime_dir()) as fd,
              permit(blocking=False, task_class='independent')):
            config = installed_config() or {}
            # Honor the active policy during the one-time timer rename.
            registered = config.get('tasks', {})
            task_id = next((name for name in (entrypoint, *NIGHTLY_ENTRYPOINTS) if name in registered), None)
            if task_id is None:
                config = load_config(PATH.main / 'configs/automation', MACHINE.name)
                task_id = 'nightly_maintenance'
            code = _run(task_id, code_fd=fd, config_snapshot=config,
                        script_args=sys.argv[1:] if script_args is None else script_args).code
    except (MaintenanceBusy, patch_admission.CodeBusy) as exc:
        logger.info('Manual nightly maintenance deferred: %s', exc)
        code = 75
    raise SystemExit(code)


def _run(task_id: str, *, code_fd: int, retry_busy: bool = False, request_id: str | None = None,
         config_snapshot: dict | None = None, scheduled_at: float | None = None,
         script_args: list[str] | None = None, maintenance_head: str | None = None) -> CalendarExit:
    from src.proj import PATH
    from src.proj.util.script.script_lock import ScriptLockMultiple
    from .recovery import calendar_service_unit
    config = config_snapshot or installed_config()
    if config is None:
        raise RuntimeError('No installed scheduling snapshot; run installer apply first')
    task = config['tasks'][task_id]
    if not task['enabled']:
        raise ValueError('Task is disabled')
    # Calendar workers wait in the durable queue without retaining code or
    # maintenance leases while another process holds the script lock.
    wait_in_runner = task['overlap'] == 'wait' and request_id is None
    lock = ScriptLockMultiple(task['lock_group'], 1,
                              timeout=task['wait_timeout_seconds'] if wait_in_runner else 1,
                              wait_time=1 if wait_in_runner else 2)
    try:
        lock.__enter__()
    except (BlockingIOError, TimeoutError):
        logger.info(f'SCHEDULER SKIPPED: {task_id}: execution lock unavailable')
        return CalendarExit(76 if request_id else 75 if retry_busy else 0)
    try:
        store = RunStore()
        # A previous runner can die before its descendants release inherited
        # descriptors. Its durable session identity remains authoritative even
        # when no file lock survives in a deliberately detached child.
        wait_started = time.monotonic()
        for older in store.active():
            if older.get('lock_group') != task['lock_group'] or older['phase'] == 'starting':
                continue
            while members(older):
                if not wait_in_runner or time.monotonic() - wait_started >= task['wait_timeout_seconds']:
                    logger.info(f'SCHEDULER SKIPPED: {task_id}: previous supervised session remains active')
                    return CalendarExit(76 if request_id else 75 if retry_busy else 0)
                time.sleep(1)
        run_id = uuid.uuid4().hex
        run_record = {'id': run_id, 'task': task_id, 'phase': 'starting', 'started_at': time.time(),
                      'timeout_seconds': task['timeout_seconds'], 'uid': os.getuid(), 'lock_group': task['lock_group'],
                      'request_id': request_id, 'schedule_config': dict(task), 'channel': task.get('channel', 'data'),
                      'invocation_id': os.environ.get('INVOCATION_ID')}
        from .process_scope import boot_id

        run_record['boot_id'] = boot_id()
        run_record['registered_at'] = run_record['started_at']
        nightly_env = {}
        if maintenance_head is not None:
            run_record.update(owner=task_id, maintenance_head=maintenance_head, checkpoint_started=time.monotonic(),
                              git_handoff=True)
        if task['entrypoint'] in NIGHTLY_ENTRYPOINTS:
            now = time.time()
            manual = script_args is not None and request_id is None
            if request_id:
                slot = int(request_id.rsplit(':', 1)[1]) * 60
            elif manual:
                slot = manual_nightly_slot(PATH.main, now)
            else:
                slot = scheduled_at if scheduled_at is not None else latest_nightly_slot(now)
            window = load_window(PATH.main, now if manual else slot, manual=manual)
            admitted_at = time.time()
            if admitted_at >= window.cutoff:
                logger.info('SCHEDULER SKIPPED: %s: nightly cutoff already passed', task_id)
                return CalendarExit(0)
            run_record.update(nightly_admitted_at=admitted_at, nightly_cutoff=window.cutoff,
                              hard_deadline=window.hard_deadline)
            if task_id == 'nightly_maintenance':
                from .data_maintenance import configured
                if configured(config):
                    from src.ops.maintenance_nights import begin
                    from src.ops.maintenance_work import nightly_jobs

                    if begin(slot, window.hard_deadline, nightly_jobs(window.tasks), run_id, manual=manual):
                        run_record['nightly_slot'] = slot
                    nightly_env['LEARNDL_NIGHTLY_MANUAL'] = '1' if manual else '0'
            nightly_env.update(LEARNDL_NIGHTLY_SLOT=str(slot), LEARNDL_NIGHTLY_CUTOFF=str(window.cutoff))
        script = str(resolve_entrypoint(task['entrypoint'], PATH.main))
        from src.ops.tasks.launch import capture_launch
        launch = capture_launch(PATH.main)
        store.put(run_record)
        read_fd, write_fd = os.pipe()
        lock_fd = lock.acquired_locks[0].fileno()
        env = _script_environment(PATH.main)
        env.update(LEARNDL_MANAGED_RUN=run_id, LEARNDL_LOCK_FD=str(lock_fd),
                   LEARNDL_LOCK_GROUP=task['lock_group'], LEARNDL_GATE_FD=str(read_fd), **nightly_env)
        arguments = ['--source=bash', '--email=1', *task['args']] if script_args is None else script_args
        command = [sys.executable, '-m', 'src.ops.scheduling.runner', '_child', script, *arguments]
        from .maintenance_gate import pass_fds, child_env
        from .data_maintenance import priority_fds
        env.update(child_env())
        child = subprocess.Popen(command, cwd=PATH.main, env=env, start_new_session=True,
                                 pass_fds=(read_fd, lock_fd, code_fd, *pass_fds(), *priority_fds()))
        os.close(read_fd)
        try:
            from .process_scope import process_cgroup
            run_record.update(launch=launch, pid=child.pid, runner_pid=os.getpid(), runner_created=psutil.Process().create_time(), process_created=psutil.Process(child.pid).create_time(), phase='running', started_at=time.time())
            cgroup = process_cgroup(child.pid)
            if cgroup and cgroup.endswith((f'/learndl-schedule-{task_id}.service', f'/learndl-lane-{task_id}.service', '/learndl-deferred.service')):
                run_record['cgroup'] = cgroup
            if unit := calendar_service_unit(cgroup):
                run_record['calendar_service_unit'] = unit
            store.put(run_record)
            os.write(write_fd, b'1')  # Child may only execute after durable registration.
        finally:
            os.close(write_fd)
        hard_deadline = nightly_hard_deadline(run_record)
        wait = 2 if maintenance_head is not None else (
            None if hard_deadline is None else max(0., hard_deadline - time.time()))
        while True:
            try:
                returncode = child.wait(timeout=wait)
                exited_at = time.time()
                break
            except subprocess.TimeoutExpired:
                from .runtime import inspect_timeouts
                inspect_timeouts(store, run_id=run_id)
                wait = 1  # Retry verified termination until this session has exited.
        while members(run_record):
            if maintenance_head is not None or (hard_deadline is not None and time.time() >= hard_deadline):
                from .runtime import inspect_timeouts
                inspect_timeouts(store, run_id=run_id)
            time.sleep(1)  # Keep the execution lock while descendants remain.
        # Watchdog is the single finalizer: do not overwrite termination intent.
        with store.connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            current = store.get(run_id)
            current.update(returncode=returncode, exited_at=exited_at)
            import json
            connection.execute('UPDATE runs SET data=? WHERE id=?', (json.dumps(current), run_id))
        return calendar_exit(store, store.get(run_id))
    finally:
        lock.__exit__(None, None, None)


def inherited_lock(lock_group: str) -> bool:
    """Only the registered session leader may bypass its inherited outer lock."""
    from src.proj.util.script.script_lock import ScriptLockMultiple
    try:
        if os.environ.get('LEARNDL_LOCK_GROUP') != lock_group:
            return False
        fd = int(os.environ['LEARNDL_LOCK_FD'])
        expected = ScriptLockMultiple.LOCK_DIR / lock_group / 'instance.0.lock'
        actual = os.fstat(fd)
        target = expected.stat()
        run_record = RunStore().get(os.environ['LEARNDL_MANAGED_RUN'])
        return (actual.st_dev, actual.st_ino) == (target.st_dev, target.st_ino) and run_record.get('pid') == os.getpid()
    except (KeyError, ValueError, OSError):
        return False


def _script_environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    inherited = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join((str(root), inherited)) if inherited else str(root)
    return env


def legacy(task_id: str, arguments: list[str]) -> int:
    """Compatibility shell wrappers enter durable admission after installation."""
    from .maintenance_gate import MaintenanceBusy, permit, pass_fds
    from .autofix_store import state_dir
    from .installer import normalize_args
    from src.proj import PATH
    config = installed_config()
    if not config or not state_dir().exists():
        try:
            with permit(blocking=False), patch_admission.business_lease(runtime_dir()) as code_fd:
                return subprocess.call([sys.executable, str(resolve_entrypoint(task_id, PATH.main)),
                                        '--source=bash', '--email=1', *arguments],
                                       cwd=PATH.main, env=_script_environment(PATH.main),
                                       pass_fds=(code_fd, *pass_fds()))
        except (MaintenanceBusy, patch_admission.CodeBusy) as exc:
            logger.info('Calendar task %s waiting: %s', task_id, exc)
            return 75
    normalized = normalize_args(arguments)
    if task_id == 'daily_update' and normalized == ['--forfeit_if_done', 'True']:
        normalized = []
    for key, task in config['tasks'].items():
        if task['entrypoint'] == task_id and normalize_args(task['args']) == normalized:
            return run(key)
    raise ValueError('Legacy wrapper arguments do not match an installed task; use a registered entrypoint')


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == 'lane':
        from .calendar_lanes import worker
        return worker(sys.argv[2])
    if sys.argv[1:] == ['continuous_maintenance']:
        from .data_maintenance import tick
        return tick()
    if sys.argv[1:] == ['deferred']:
        return deferred_worker()
    if len(sys.argv) > 2 and sys.argv[1] == 'legacy':
        return legacy(sys.argv[2], sys.argv[3:])
    if len(sys.argv) > 1 and sys.argv[1] == '_child':
        gate = int(os.environ.pop('LEARNDL_GATE_FD'))
        ready = os.read(gate, 1)
        os.close(gate)
        if ready != b'1':
            return 1
        os.set_inheritable(int(os.environ['LEARNDL_LOCK_FD']), True)
        os.execv(sys.executable, [sys.executable, str(Path(sys.argv[2])), *sys.argv[3:]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run'])
    parser.add_argument('task')
    args = parser.parse_args()
    return run(args.task)


if __name__ == '__main__':
    raise SystemExit(main())
