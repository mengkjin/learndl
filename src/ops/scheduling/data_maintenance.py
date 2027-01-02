"""Coordinate cooperative data maintenance and supervise its safe checkpoints."""
from __future__ import annotations

__all__ = ['TASK', 'LIMIT', 'WorkProgress', 'Checkpoint', 'configured', 'enabled', 'priority_scope', 'checkpoint', 'tick', 'head',
           'read', 'report', 'snapshot', 'priority_fds', 'expired_checkpoint', 'record_timeout', 'MaintenanceYield',
           'checkpoint_item', 'show_progress', 'ReplayEvent', 'ReplayWorker', 'timeout_checkpoint']

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

import portalocker

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from src.ops.maintenance_stages import StageReports

from src.ops.paths import ROOT
from src.shared.file_ops import atomic_json

from .config import installed_config, runtime_dir
from .maintenance_activity import CONTINUOUS_TASK as TASK

LIMIT = 900
_PRIORITY = frozenset(('daily_update', 'daily_update_force', 'production_model_update',
                       'weekly_update', 'nightly_maintenance', 'rcquant_sec_none'))
_priority_leases: ContextVar[tuple[int, ...]] = ContextVar('data_maintenance_priority', default=())


class MaintenanceYield(Exception):
    """Leave the business process so pending system maintenance can run."""


class WorkProgress(TypedDict):
    step: str
    done: int
    total: int
    unit: str
    last_completed: str


class ReplayWorker(TypedDict):
    pid: int
    phase: str
    date: int | None
    factor: str


class ReplayEvent(TypedDict):
    pid: int
    level: str
    message: str
    date: int | None
    factor: str


def _report_awaiting(reason):
    previous = read(TASK)
    position = {key: previous[key] for key in
                ('task', 'stage', 'item', 'checkpoint_at', 'checkpoint_count', 'work_progress',
                 'factor_replay_activity') if key in previous}
    report(TASK, status='waiting', reason=reason, **position)


def _jobs(config):
    config = installed_config() if config is None else config
    return config.get('watchdog', {}).get('jobs', {}) if config else {}


def configured(config=None):
    return TASK in _jobs(config)


def enabled(config=None):
    return bool(_jobs(config).get(TASK, {}).get('enabled'))


def head():
    return subprocess.check_output(('git', 'rev-parse', 'HEAD'), cwd=ROOT, text=True, timeout=10).strip()


def _directory():
    return runtime_dir() / 'data-maintenance'


def read(name):
    try:
        return json.loads((_directory() / (name + '.json')).read_text())
    except FileNotFoundError:
        return {}


def report(channel, **row):
    previous = read(channel)
    previous.pop('updated_at', None)
    if previous != row:
        atomic_json(_directory() / (channel + '.json'), {'updated_at': time.time(), **row})


def snapshot(directory):
    result = {}
    for channel in ('nightly_maintenance', TASK):
        try:
            row = json.loads((directory / 'data-maintenance' / (channel + '.json')).read_text())
        except (FileNotFoundError, ValueError):
            continue
        result[channel] = row
    active = result.get(TASK)
    quarantine_path = directory / 'data-maintenance' / 'quarantine.json'
    try:
        quarantine = json.loads(quarantine_path.read_text())
    except (FileNotFoundError, ValueError):
        quarantine = {}
    if quarantine and (not active or active.get('head') in (None, quarantine['head'])):
        result[TASK] = quarantine.get('checkpoint', {}) | {
            'status': 'stopped', 'reason': '15 minutes without a safe checkpoint',
            'head': quarantine['head'], 'run': quarantine['run'],
        }
    from src.ops.history_control import history_status

    folder = directory / 'data-maintenance'
    if (folder / 'work.sqlite').exists():
        from src.proj import PATH

        summary = history_status(folder, PATH.lc_machine)
        if summary:
            channel = result.setdefault(TASK, {'status': 'waiting'})
            channel['reason'] = ' · '.join(filter(None, (channel.get('reason'), summary)))
    _add_notices(folder, result)
    return result


def _add_notices(folder, channels):
    from contextlib import closing

    database = folder / 'work.sqlite'
    if not database.is_file():
        return
    try:
        with closing(sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True, timeout=.2)) as db:
            for channel in ('nightly_maintenance', TASK):
                rows = db.execute("""
                    SELECT notices.id,status,detail,smtp,sent,path FROM notices LEFT JOIN notice_logs USING(id)
                    WHERE channel=? ORDER BY notices.rowid DESC LIMIT 8
                """, (channel,)).fetchall()
                notices = []
                for identity, status, detail, smtp, sent, segment in rows:
                    entry = dict(id=identity, status=status, detail=detail[:4000],
                                 delivery='archived' if sent < 0 or (sent and not smtp) else 'sent' if sent else 'queued')
                    if segment and Path(segment).name == segment:
                        try:
                            with (folder / 'segments' / segment).open('rb') as stream:
                                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 12000))
                                entry['log'] = stream.read(12000).decode('utf-8', 'replace')
                        except OSError:
                            pass
                    notices.append(entry)
                if notices:
                    channels.setdefault(channel, {'status': 'pending'})['notices'] = notices
            # The daily report may run before the next progress notification.
            # The sealed notice tail is too short to recover all conflicts.
            current = db.execute('SELECT segment FROM continuous_log WHERE singleton=1').fetchone()
            if current and Path(current[0]).name == current[0]:
                from src.ops.maintenance_logs import conflict_summary
                summary = conflict_summary(folder / 'segments' / current[0])
                if summary:
                    channels.setdefault(TASK, {'status': 'pending'})['financial_conflicts'] = summary
    except sqlite3.Error:
        # Older workers and transient DB locks still have channel status.
        return


def priority_fds() -> tuple[int, ...]:
    return _priority_leases.get()


def _lock(name, flags):
    folder = _directory()
    folder.mkdir(parents=True, exist_ok=True)
    return portalocker.Lock(folder / (name + '.lock'), mode='a+', timeout=0,
                            flags=flags | portalocker.LOCK_NB)


@contextmanager
def priority_scope(task, *, wait=True):
    """Advertise a priority request for the lifetime of its execution lease."""
    if task not in _PRIORITY or priority_fds() or not enabled():
        yield
        return
    from .maintenance_gate import MaintenanceBusy

    folder = _directory()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'priority.lock').open('a+') as intent, (folder / 'compute.lock').open('a+') as gate:
        # Closing a descriptor instead of unlocking keeps an inherited
        # worker's lease valid even if its launcher exits unexpectedly.
        portalocker.lock(intent, portalocker.LOCK_SH)
        while True:
            try:
                portalocker.lock(gate, portalocker.LOCK_SH | portalocker.LOCK_NB)
                break
            except portalocker.LockException as exc:
                if not wait:
                    raise MaintenanceBusy('Waiting for a safe continuous-maintenance checkpoint') from exc
                time.sleep(.5)
        token = _priority_leases.set((intent.fileno(), gate.fileno()))
        try:
            yield
        finally:
            _priority_leases.reset(token)


def _yield_reason():
    from .autofix_store import Store, state_dir
    from .calendar_lanes import eligibility
    from .task_pause import paused

    store = Store(state_dir())
    if paused(store.directory):
        return None
    config = installed_config()
    if config:
        for key, name in store.scheduled():
            if name in _PRIORITY and name in config['tasks'] and eligibility(name, key, config)[0] == 'ready':
                return name
    try:
        with _lock('priority', portalocker.LOCK_EX):
            return None
    except portalocker.LockException:
        return 'daily, weekly or nightly maintenance'


def _system_request():
    from . import channels, git_handoff, install_request, priority
    from .autofix_store import Store, state_dir
    from .task_pause import paused

    installation = install_request.current()
    if (installation.get('phase') in {'draining', 'installing', 'repair_required'} or
            (installation.get('phase') == 'waiting' and installation.get('expires_at', 0) > time.time())):
        return 'watchdog installation'
    store = Store(state_dir())
    from .rollback_control import active, ROLLBACK_REASON

    if active(store.directory):
        return ROLLBACK_REASON
    if paused(store.directory):
        return 'scheduled tasks paused'
    git = priority.read(store)
    if git['phase'] in {'checkout', 'blocked'}:
        return 'Git verification'
    if paused(store.directory, scope='system'):
        return None
    for kind in ('patch', 'git'):
        try:
            request = json.loads((runtime_dir() / f'training-{kind}-request.json').read_text())
        except FileNotFoundError:
            continue
        if request.get('expires_at', 0) > time.time():
            return f'{kind} maintenance'
    if git['phase'] == 'draining':
        return 'Git verification'
    request = channels.request(store, 'git')
    # A durable request from an older updater may be a version upgrade even
    # after its short-lived training request has expired.
    from .upgrade_window import active as window_active
    if (request.get('phase') == 'waiting' and request.get('version_upgrade') is not False
            and ('window' not in request or window_active(request, time.time()))):
        return 'Git update'
    if git_handoff.ready_to_yield(store, runtime_dir()):
        return git_handoff.REQUEST
    return None


def _pulse(state):
    run = os.environ['LEARNDL_MANAGED_RUN']
    atomic_json(_directory() / f'checkpoint-{run}.json', {'checkpoint_at': time.time(), **state, 'monotonic': time.monotonic()})


class Checkpoint:
    def __init__(self):
        self.gate = _lock('compute', portalocker.LOCK_EX)
        self.acquired = False
        self.position = {}
        self.last_report = 0.
        self.last_probe = 0.
        self.last_log = float('-inf')
        self.log_position: tuple[object, ...] = ()
        self.checkpoints = 0
        self.lease_generation = 0
        self.work_progress: WorkProgress | None = None
        self.stage_reports: StageReports | None = None
        self.factor_replay_job: str | None = None
        self.last_replay_report = float('-inf')

    def __call__(self, **position):
        changed_scope = any(key in position and position[key] != self.position.get(key) for key in ('task', 'stage'))
        if changed_scope:
            self.work_progress = None
            self.position.pop('factor_replay_activity', None)
            self.last_replay_report = float('-inf')
        self.checkpoints += 1
        self.position.update(position)
        self.position.update(checkpoint_count=self.checkpoints, work_progress=self.work_progress)
        now = time.monotonic()
        if self.acquired and not changed_scope and now - self.last_probe < .5:
            return
        self.last_probe = now
        reached_at = time.time()
        self.position['checkpoint_at'] = reached_at
        if reason := _system_request():
            raise MaintenanceYield(reason)
        if self.position.get('task') == 'ht_master_backfill':
            from src.ops.history_control import held

            if held(_directory()):
                self.close()
                raise MaintenanceYield('Huatai operator hold')
        if self.acquired and self.position.get('task') == 'ht_master_backfill':
            from src.ops.financial_replay_admission import priority_requested
            from src.proj import PATH

            if priority_requested(PATH.lc_machine):
                self.close()
                raise MaintenanceYield('Huatai backfill yielded at a safe checkpoint for financial v4')
        reason = _yield_reason()
        if self.acquired and not reason:
            self._publish('running', reached_at)
            return
        self.close()
        while True:
            if reason := _system_request():
                raise MaintenanceYield(reason)
            reason = _yield_reason()
            if not reason:
                try:
                    self.gate.acquire()
                    self.lease_generation += 1
                    self.acquired = True
                except portalocker.LockException:
                    reason = 'priority work still holds the compute lease'
                else:
                    if not _yield_reason():
                        self._publish('running', reached_at, force=True)
                        return
                    self.close()
                    reason = 'priority work just became ready'
            self._publish('waiting', reached_at, reason=reason)
            time.sleep(2)

    def _publish(self, status, reached_at, *, reason=None, force=False):
        state = self.position | {'status': status, 'checkpoint_at': reached_at}
        if reason:
            state['reason'] = reason
        _pulse(state)
        now = time.monotonic()
        progress = self.work_progress
        location = (status, self.position.get('task'), self.position.get('stage'), reason)
        changed = location != self.log_position
        if changed or force or now - self.last_report >= 2:
            report(TASK, **state)
            self.last_report = now
        if changed or (status == 'running' and now - self.last_log >= 60):
            from src.proj import Logger

            task, stage, item = (self.position.get(key) for key in ('task', 'stage', 'item'))
            details = [status, task, stage, item, f'safe checkpoint #{self.checkpoints}']
            if progress:
                details.append(f'{progress["step"]}: {progress["done"]:,}/{progress["total"]:,} {progress["unit"]}')
                if progress['last_completed']:
                    details.append(f'last recorded {progress["last_completed"]}')
            if reason:
                details.append(reason)
            Logger.info('Maintenance progress | ' + ' | '.join(str(value) for value in details if value), vb_level=0)
            self.log_position = location
            self.last_log = now

    def record_publication(self, path: Path, staged: Path | None = None) -> None:
        """Allow an isolated checkpoint to record staged intent and completed publication."""

    def close(self):
        if self.acquired:
            self.gate.release()
            self.acquired = False

    def parallel_drain_requested(self) -> bool:
        """Probe priority without releasing the lease or advancing the watchdog."""
        return bool(_system_request() or _yield_reason())

    def parallel_lease_fd(self) -> int:
        """Keep the compute lock held if the coordinator dies before its children."""
        stream = self.gate.fh
        if stream is None:
            raise RuntimeError('Factor replay requires the active compute lease')
        return stream.fileno()

    def parallel_boundary(self, metrics: dict) -> None:
        """Report a boundary where all workers are parked and no writes are active."""
        self.checkpoints += 1
        reached_at = time.time()
        self.position.update(checkpoint_count=self.checkpoints, checkpoint_at=reached_at, factor_replay=metrics)
        self._publish('running', reached_at)

    def parallel_observation(self, workers: list[ReplayWorker], events: list[ReplayEvent], *, force=False) -> None:
        """Refresh worker diagnostics without refreshing the safe-checkpoint clock."""
        now = time.monotonic()
        if not force and now - self.last_replay_report < 2:
            return
        activity = dict(run=os.environ.get('LEARNDL_MANAGED_RUN'), workers=workers, events=events)
        self.position['factor_replay_activity'] = activity
        self.last_replay_report = now
        try:
            report(TASK, **(self.position | {'status': 'running'}))
        except (OSError, ValueError) as exc:
            from src.proj import Logger

            Logger.warning(f'Unable to report live factor replay activity: {exc}')

    def parallel_finished(self) -> None:
        if self.position.pop('factor_replay', None) is not None:
            self._publish('running', time.time(), force=True)

    def parallel_resume(self) -> None:
        self.last_probe = float('-inf')
        self()


def checkpoint():
    return Checkpoint()


def checkpoint_item(guard, item: str) -> None:
    if isinstance(guard, Checkpoint):
        guard(item=item)
    else:
        guard()


def show_progress(guard, step: str, done: int, total: int, unit: str, *, last_completed: str = '') -> None:
    """Record validated progress for the next safe heartbeat, without waiting or taking leases."""
    if isinstance(guard, Checkpoint):
        previous = guard.work_progress
        if not last_completed and previous and previous['step'] == step and done >= previous['done']:
            last_completed = previous['last_completed']
        guard.work_progress = WorkProgress(step=step, done=done, total=total, unit=unit,
                                          last_completed=last_completed)
        guard.position['work_progress'] = guard.work_progress


def expired_checkpoint(run):
    if run.get('task') != TASK or not run.get('checkpoint_started'):
        return False
    latest = read('checkpoint-' + run['id']).get('monotonic', run['checkpoint_started'])
    return time.monotonic() - latest >= LIMIT


def timeout_checkpoint(run_id: str) -> dict:
    """Keep the real checkpoint, with live diagnostics from the same run and stage."""
    last = read('checkpoint-' + run_id)
    try:
        live = read(TASK)
    except (OSError, ValueError):
        return last
    activity = live.get('factor_replay_activity')
    if (isinstance(activity, dict) and activity.get('run') == run_id
            and all(last.get(key) == live.get(key) for key in ('task', 'stage'))):
        return last | {'factor_replay_activity': activity}
    return last


def record_timeout(run):
    last = timeout_checkpoint(run['id'])
    report('quarantine', head=run['maintenance_head'], run=run['id'], checkpoint=last)
    report(TASK, **(last | {'status': 'stopped', 'reason': '15 minutes without a safe checkpoint',
                            'head': run['maintenance_head'], 'run': run['id']}))


def tick():
    """Run the installed one-shot supervisor. The timer owns idle polling."""
    from .maintenance_gate import MaintenanceBusy, permit
    from .process_scope import members
    from .run_store import RunStore
    from .runner import _run
    from src.ops import patch_admission
    from src.ops.maintenance_work import ready, finish_empty, reconcile_continuous

    config = installed_config()
    if not enabled(config):
        return 0
    try:
        with (_lock('supervisor', portalocker.LOCK_EX), permit(blocking=False, task_class='data', automatic=True),
              patch_admission.business_lease(runtime_dir()) as fd):
            commit = head()
            store = RunStore()
            quarantine = read('quarantine')
            if quarantine.get('head') == commit or any(
                    run.get('checkpoint_timeout') and run.get('maintenance_head') == commit
                    for run in store.owned(TASK)):
                return 0
            if quarantine:
                # A verified new revision clears the public stop state. The run
                # ledger keeps the old failure and notification independently.
                (_directory() / 'quarantine.json').unlink(missing_ok=True)
            active = [run for run in store.active() if run.get('task') == TASK]
            if any(run['phase'] == 'starting' or members(run) for run in active):
                return 0
            if reason := _system_request():
                _report_awaiting(reason)
                return 0
            try:
                reconcile_continuous(commit)
            except ValueError as exc:
                from src.ops.maintenance_work import failure
                failure(TASK, str(exc))
                return 0
            remaining = ready(TASK)
            if not remaining:
                finish_empty(TASK)
                return 0
            if reason := _system_request() or _yield_reason():
                _report_awaiting(reason)
                return 0
            if not any(delay <= time.time() for delay in remaining.values()):
                return 0
            result = _run(TASK, code_fd=fd, config_snapshot=config, maintenance_head=commit)
            # The run ledger and notification outbox own task failures.
            if result.code not in (0, 75) and read('quarantine').get('head') != commit and read(TASK).get('status') != 'error':
                from src.ops.maintenance_work import failure
                failure(TASK, result.reason or f'Business process returned {result.code}')
    except (MaintenanceBusy, patch_admission.CodeBusy) as exc:
        _report_awaiting(str(exc))
    except portalocker.LockException:
        pass
    return 0
