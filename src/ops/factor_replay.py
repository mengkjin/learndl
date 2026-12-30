"""Schedule continuous factor calculations by weighted contiguous trading dates."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import groupby
import math
from multiprocessing.connection import Connection, wait
import os
import re
import socket
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic, time_ns
from typing import BinaryIO

import psutil

from src.ops.factor_replay_worker import Activity, DayTiming, Profile, ReplayIdentity, Value, replay_identity
from src.ops.financial_replay_admission import REPLAY_GENERATION_ENV
from src.ops.scheduling.data_maintenance import Checkpoint, MaintenanceYield, ReplayEvent, ReplayWorker
from src.proj import Logger, MACHINE, PATH
from src.res.factor.calculator import FactorCalculator
from src.res.factor.calculator.factor_families import factor_family
from src.res.factor.calculator.family_timings import FamilyTimings, TimingKey, TimingSample
from src.shared.resource.memory import available_bytes

__all__ = ['parallel_values', 'partition_dates', 'worker_limit']

_PROFILE_LIMITS: dict[Profile, int] = {
    'financial': 4, 'formula': 4, 'formula_minute': 2, 'minute': 2, 'correlations': 2, 'umr': 2, 'holding': 2,
}
_MINUTE = frozenset(('minute', 'correlations', 'formula_minute'))
_GIB = 1 << 30
_BUDGET_SECONDS = 10.0
_FINANCIAL_BARRIER_SECONDS = 60.0
_ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
_LOGGER_ALERT = re.compile(r'\|(WARNING|ERROR|CRITICAL)\s*\|\s*:\s*(.*)')
_STDOUT_ALERT = re.compile(r'^\s*(?:-->\s*)?(Caution|RedAlert|Emergent)\s*:\s*(.*)')
_ALERT_LEVELS = {'Caution': 'warning', 'RedAlert': 'error', 'Emergent': 'critical'}


def _recent_event(pid: int, level: str, message: str, *, day: int | None = None, factor: str = '') -> ReplayEvent:
    summary = ' '.join(_ANSI.sub('', message).split())
    if len(summary) > 400:
        summary = summary[:399] + '…'
    return ReplayEvent(pid=pid, level=level, message=summary, date=day, factor=factor)


def partition_dates(weights: Mapping[int, float], workers: int) -> list[tuple[int, ...]]:
    """Minimize the maximum estimated work across nonempty contiguous ranges."""
    if workers < 1:
        raise ValueError('At least one worker is required')
    days = sorted(weights)
    costs = [weights[day] for day in days]
    if any(not math.isfinite(weight) or weight <= 0 for weight in costs):
        raise ValueError('Date weights must be positive and finite')
    if not days:
        return []
    workers = min(workers, len(days))

    def ranges(limit: float) -> list[tuple[int, ...]]:
        result = []
        start = 0
        total = 0.0
        for index, weight in enumerate(costs):
            seeds_left = workers - len(result) - 1
            if index > start and (total + weight > limit or len(days) - index == seeds_left):
                result.append(tuple(days[start:index]))
                start = index
                total = 0.0
            total += weight
        result.append(tuple(days[start:]))
        return result

    lower, upper = max(costs), sum(costs)
    for _ in range(48):
        middle = (lower + upper) * 0.5
        if len(ranges(middle)) > workers:
            lower = middle
        else:
            upper = middle
    return ranges(upper)


def _settings(guard: Checkpoint) -> dict:
    """Apply the exact job revision's overrides at admission and on pool resizing."""
    settings = MACHINE.preference('factor', 'maintenance_replay', default={})
    reports = guard.stage_reports
    key = guard.factor_replay_job
    if reports is not None and reports.job.identity == guard.position.get('task'):
        key = reports.job.key
    return settings | settings.get('jobs', {}).get(key, {})


def _training_active() -> bool:
    from src.ops.scheduling.run_store import RunStore

    return any((run.get('training_priority') or run.get('owner') == 'idle_worklist')
               and run['phase'] in ('starting', 'running', 'terminating')
               for run in RunStore().active())


def _limit(profile: Profile, settings: dict, peak: int, resident: int = 0) -> int:
    # available_bytes already reflects cgroup headroom. Include the memory
    # already occupied by the workers when sizing their replacement pool.
    memory = available_bytes()
    fraction = float(settings.get('reserve_memory_ratio', .25))
    headroom = int((memory + resident) * (1 - fraction))
    affinity = getattr(os, 'sched_getaffinity', None)
    cpus = len(affinity(0)) if affinity is not None else MACHINE.cpu_count
    threads = max(1, int(settings.get('threads_per_worker', 1)))
    limit = min(int(settings.get('max_workers', 4)), int(settings.get('profiles', {}).get(profile, _PROFILE_LIMITS[profile])),
                _PROFILE_LIMITS[profile], (cpus - int(settings.get('reserve_cpu_cores', 4))) // threads, headroom // peak)
    if limit > 1 and _training_active():
        limit = min(limit, int(settings.get('max_workers_during_training', 2)))
    return max(1, limit)


def _peak_estimate(profile: Profile) -> int:
    return (4 if profile in _MINUTE else 2) * _GIB


def worker_limit(guard: object, profile: Profile, days: int) -> int:
    """Return the live cap for managed continuous stages and one for other callers."""
    if (days < 2 or os.name != 'posix' or not isinstance(guard, Checkpoint)
            or not guard.acquired or not (os.environ.get('LEARNDL_MANAGED_RUN')
                                          or os.environ.get(REPLAY_GENERATION_ENV))):
        return 1
    settings = _settings(guard)
    if not settings.get('enabled', False):
        return 1
    return min(days, _limit(profile, settings, _peak_estimate(profile)))


class _Weights:
    def __init__(self, history: FamilyTimings, identity: str, pending: Mapping[int, Sequence[str]]):
        self.history = history
        self.identity = identity
        self.replay = history.replay_estimates(identity)
        distinct = dict.fromkeys(name for names in pending.values() for name in names)
        self.factors = {name: FactorCalculator.get(name).level for name in distinct}
        levels = set(self.factors.values())
        self.daily = {}
        for level in levels:
            singles = {family.fingerprint for name, calc in FactorCalculator.registry.items()
                       if calc.meta_type == 'stock' and calc.level == level
                       and len((family := factor_family(name)).members) == 1}
            self.daily[level] = (history.estimates(level, 'process', singles), history.estimates(level, 'serial', singles))

    def shared(self, kind: str) -> float:
        return self.replay.get((kind, '', '', ()), 0.0)

    def values(self, pending: Mapping[int, Iterable[str]]) -> tuple[dict[int, float], float]:
        weights = {}
        estimated: dict[tuple[str, ...], tuple[float, int]] = {}
        matched = total = 0
        for day, members in pending.items():
            names = tuple(members)
            if names in estimated:
                weights[day], hits = estimated[names]
                total += len(names)
                matched += hits
                continue
            seconds = self.shared('shared')
            hits = 0
            for family, group in groupby(names, factor_family):
                selected = tuple(sorted(group))
                level = self.factors[selected[0]]
                process, serial = self.daily[level]
                key = (family.fingerprint, selected)
                sample = self.replay.get(('family', level, *key))
                if sample is None:
                    sample = self.replay.get(('cold_family', level, *key), process[0].get(key, serial[0].get(key)))
                if sample is not None:
                    hits += len(selected)
                    seconds += sample
                else:
                    seconds += (process[1] if process[0] else serial[1]) * len(selected)
            weights[day] = max(.000001, seconds)
            estimated[names] = weights[day], hits
            total += len(names)
            matched += hits
        return weights, matched / total if total else 0.0


@dataclass
class _Worker:
    process: subprocess.Popen
    connection: Connection
    log: BinaryIO
    dates: deque[int]
    events: deque[ReplayEvent]
    next_ack: bool = False
    parked: bool = False
    day: int | None = None
    first_day: int | None = None
    last_day: int | None = None
    current_day: int | None = None
    log_offset: int = 0
    log_tail: bytes = b''
    publication: float = 0.
    peak: int = 0
    activity: Activity | None = None

    def __post_init__(self) -> None:
        self.first_day, self.last_day = self.dates[0], self.dates[-1]

    def observed(self) -> ReplayWorker:
        activity = self.activity
        phase = ('failed' if activity and activity.error else 'parked' if self.parked
                 else activity.phase if activity else 'starting')
        return ReplayWorker(pid=self.process.pid, phase=phase, date=self.day, factor=activity.name if activity else '')

    def _log_lines(self, lines: list[bytes]) -> None:
        prefix = f'[replay worker {self.process.pid}] '
        output = []
        for line in lines:
            rendered = line.decode('utf-8', 'replace')
            output.append(prefix + rendered)
            clean = _ANSI.sub('', rendered)
            if match := _LOGGER_ALERT.search(clean):
                self.events.append(_recent_event(self.process.pid, match[1].lower(), match[2]))
            elif match := _STDOUT_ALERT.match(clean):
                self.events.append(_recent_event(self.process.pid, _ALERT_LEVELS[match[1]], match[2]))
            elif 'Financial PIT conflict ' in clean:
                self.events.append(_recent_event(self.process.pid, 'warning', clean))
        if output:
            Logger.stdout('\n'.join(output), vb_level=0)

    def logs(self, *, final: bool = False) -> None:
        while chunk := os.pread(self.log.fileno(), 65536, self.log_offset):
            self.log_offset += len(chunk)
            lines = (self.log_tail + chunk).split(b'\n')
            self.log_tail = lines.pop()
            self._log_lines(lines)
            if not final:
                break
        if final and self.log_tail:
            self._log_lines([self.log_tail])
            self.log_tail = b''

    def resident(self) -> int:
        try:
            return psutil.Process(self.process.pid).memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0

    def close(self) -> None:
        self.connection.close()
        try:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.logs(final=True)
            self.log.close()


def _launch(guard: Checkpoint, profile: Profile, dates: Sequence[int], threads: int,
            events: deque[ReplayEvent]) -> _Worker:
    from src.data.loader.financial_data import uses_legacy_financial_inputs

    legacy_financial_inputs = profile == 'financial' and uses_legacy_financial_inputs()
    log = TemporaryFile()
    parent, child = socket.socketpair()
    try:
        with parent, child:
            env = os.environ.copy()
            for name in ('POLARS_MAX_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                         'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
                env[name] = str(threads)
            command = [sys.executable, '-u', '-c',
                       'import sys; from src.ops.factor_replay_worker import run_worker; '
                       'run_worker(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), legacy_financial_inputs=sys.argv[4]=="1")',
                       str(child.fileno()), profile, str(threads), str(int(legacy_financial_inputs))]
            process = subprocess.Popen(command, cwd=PATH.main, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=(child.fileno(), guard.parallel_lease_fd()))
            return _Worker(process, Connection(parent.detach()), log, deque(dates), events)
    except BaseException:
        log.close()
        raise


def _steal(worker: _Worker, workers: list[_Worker], weights: dict[int, float], minimum: int, warmup: float) -> bool:
    donor = max(workers, key=lambda item: sum(weights[day] for day in item.dates))
    if len(donor.dates) < 2 * minimum:
        return False
    days = list(donor.dates)
    before, after = partition_dates({day: weights[day] for day in days}, 2)
    if min(len(before), len(after)) < minimum or sum(weights[day] for day in after) <= 2 * warmup:
        return False
    donor.dates = deque(before)
    donor.last_day = before[-1]
    worker.dates = deque(after)
    worker.first_day, worker.last_day = after[0], after[-1]
    return True


def _metric_sample(seconds: float) -> TimingSample:
    return TimingSample(TimingKey('', 'process', '', ()), seconds, time_ns())


def _admitted_identity(profile: Profile) -> ReplayIdentity:
    from src.ops.scheduling.run_store import RunStore

    identity = replay_identity(profile)
    run_id = os.environ.get('LEARNDL_MANAGED_RUN')
    if run_id:
        run = RunStore().get(run_id)
        launch = run.get('launch') or {}
        if (not identity.commit or identity.dirty is not False or launch.get('dirty') is not False
                or identity.commit != run.get('maintenance_head') or identity.commit != launch.get('commit')):
            raise MaintenanceYield('Replay checkout differs from the admitted maintenance launch')
    return identity


def _memory_budget(pool: Sequence[_Worker], profile: Profile, settings: dict, peak: int) -> tuple[int, int]:
    resident = 0
    for worker in pool:
        size = worker.resident()
        resident += size
        worker.peak = max(worker.peak, size)
        peak = max(peak, worker.peak)
    return peak, _limit(profile, settings, peak, resident)


def parallel_values(
    guard: Checkpoint, profile: Profile, pending: Mapping[int, Sequence[str]], workers: int,
    publish: Callable[[Value], bool], *, ready: Callable[[int, str], bool] | None = None,
) -> None:
    """Run a parallel stage and publish one value at a time in the coordinator.

    The caller owns every durable receipt. A worker sends one value and waits
    for acknowledgement before it can begin the next. Dates left after a drain
    are rebuilt from the items not yet handled in this invocation.
    """
    settings = _settings(guard)
    threads = max(1, int(settings.get('threads_per_worker', 1)))
    scope = '/'.join(str(guard.position.get(key, '')) for key in ('task', 'stage'))
    history = FamilyTimings()
    identity = f'{scope}/{profile}/process/{threads}'
    estimator = _Weights(history, identity, pending)
    remaining = {day: dict.fromkeys(names) for day, names in pending.items() if names}
    peak = _peak_estimate(profile)
    count = splits = 0
    started = monotonic()
    publish_seconds = 0.0
    minimum = 40 if profile in _MINUTE else 10
    recent_events: deque[ReplayEvent] = deque(maxlen=8)
    expected = _admitted_identity(profile)
    while remaining:
        weights, coverage = estimator.values(remaining)
        ranges = partition_dates(weights, workers)
        Logger.info(f'Factor replay | {scope} | {len(ranges)} workers | timing coverage {coverage:.0%} | '
                    f'ranges {[(days[0], days[-1], round(sum(weights[d] for d in days), 1)) for days in ranges]}',
                    vb_level=0)
        pool: list[_Worker] = []
        samples: list[tuple[str, TimingSample]] = []
        drain = resize = False
        drain_at = 0.0
        interval = _FINANCIAL_BARRIER_SECONDS if profile == 'financial' else _BUDGET_SECONDS
        barrier_at = monotonic() + interval
        budget_at = monotonic() + _BUDGET_SECONDS
        next_probe = 0.0
        with ExitStack() as stack:
            stack.callback(guard.parallel_finished)
            stack.callback(lambda: guard.parallel_observation([], list(recent_events), force=True))
            for days in ranges:
                worker = _launch(guard, profile, days, threads, recent_events)
                stack.callback(worker.close)
                pool.append(worker)
            starting = len(pool)
            channels = {worker.connection.fileno(): worker for worker in pool}
            while True:
                now = monotonic()
                if now >= next_probe:
                    if not drain and guard.parallel_drain_requested():
                        drain = True
                        drain_at = now
                    next_probe = now + .5
                    for worker in pool:
                        worker.logs()
                    guard.parallel_observation([worker.observed() for worker in pool], list(recent_events))
                finished = not remaining and all(worker.day is None for worker in pool)
                # Sample headroom without stopping unrelated ranges behind a long factor.
                # Only the all-parked path below advances the safe checkpoint.
                if now >= budget_at and now < barrier_at and not (drain or finished):
                    peak, budget = _memory_budget(pool, profile, settings, peak)
                    budget_at = now + _BUDGET_SECONDS
                    if budget < len(pool) or (budget > len(pool) and len(remaining) >= 2 * minimum):
                        barrier_at = now
                barrier = drain or now >= barrier_at or finished
                if barrier and all(worker.parked for worker in pool):
                    peak, budget = _memory_budget(pool, profile, settings, peak)
                    memory = sum(worker.peak for worker in pool)
                    remaining_by_worker = [
                        sum(weights[d] for d in worker.dates) + weights.get(worker.day or 0, 0)
                        for worker in pool
                    ]
                    publish_estimate = estimator.shared('publish') * len(remaining)
                    summary = dict(workers=len(pool), limit=budget, coverage=coverage, splits=splits,
                                   elapsed=round(now - started, 2), completed=count, peak_bytes=memory,
                                   throughput=count / max(now - started, .001),
                                   publish_seconds=round(publish_seconds, 2),
                                   remaining_seconds=max(max(remaining_by_worker), publish_estimate),
                                   ranges=[dict(first=w.first_day, last=w.last_day, date=w.current_day,
                                                remaining_seconds=seconds)
                                           for w, seconds in zip(pool, remaining_by_worker, strict=True)])
                    for worker in pool:
                        worker.logs()
                    history.record_replay(identity, samples)
                    samples.clear()
                    guard.parallel_boundary(summary)
                    Logger.info(f'Factor replay progress | {scope} | {summary}', vb_level=2)
                    resize = bool(remaining) and (budget < len(pool)
                                                  or (budget > len(pool) and len(remaining) >= 2 * minimum))
                    if drain or resize or finished:
                        break
                    estimator.replay = history.replay_estimates(identity)
                    weights, coverage = estimator.values(remaining)
                    barrier_at = monotonic() + interval
                    budget_at = monotonic() + _BUDGET_SECONDS
                    barrier = False
                if not barrier and not starting:
                    for worker in pool:
                        if not worker.parked:
                            continue
                        if worker.next_ack:
                            worker.connection.send(True)
                            worker.parked = False
                            continue
                        if not worker.dates and monotonic() > barrier_at - interval + 1:
                            warmup = estimator.shared('cold') or sum(weights.values()) / max(len(weights), 1) * minimum
                            if settings.get('dynamic_rebalance', True) and _steal(worker, pool, weights, minimum, warmup):
                                splits += 1
                        if worker.dates:
                            day = worker.dates.popleft()
                            names = tuple(name for name in remaining[day] if ready is None or ready(day, name))
                            if not names:
                                del remaining[day]
                                continue
                            remaining[day] = dict.fromkeys(names)
                            worker.day = worker.current_day = day
                            worker.activity = Activity('preparing', day)
                            worker.connection.send((day, names))
                            worker.parked = False
                busy = [worker.connection.fileno() for worker in pool if not worker.parked]
                for descriptor in wait(busy, timeout=.1) if busy else ():
                    assert isinstance(descriptor, int)
                    worker = channels[descriptor]
                    try:
                        event = worker.connection.recv()
                    except (EOFError, ConnectionError) as exc:
                        worker.logs()
                        activity = worker.activity
                        name = activity.name if activity else ''
                        detail = activity.error if activity and activity.error else 'No result received'
                        location = '/'.join(x for x in (name, str(worker.day) if worker.day else '') if x)
                        message = f'Factor replay worker {worker.process.pid} exited at {location or "startup"}: {detail}'
                        recent_events.append(_recent_event(worker.process.pid, 'error', detail, day=worker.day, factor=name))
                        Logger.error(message)
                        raise RuntimeError(message) from exc
                    if isinstance(event, Activity):
                        worker.activity = event
                        continue
                    worker.parked = True
                    worker.next_ack = False
                    if isinstance(event, ReplayIdentity):
                        if event != expected:
                            raise MaintenanceYield(f'Replay launch changed: expected {expected}, received {event}')
                        starting -= 1
                    elif isinstance(event, Value):
                        if worker.day != event.day or event.name not in remaining.get(event.day, ()):
                            raise RuntimeError(f'Unexpected factor replay result {event.name}/{event.day}')
                        if event.error:
                            recent_events.append(_recent_event(worker.process.pid, 'warning', event.error,
                                                               day=event.day, factor=event.name))
                            Logger.warning(f'[replay worker {worker.process.pid}] {event.name}/{event.day}: {event.error}')
                        # The unbuffered worker is waiting for our ACK. Drain every
                        # complete line before making its receipt durable.
                        worker.logs(final=True)
                        step = monotonic()
                        success = publish(event)
                        guard.position['item'] = f'{event.name}/{event.day}'
                        elapsed = monotonic() - step
                        publish_seconds += elapsed
                        worker.publication += elapsed
                        if success:
                            count += 1
                        del remaining[event.day][event.name]
                        if not remaining[event.day]:
                            del remaining[event.day]
                        worker.next_ack = True
                    elif isinstance(event, DayTiming):
                        peak = max(peak, event.peak_bytes)
                        worker.peak = max(worker.peak, event.peak_bytes)
                        kind = 'cold_family' if event.cold else 'family'
                        samples.extend((kind, sample) for sample in event.families)
                        if event.families:
                            samples.extend([
                                ('cold' if event.cold else 'shared', _metric_sample(event.shared_seconds)),
                                ('date', _metric_sample(event.elapsed_seconds)),
                                ('publish', _metric_sample(worker.publication)),
                            ])
                        worker.publication = 0.0
                        worker.day = None
                        worker.activity = None
                    elif event is None:
                        worker.next_ack = True
                    else:
                        raise RuntimeError(f'Unexpected factor replay worker message {event!r}')
                if not busy and remaining and not barrier and not any(worker.dates for worker in pool):
                    raise RuntimeError('Factor replay has unassigned work')
            for worker in pool:
                worker.connection.send(None)
        if drain:
            Logger.info(f'Factor replay drained | {scope} | {monotonic() - drain_at:.2f}s', vb_level=0)
            guard.parallel_resume()
            from src.data.loader import DATAVENDOR

            DATAVENDOR.clear_all()
        if not remaining:
            break
        if resize or drain:
            workers = max(1, min(len(remaining), _limit(profile, settings, peak)))
