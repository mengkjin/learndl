"""Attribute the server observation to verified runs and publish bounded GPU history."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from contextlib import closing
import json
import os
import re
from pathlib import Path
import sqlite3
from stat import S_ISREG
import subprocess
import time
from threading import Lock
from typing import TypedDict

import psutil

from src.automation.artifact_exchange.share import RUNTIME_STATE
from src.automation.console import logger
from src.shared.file_ops import real_tree
from src.shared.resource.gpu_ledger import DAY, HOUR, Observation, Ledger, day_start, decode_window, Window
from src.shared.resource.host import ResourceSnapshot

from .runtime import boot_id, in_run_scope

__all__ = ['collect_gpu_time', 'gpu_history', 'export_gpu_history', 'restore_gpu_history', 'record_training_phase']

_SCHEMA = 1
_LIMIT = 2 * 1024 * 1024
_MAX_DEVICES = 16
_HOST_REASONS = {'driver_error', 'driver_missing', 'driver_timeout', 'permission_denied', 'device_missing'}
_DAY_CACHE_LIMIT = 96
_day_lock = Lock()
_STAGES = {'loading': 'load', 'load': 'load', 'fit': 'fit', 'train': 'fit',
           'test': 'evaluate', 'evaluate': 'evaluate', 'validation': 'evaluate',
           'predict': 'evaluate', 'save': 'save', 'saving': 'save', 'data': 'load', 'reports': 'save'}


class _Run(TypedDict):
    id: str
    scope: dict
    stage: str


def _processes() -> tuple[dict[str, set[int]], bool, float]:
    started = time.time()
    try:
        output = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}, False, started
    mapping: defaultdict[str, set[int]] = defaultdict(set)
    lines = output.splitlines()
    if len(lines) > 512:
        return {}, False, started
    for line in lines:
        if not line.strip():
            continue
        card, sep, pid = line.partition(',')
        pid = pid.strip()
        if (not sep or not card.strip().startswith('GPU-') or not pid.isascii()
                or not pid.isdecimal() or len(pid) > 9 or int(pid) < 1):
            return {}, False, started
        mapping[card.strip()].add(int(pid))
    return dict(mapping), True, started


def _runs(path: Path, boot: str) -> list[_Run]:
    try:
        with closing(sqlite3.connect(real_tree(path).as_uri() + '?mode=ro', uri=True, timeout=0.05)) as db:
            rows = db.execute("""SELECT runs.id, runs.data, run_evidence.data
                FROM runs LEFT JOIN run_evidence ON run_evidence.run_id=runs.id
                WHERE json_extract(runs.data, '$.phase') IN ('running','terminating','finalizing')
                AND EXISTS (SELECT 1 FROM task_links WHERE task_links.run_id=runs.id) LIMIT 257""").fetchall()
        if len(rows) > 256:
            return []
        result: list[_Run] = []
        for identity, data, evidence in rows:
            scope = json.loads(data)
            progress = json.loads(evidence) if evidence else {}
            if (isinstance(scope, dict) and isinstance(identity, str) and re.fullmatch(r'[0-9a-f]{32}', identity)
                    and scope.get('boot_id') == boot and type(scope.get('pid')) is int
                    and type(scope.get('uid')) is int and type(scope.get('process_created')) in (int, float)):
                stage = progress.get('training_stage', progress.get('update_phase')) if isinstance(progress, dict) else None
                result.append({'id': identity, 'scope': scope, 'stage': _STAGES.get(str(stage), '')})
        return result
    except (OSError, ValueError, sqlite3.Error):
        return []


def _owner(pid: int, runs: list[_Run], started: float) -> _Run | None:
    try:
        observed = psutil.Process(pid)
        birth = observed.create_time()
        if birth > started or observed.status() == psutil.STATUS_ZOMBIE:
            return None
        uid, group = observed.uids().real, os.getpgid(pid)
        matches = []
        for run in runs:
            scope = run['scope']
            if uid != scope['uid'] or birth < scope['process_created'] - .01 or pid == scope.get('runner_pid'):
                continue
            try:
                root = psutil.Process(scope['pid'])
                if (abs(root.create_time() - scope['process_created']) <= .01 and root.uids().real == uid
                        and group == os.getpgid(root.pid) and in_run_scope(pid, scope)):
                    matches.append(run)
            except (OSError, psutil.Error):
                continue
        if len(matches) == 1 and psutil.Process(pid).create_time() == birth:
            return matches[0]
    except (OSError, psutil.Error):
        pass
    return None


def _eligible(runtime: Path, evidence: object, resource: ResourceSnapshot, at: int) -> str | None:
    """Bind an explicitly admitted waiting request to the GPU checked by its scheduler."""
    if not isinstance(evidence, dict):
        return None
    queued, version, visible, checked = (evidence.get(key) for key in ('queued_id', 'version', 'cuda_visible', 'checked_at'))
    if (not isinstance(queued, str) or not isinstance(version, str) or not isinstance(visible, str)
            or not isinstance(checked, (int, float)) or not 0 <= at - checked <= 30):
        return None
    cards = [gpu.uuid for gpu in resource.gpus if gpu.uuid and
             (gpu.index == visible or visible.startswith('GPU-') and gpu.uuid.startswith(visible))]
    if len(cards) != 1:
        return None
    try:
        db_path = real_tree(runtime / 'scheduling' / 'runs.sqlite')
        with closing(sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True, timeout=0.05)) as db:
            row = db.execute('SELECT data FROM runs WHERE id=?', (queued,)).fetchone()
        run = json.loads(row[0]) if row else {}
        if (isinstance(run, dict) and run.get('phase') == 'queued' and run.get('version') == version
                and not run.get('blocked_by') and not run.get('suppress_auto_recovery')):
            return cards[0]
    except (OSError, ValueError, sqlite3.Error):
        return None
    return None


def record_training_phase(phase: str) -> None:
    """Best-effort annotation at the trainer's existing phase transition."""
    identity = os.environ.get('LEARNDL_MANAGED_RUN')
    if not identity:
        return
    from .config import runtime_dir

    try:
        directory = runtime_dir()
        if (directory.parent / 'gpu_time' / 'disabled').is_file():
            return
        path = real_tree(directory / 'runs.sqlite')
        with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=0.05)) as db, db:
            db.execute("""INSERT INTO run_evidence SELECT id,json_object('training_stage', ?) FROM runs
                WHERE id=? AND json_extract(data, '$.pid')=? AND json_extract(data, '$.phase')='running'
                ON CONFLICT(run_id) DO UPDATE SET data=json_set(run_evidence.data, '$.training_stage', ?)""",
                       (phase, identity, os.getpid(), phase))
    except (OSError, ValueError, sqlite3.Error):
        pass


def _publish(ledger: Ledger, folder: Path, host: str, at: int, error: str) -> None:
    for day in ledger.pending_days():
        rows = ledger.windows(day, day + DAY)
        packet = {'schema': _SCHEMA, 'host': host, 'day': day, 'rows': rows}
        RUNTIME_STATE.publish_json(folder / f'{day}.json', packet)
        ledger.mark_published(day, rows)
    rows, trace = ledger.recent(at)
    RUNTIME_STATE.publish_json(folder / 'recent.json', {'schema': _SCHEMA, 'host': host, 'at': at,
                                                      'rows': rows, 'trace': trace, 'error': error})


def collect_gpu_time(resource: ResourceSnapshot, runtime: Path, folder: Path | None, host: str, *,
                     evidence: object = None) -> bool:
    """Use existing metrics once, and up to one device-wide process query."""
    try:
        storage = real_tree(runtime / 'gpu_time')
        if (storage / 'disabled').is_file():
            return False
        boot = boot_id()
        if not boot:
            return False
        at = int(resource.sampled_at)
        tick = resource.sampled_monotonic if resource.sampled_monotonic is not None else time.monotonic()
        cards = [gpu for gpu in resource.gpus if gpu.uuid and gpu.uuid.startswith('GPU-')
                 and gpu.index.isascii() and gpu.index.isdecimal() and len(gpu.index) <= 3][:_MAX_DEVICES]
        procs, observed, started = _processes() if cards else ({}, False, 0.0)
        runs = _runs(runtime / 'scheduling' / 'runs.sqlite', boot) if any(procs.values()) else []
        owners = {pid: _owner(pid, runs, min(started, resource.sampled_at)) for group in procs.values() for pid in group}
        ready = _eligible(runtime, evidence, resource, at)
        draws = []
        for gpu in cards:
            uuid = gpu.uuid
            assert uuid
            pids = procs.get(uuid, set())
            known = {run['id']: run['stage'] for pid in pids if (run := owners[pid]) is not None}
            reason = ''
            if gpu.utilization is None:
                classification, reason = 'unknown', 'metrics_unavailable'
            elif not observed:
                classification, reason = 'unknown', 'processes_unavailable'
            elif not pids:
                classification = 'idle'
            elif any(owners[pid] is None for pid in pids):
                classification, reason = 'unknown', 'unverified_process'
            else:
                classification = 'single' if len(known) == 1 else 'shared'
            stage = next(iter(known.values())) if classification == 'single' else ''
            draws.append(Observation(at, tick, boot, uuid, int(gpu.index), gpu.utilization, gpu.used_mib,
                              classification, tuple(sorted(known)), reason, stage, uuid == ready,
                              gpu.total_mib, gpu.watts, gpu.temperature))
        ledger = Ledger(storage / 'ledger.sqlite', source_host=host)
        ledger.record(draws, at=at, monotonic=tick, boot=boot,
                      absent_reason=resource.gpu_error or 'device_missing')
        if folder is not None:
            _publish(ledger, folder, host, at, resource.gpu_error or ('' if cards else 'device_missing'))
        return True
    except (OSError, ValueError, sqlite3.Error, RuntimeError, psutil.Error) as exc:
        # Remote publisher workers are short-lived. Use the sampling clock for a
        # warning window that also works when SQLite cannot write a marker.
        if int(resource.sampled_at) % 300 < 30:
            logger.warning('GPU time ledger skipped: %s', type(exc).__name__)
        return False


def _packet(path: Path, host: str) -> Mapping:
    try:
        path = real_tree(path)
        if not S_ISREG(path.stat(follow_symlinks=False).st_mode):
            return {}
        with path.open('rb') as stream:
            raw = stream.read(_LIMIT + 1)
        if len(raw) <= _LIMIT:
            value = json.loads(raw)
            if isinstance(value, dict) and value.get('schema') == _SCHEMA and value.get('host') == host:
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def export_gpu_history(runtime: Path, host: str, start: int, end: int) -> dict:
    """Export the source host's sealed hours and days without observation records."""
    rows = Ledger(runtime / 'gpu_time' / 'ledger.sqlite', source_host=host).windows(start, end)
    return {'schema': _SCHEMA, 'host': host, 'rows': rows}


def restore_gpu_history(runtime: Path, host: str, value: object) -> int:
    """Restore one host's versioned summaries independently from the observation ledger."""
    if (not isinstance(value, dict) or value.get('schema') != _SCHEMA
            or value.get('host') != host or not isinstance(value.get('rows'), list)):
        raise ValueError('GPU history package does not match host or format')
    rows = [decode_window(row) for row in value['rows']]
    if any(row is None for row in rows):
        raise ValueError('GPU history package contains an invalid summary')
    return Ledger(runtime / 'gpu_time' / 'ledger.sqlite', source_host=host).restore(row for row in rows if row is not None)


class _Day(TypedDict):
    signature: tuple[int, int, int, int] | None
    windows: dict[tuple[str, int, int], Window]


_days: OrderedDict[tuple[Path, str], _Day] = OrderedDict()


def _day_windows(path: Path, host: str, day: int) -> list[Window]:
    """Keep valid revisions when an older or incomplete synchronized shard arrives."""
    key = (path, host)
    try:
        info = path.stat(follow_symlinks=False)
        signature = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
    except OSError:
        signature = None
    with _day_lock:
        cached = _days.get(key)
        if cached is None or cached['signature'] != signature:
            previous = cached['windows'] if cached is not None else {}
            packet = _packet(path, host) if signature is not None else {}
            rows = packet.get('rows')
            if packet.get('day') == day and isinstance(rows, list):
                for row in rows:
                    checked = decode_window(row)
                    if checked and day <= checked['start'] < checked['end'] <= day + DAY:
                        identity = checked['uuid'], checked['start'], checked['end']
                        old = previous.get(identity)
                        if old is None or old['revision'] < checked['revision']:
                            previous[identity] = checked
            if not previous:
                return []
            updated: _Day = {'signature': signature, 'windows': previous}
            _days[key] = updated
            cached = updated
        _days.move_to_end(key)
        if len(_days) > _DAY_CACHE_LIMIT:
            _days.popitem(last=False)
        return list(cached['windows'].values())


def gpu_history(folder: Path, host: str, days: int, *, now: int, guest: bool, device: str = '') -> dict:
    """Read a bounded horizon from replicated daily files and the rolling snapshot."""
    if days not in (1, 7, 30):
        raise ValueError('Unsupported GPU history horizon')
    # Compare exact whole-hour horizons. Show the partial hour in the live trace.
    end = now // HOUR * HOUR
    start = end - days * DAY
    slots: dict[tuple[str, int, int], Window] = {}
    recent = _packet(folder / 'recent.json', host)
    captured = recent.get('at')
    if type(captured) is not int or not 0 < captured <= now + 10:
        recent = {}
        captured = None
    for day in range(day_start(start), day_start(now) + DAY, DAY):
        for item in _day_windows(folder / f'{day}.json', host, day):
            slots[(item['uuid'], item['start'], item['end'])] = item
    for row in recent.get('rows', []) if isinstance(recent.get('rows'), list) else []:
        checked = decode_window(row)
        if checked and checked['end'] - checked['start'] == HOUR and checked['start'] <= now:
            slots.setdefault((checked['uuid'], checked['start'], checked['end']), checked)
    ordered = sorted(slots.values(), key=lambda row: (row['start'], row['end'], row['uuid']))
    devices = {item['uuid']: item['index'] for item in ordered if start <= item['start'] <= now}
    selected = device if device in devices else min(devices, key=lambda uuid: (devices[uuid], uuid), default=None)
    rows = [{**item, 'run_seconds': {} if guest else item['run_seconds']}
            for item in ordered if item['uuid'] == selected and start <= item['start'] < item['end'] <= end]
    trace = []
    if isinstance(recent.get('trace'), list):
        for entry in recent['trace'][:1024]:
            if not isinstance(entry, dict) or not isinstance(entry.get('uuid'), str) or entry['uuid'] != selected:
                continue
            moment = entry.get('at')
            if type(moment) is not int or not now - 900 <= moment <= now:
                continue
            visible = {'uuid': entry['uuid'], 'at': moment}
            for key, maximum in (('utilization', 100), ('used_mib', 1e8)):
                value = entry.get(key)
                visible[key] = (value if isinstance(value, (int, float)) and not isinstance(value, bool)
                                and 0 <= value <= maximum else None)
            trace.append(visible)
    error = recent.get('error')
    return {'host': host, 'start': start, 'end': end, 'sampled_at': captured, 'devices': devices, 'device': selected,
            'rows': rows, 'trace': trace, 'error': error if isinstance(error, str) and error in _HOST_REASONS else None}
