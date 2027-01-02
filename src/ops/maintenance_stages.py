"""Reconcile continuous maintenance plans and archive durable stage reports."""
from __future__ import annotations

__all__ = [
    'DAY', 'SCHEMA', 'reconcile', 'StageReports', 'stage', 'namespace', 'bounds', 'progress', 'stage_changed',
    'receipt_revisions', 'confirm_stage_group', 'stat_receipt_dates', 'rebuild_data_block',
]

from bisect import bisect_left, bisect_right
from contextlib import closing, contextmanager
from datetime import date
from hashlib import sha256
import json
import os
import re
import threading
import time
from uuid import uuid4
from typing import TYPE_CHECKING, Literal, TextIO

if TYPE_CHECKING:
    from src.ops.maintenance_work import Job

from src.ops.history_control import HOLD, HT_KEY
from src.ops.maintenance_logs import mirror_console
from src.ops.scheduling.config import runtime_dir
from src.ops.scheduling.data_maintenance import TASK, Checkpoint

DAY = 86400
SCHEMA = 1
_TOKEN = re.compile(r'[a-z][a-z0-9_-]*(?:/[a-z0-9_-]+)*')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()[:24]


def _tasks(jobs):
    return {job.identity: {'revision': job.revision, 'after': sorted(job.after),
                           'stages': job.stages or {}, 'ranges': job.ranges or []} for job in jobs}


def _describe(identity, old, new):
    if old is None:
        return f'{identity}: added'
    if new is None:
        return f'{identity}: removed; prior outputs retained'
    items = []
    if old['revision'] != new['revision']:
        items.append(f'job revision {old["revision"]} → {new["revision"]}')
    if old['after'] != new['after']:
        items.append(f'dependencies {old["after"]} → {new["after"]}')
    for key in sorted(old['stages'].keys() | new['stages'].keys()):
        before, after = old['stages'].get(key), new['stages'].get(key)
        if before != after:
            action = 'added' if before is None else 'removed' if after is None else 'rules or dependencies changed'
            items.append(f'{key} {action}')
    if old['ranges'] != new['ranges']:
        items.append(f'additional dates {old["ranges"]} → {new["ranges"]}; unchanged segments retain receipts')
    return f'{identity}: ' + '; '.join(items)


def _segments(requested, previous):
    """Keep complete prior slices intact when an operator extends a range."""
    def ordinal(day):
        return date.fromisoformat(str(day)).toordinal()

    def ymd(day):
        return int(date.fromordinal(day).strftime('%Y%m%d'))

    desired = []
    for start, end in sorted((ordinal(start), ordinal(end)) for start, end in requested):
        if desired and start <= desired[-1][1]:
            desired[-1][1] = max(end, desired[-1][1])
        else:
            desired.append([start, end])
    old = [(ordinal(start), ordinal(end)) for start, end in previous]
    slices = []
    for start, end in desired:
        for left, right in old:
            if right < start or left > end:
                continue
            if start < left:
                slices.append([ymd(start), ymd(left - 1)])
            slices.append([ymd(max(start, left)), ymd(min(end, right))])
            start = right + 1
        if start <= end:
            slices.append([ymd(start), ymd(end)])
    return slices


def reconcile(jobs, mechanism, head):
    from src.ops.maintenance_work import _db, _event, _states

    for job in jobs:
        for key, contract in (job.stages or {}).items():
            if not _TOKEN.fullmatch(key) or not _TOKEN.fullmatch(contract['revision']):
                raise ValueError(f'Invalid stage ID or revision in {job.identity}: {key}')
            if set(contract.get('after', [])) - (job.stages or {}).keys():
                raise ValueError(f'Unknown stage dependency in {job.identity}: {key}')
            if not contract.get('local_only') and any(
                    (job.stages or {})[parent].get('local_only') for parent in contract.get('after', [])):
                raise ValueError(f'Stage {job.identity}/{key} inherits a local-only dependency')
            if contract['revision'] != 'retired' and any(
                    (job.stages or {})[parent]['revision'] == 'retired' for parent in contract.get('after', [])):
                raise ValueError(f'Active stage {job.identity}/{key} depends on a retired stage')
            _lineage(job, key)
        last = 0
        for first, end in job.ranges or []:
            if type(first) is not int or type(end) is not int or first <= last or end < first:
                raise ValueError(f'Invalid or overlapping additional date range in {job.identity}')
            for day in (first, end):
                date.fromisoformat(str(day))
            last = end
    current = _tasks(jobs)
    with closing(_db()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT value FROM continuous_manifest WHERE singleton=1').fetchone()
        old = json.loads(row[0]) if row else None
        if old and old['schema'] != SCHEMA:
            raise ValueError(f'Unsupported continuous maintenance ledger schema {old["schema"]}')
        generation = old['generation'] if old else 0
        epochs = old.get('epochs', {}) if old else {}
        segments = {}
        history = old.get('scope_history', old.get('segments', {})) if old else {}
        for job in jobs:
            inherited = [span for parent in job.after for span in segments[parent]]
            segments[job.identity] = _segments((job.ranges or []) + inherited,
                                               old.get('segments', {}).get(job.identity, []) if old else [])
            history[job.identity] = sorted({tuple(span) for span in history.get(job.identity, []) + segments[job.identity]})
        if old and (old['tasks'] != current or old['mechanism'] != mechanism):
            generation += 1
            previous = old['tasks']
            changed = {key for key in previous.keys() | current.keys() if previous.get(key) != current.get(key)}
            for key in changed:
                before, after = previous.get(key, {}), current.get(key, {})
                old_stages, new_stages = before.get('stages', {}), after.get('stages', {})
                if before.get('revision') != after.get('revision') or before.get('after') != after.get('after'):
                    epochs[key] = {'job': generation}
                for name in old_stages.keys() | new_stages.keys():
                    if old_stages.get(name) != new_stages.get(name):
                        epochs.setdefault(key, {})[name] = generation
            affected = set(changed)
            for job in jobs:
                if affected.intersection(job.after):
                    affected.add(job.identity)
            for job in jobs:
                if job.identity in affected:
                    if job.key == HT_KEY and _states(db, TASK).get(job.key, ())[:2] == ('paused', HOLD):
                        continue
                    db.execute('UPDATE work SET status=?,retry=0 WHERE channel=? AND job=?',
                               ('pending', TASK, job.key))
            last = db.execute("SELECT position FROM continuous_stages WHERE state='active' ORDER BY rowid DESC LIMIT 1").fetchone()
            details = [f'Git {old["head"]} → {head}']
            if old['mechanism'] != mechanism:
                details.append(f'Maintenance mechanism {old["mechanism"]} → {mechanism}')
            details.extend(_describe(key, previous.get(key), current.get(key)) for key in sorted(changed))
            states = _states(db, TASK)
            pending = [job.identity for job in jobs if states.get(job.key, ('',))[0] != 'complete']
            details.append(f'Last unfinished stage: {last[0] if last else "none recorded"}')
            details.append(f'Pending in worklist order: {", ".join(pending) or "none"}')
            log = db.execute('SELECT segment FROM continuous_log WHERE singleton=1').fetchone()
            _event(db, TASK, 'worklist changed', '\n'.join(details), True, f'worklist:{generation}',
                   log=log[0] if log else None)
            db.execute('DELETE FROM continuous_log WHERE singleton=1')
        db.execute('INSERT OR REPLACE INTO continuous_manifest VALUES (1,?)',
                   (_json(dict(schema=SCHEMA, mechanism=mechanism, head=head, generation=generation, tasks=current,
                               epochs=epochs, segments=segments, scope_history=history)),))


def _contract(job, name, fallback):
    return name if name in (job.stages or {}) else fallback


def _lineage(job, key, trail=()):
    if key in trail:
        raise ValueError(f'Cyclic stage dependency in {job.identity}: {key}')
    contract = (job.stages or {})[key]
    return {key: contract} | {name: version for parent in contract.get('after', [])
                                          for name, version in _lineage(job, parent, (*trail, key)).items()}


class StageReports:
    def __init__(self):
        self.log_lock = threading.RLock()
        self.folder = runtime_dir() / 'data-maintenance' / 'segments'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.segment = None
        self.stream: TextIO
        self.job: Job
        self.scope: list[int] | None = None
        self.parents: dict = {}
        self.epochs: dict[str, dict[str, int]] = {}
        self.segments: dict[str, list[list[int]]] = {}
        self.scope_history: dict[str, list[list[int]]] = {}
        self.position = None
        self.latest_progress = ''
        self.active_contract: str | None = None
        self.confirmed: set[str] = set()

    @contextmanager
    def capture(self):
        self._open()
        try:
            with mirror_console(self._record):
                yield
        finally:
            self.close()

    def _record(self, text: str) -> None:
        with self.log_lock:
            self.stream.write(text)
            self.stream.flush()

    def _open(self):
        from src.ops.maintenance_work import _db

        with closing(_db()) as db, db:
            manifest = db.execute('SELECT value FROM continuous_manifest WHERE singleton=1').fetchone()
            data = json.loads(manifest[0]) if manifest else {}
            self.epochs = data.get('epochs', {})
            self.segments = data.get('segments', {})
            self.scope_history = data.get('scope_history', {})
            row = db.execute('SELECT segment FROM continuous_log WHERE singleton=1').fetchone()
            self.segment = row[0] if row else uuid4().hex + '.log'
            if not row:
                db.execute('INSERT INTO continuous_log VALUES (1,?)', (self.segment,))
        self.stream = (self.folder / self.segment).open('a', encoding='utf-8', errors='backslashreplace')

    def close(self):
        self.stream.close()

    def seal(self, db, status, detail, key, *, started=None):
        from src.ops.maintenance_work import _event

        self.stream.flush()
        os.fsync(self.stream.fileno())
        _event(db, TASK, status, detail, True, key, log=self.segment, started=started, source='Continuous maintenance worker')
        db.execute('DELETE FROM continuous_log WHERE singleton=1')

    def rotate(self):
        self.close()
        self._open()

    def dependency_contract(self, job, by_id):
        parents = {}
        for dependency in job.after:
            parent = by_id[dependency]
            parents.update(self.dependency_contract(parent, by_id))
            # A local stage can seal work without invalidating consumers of the same data.
            local = {key for key, row in (parent.stages or {}).items() if row.get('local_only')}
            exports = {key: row for key, row in (parent.stages or {}).items() if key not in local}
            # Retired declarations still contribute their recorded epochs to existing receipt identities.
            epochs = {key: generation for key, generation in self.epochs.get(dependency, {}).items()
                      if key not in local}
            expected = {'minute_downstream': 'historical_minutes_v1'}
            if epochs or (dependency in expected and parent.revision != expected[dependency]) or any(
                    row['revision'] != 'v1' for row in exports.values()):
                parents[dependency] = [parent.revision, exports if parent.stages is not None else None,
                                       epochs or None]
        return parents

    def work_scopes(self, job):
        return [None, *self.segments.get(job.identity, job.ranges or [])]

    def changed(self, contract):
        lineage = _lineage(self.job, contract)
        epochs = {key: value for key, value in self.epochs.get(self.job.identity, {}).items()
                  if key == 'job' or key in lineage}
        return bool(epochs or self.parents or any(row['revision'] != 'v1' for row in lineage.values()))

    def namespace(self, contract, legacy, *, scope=None):
        scope = self.scope if scope is None else scope
        lineage = _lineage(self.job, contract)
        epochs = {key: value for key, value in self.epochs.get(self.job.identity, {}).items()
                  if key == 'job' or key in lineage}
        if not self.changed(contract) and scope is None and self.job.revision in (legacy, 'historical_minutes_v1'):
            return legacy
        return 'maint_' + _digest([self.job.identity, self.job.revision, lineage, scope, self.parents, epochs])

    def receipt_revisions(self, contract, legacy):
        if self.scope is None:
            return []
        start, end = self.scope
        return [self.namespace(contract, legacy, scope=scope) for scope in self.scope_history.get(self.job.identity, [])
                if scope != self.scope and scope[0] <= start and scope[1] >= end]

    def run_stage(self, guard, name, contract, legacy, recorded, execute):
        from src.ops.maintenance_work import _db
        from src.proj import Logger

        contract = _contract(self.job, name, contract)
        declaration = (self.job.stages or {}).get(contract)
        if declaration is None or declaration['revision'] == 'retired':
            return True
        if missing := set(declaration.get('after', [])) - self.confirmed:
            raise ValueError(f'{self.job.identity}/{name} reached before dependency stages {", ".join(sorted(missing))}')
        key_prefix = f'{self.job.identity}/{name}/'
        key = key_prefix + self.namespace(contract, legacy)
        location = f'{self.job.identity} / {name}' + (f' / {self.scope[0]}–{self.scope[1]}' if self.scope else '')
        with closing(_db()) as db:
            row = db.execute('SELECT state,reported_at FROM continuous_stages WHERE key=?', (key,)).fetchone()
            if row and row[0] == 'complete':
                return True
            for revision in self.receipt_revisions(contract, legacy):
                prior = db.execute('SELECT state FROM continuous_stages WHERE key=?', (key_prefix + revision,)).fetchone()
                if prior and prior[0] == 'complete':
                    return True
            existed = recorded()
            started = row[1] if row else time.time()
            with db:
                db.execute('INSERT OR IGNORE INTO continuous_stages(key,state,reported_at,position) VALUES (?,?,?,?)',
                           (key, 'complete' if existed else 'active', started, location))
            if existed and not row:
                Logger.info(f'Maintenance stage reused | {location}', vb_level=0)
                return True
            if isinstance(guard, Checkpoint):
                guard.work_progress = None
            guard(stage=name, item='', completed=0, total=None)
            self.position = key
            self.latest_progress = ''
            self.active_contract = contract
            try:
                Logger.info(f'Maintenance stage started | {location}', vb_level=0)
                if not existed and execute() is False:
                    Logger.info(f'Maintenance stage pending | {location}', vb_level=0)
                    return False
            finally:
                self.position = None
                self.active_contract = None
            with self.log_lock:
                with db:
                    summary = db.execute('SELECT progress FROM continuous_stages WHERE key=?', (key,)).fetchone()[0]
                    detail = f'{location}\nDurable work units recorded: {summary}'
                    if self.latest_progress:
                        detail += f'\n{self.latest_progress}'
                    Logger.info(f'Maintenance stage complete | {location} | {summary:,} recorded work units',
                                vb_level=0)
                    self.seal(db, 'stage complete', detail, f'stage:{key}', started=started)
                    db.execute("UPDATE continuous_stages SET state='complete' WHERE key=?", (key,))
                self.rotate()
        return True

    def progress(self, count, detail):
        from src.ops.maintenance_work import _db

        if not self.position or count <= 0:
            return
        self.latest_progress = detail
        with self.log_lock, closing(_db()) as db:
            with db:
                row = db.execute('SELECT progress,reported,reported_at,position FROM continuous_stages WHERE key=?',
                                 (self.position,)).fetchone()
                if count <= row[0] and count <= row[1]:
                    return
                now = time.time()
                db.execute('UPDATE continuous_stages SET progress=max(progress,?) WHERE key=?', (count, self.position))
                if count <= row[1] or now < row[2] + DAY:
                    return
                self.seal(db, 'stage progress', f'{row[3]}\n{detail}', f'progress:{self.position}:{count}', started=row[2])
                db.execute('UPDATE continuous_stages SET reported=?,reported_at=? WHERE key=?', (count, now, self.position))
            self.rotate()


def stage(guard, name, contract, legacy, recorded, execute):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        finished = reporter.run_stage(guard, name, contract, legacy, recorded, execute)
        if finished and name == _contract(reporter.job, name, contract):
            reporter.confirmed.add(name)
        return finished
    return True if recorded() else execute() is not False


def namespace(guard, contract, legacy, *, name=None):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        selected = _contract(reporter.job, name, contract)
        if selected in (reporter.job.stages or {}):
            return reporter.namespace(selected, legacy)
    return legacy


def bounds(guard, start, end):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports) and reporter.scope:
        return reporter.scope[0], reporter.scope[1]
    return start, end


def progress(guard, count, detail):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        reporter.progress(count, detail)


def rebuild_data_block(
    job, revision: str, frame: Literal['fit', 'predict'], key: str, *,
    repair_bounds: tuple[int, int] | None = None, repair_dates: set[int] | None = None,
    source_stamps: dict[str, int] | None = None,
) -> bool:
    """Connect maintenance checkpoints and reporting to the independent DataBlock writer."""
    from functools import partial

    from src.data.preprocess.nightly_rebuild import RebuildHooks, rebuild_block
    from src.res.factor.loader.blocks import FactorCategory1Loader
    from src.ops.scheduling.data_maintenance import checkpoint_item, show_progress

    guard = job.guard
    publication = guard.record_publication if isinstance(guard, Checkpoint) else None
    hooks = RebuildHooks(partial(checkpoint_item, guard), partial(show_progress, guard), partial(progress, guard),
                         publication)
    return rebuild_block(job, revision, frame, key, repair_bounds=repair_bounds, repair_dates=repair_dates,
                         source_stamps=source_stamps, hooks=hooks, factor_loader=FactorCategory1Loader)


def stage_changed(guard, name, contract):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        selected = _contract(reporter.job, name, contract)
        return selected in (reporter.job.stages or {}) and reporter.changed(selected)
    return False


def confirm_stage_group(guard, name):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        reporter.confirmed.add(name)


def receipt_revisions(guard, legacy, *, name=None, contract=None):
    reporter = getattr(guard, 'stage_reports', None)
    if isinstance(reporter, StageReports):
        selected = _contract(reporter.job, name, contract or reporter.active_contract)
        if selected and selected in (reporter.job.stages or {}):
            return reporter.receipt_revisions(selected, legacy)
    return []


def stat_receipt_dates(db, sources, name, period):
    """Resolve batch receipts against the original frozen statistics dates."""
    prefix = f'{name}/{period}/'
    covered = set()
    for ledger_stage, plan_stage, plan_item in sources:
        plan = db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?', (plan_stage, plan_item)).fetchone()
        if plan is None:
            continue
        dates = sorted(json.loads(plan[0]).get(period, []))
        if not dates:
            continue
        batches = db.execute('SELECT item,value FROM checkpoints WHERE stage=? AND substr(item,1,?)=?',
                             (ledger_stage, len(prefix), prefix))
        for item, value in batches:
            first, sep, last = item.removeprefix(prefix).partition('-')
            if sep and first.isdecimal() and last.isdecimal() and json.loads(value):
                begin, end = int(first), int(last)
                covered.update(dates[bisect_left(dates, begin):bisect_right(dates, end)])
    return covered
