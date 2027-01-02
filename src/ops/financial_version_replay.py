"""Run reviewed financial versions in a separate Linux replay with a frozen baseline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic, time
from typing import TypedDict

import pandas as pd
import portalocker

from src.data.loader.financial_pit import FinancialPIT
from src.data.util.st_history import STHistory
from src.ops.financial_replay_admission import (
    JOB_KEY, PRIORITY_REQUEST, REPLAY_GENERATION_ENV, VALUES_HOLD, WAITING_FOR_BASELINE, baseline_ready,
)
from src.ops.scheduling.autofix_sandbox import preflight
from src.ops.scheduling.data_maintenance import Checkpoint, MaintenanceYield, show_progress
from src.proj import DB, Logger, PATH
from src.proj.db.io.mmap import isolated_mmap_publication
from src.shared.file_ops import atomic_bytes

__all__ = [
    'ReplayDifference', 'check_factor_difference', 'check_pit_conflict',
    'financial_snapshot_digest', 'verify_disclosure_boundaries', 'run_managed', 'run_joint_managed', 'main',
]

_MOUNTED_ROOT = '/run/learndl-financial-replay'
_ADJUSTED_BASE = Path(_MOUNTED_ROOT + '-original')
_ADJUSTED_GENERATION = 'cne5_adj_v1'
_CODE_DIRS = ('src', 'configs', '.resources', 'scripts', 'runs')
_CORE_TABLES = ('income', 'balance', 'cashflow', 'indicator')
_AUX_TABLES = ('dividend', 'disclosure', 'mainbz', 'forecast', 'express')
_LAYERS = ('data', 'interim', 'results')
_GENERATION_DIRS = tuple(f'{layer}-{part}' for layer in _LAYERS for part in ('upper', 'work')) + ('runtime', 'logs')
_FORMULA_LEDGER = 'formula.sqlite'
_DEFERRED = 75
_VALIDATION_PROGRESS: ContextVar[Callable[[str], None] | None] = ContextVar('financial_validation_progress', default=None)


class ReplayDifference(RuntimeError):
    """A comparison invalidated the replay generation."""


class _PublicationIntent(TypedDict):
    before: dict[str, str] | None
    after: dict[str, str]
    bundle: str | None
    bundle_identity: list[int] | None


@lru_cache(maxsize=2)
def _policy(root: Path) -> dict:
    policy = json.loads((root / 'comparison.json').read_text())
    if not isinstance(policy.get('differences'), dict):
        raise ReplayDifference('Comparison policy requires a factor difference map')
    for rules in policy['differences'].values():
        for rule in rules:
            if type(rule.get('cross_section', False)) is not bool:
                raise ReplayDifference('Comparison cross_section must be a JSON boolean')
    return policy


@lru_cache(maxsize=1)
def financial_snapshot_digest() -> str:
    """Bind reviewed output and every worker to the actual frozen financial files."""
    digest = sha256()
    for table in (*_CORE_TABLES, *_AUX_TABLES):
        folder = DB.DBPath.Parent('financial', table)
        paths = [path for path in sorted(folder.glob(f'*/{table}.????????.feather'))
                 if re.fullmatch(rf'{table}\.\d{{4}}(?:0331|0630|0930|1231)\.feather', path.name)]
        if not paths and table in _CORE_TABLES:
            raise ReplayDifference(f'Frozen financial source has no {table} partitions')
        for path in paths:
            if progress := _VALIDATION_PROGRESS.get():
                progress(f'{table}/{path.name}')
            if path.is_symlink() or path.parent.is_symlink():
                raise ReplayDifference(f'Unexpected link in frozen financial source: {path}')
            before = path.stat()
            with path.open('rb') as stream:
                content = file_digest(stream, 'sha256').hexdigest()
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ReplayDifference(f'Frozen financial source changed during hashing: {path}')
            digest.update(f'{table}/{path.relative_to(folder).as_posix()} {content}\n'.encode())
    return digest.hexdigest()


def _cne5_sources(baseline: Path | None = None) -> dict[str, str]:
    """Bind SW history, listing boundaries and IPO reference prices to the frozen generation."""
    from src.data.util.industry import validate_industry_history

    # A reviewed replay replaces the IPO reference table after values. Workers
    # bind the immutable input and the coordinator journals the replacement.
    if baseline is None and os.environ.get(REPLAY_GENERATION_ENV) == _MOUNTED_ROOT and _ADJUSTED_BASE.is_dir():
        baseline = _ADJUSTED_BASE
    hashes = {}
    for table in ('industry', 'description', 'list_day_price'):
        path = DB.DBPath.PathExact('information', table)
        if baseline is not None:
            path = baseline / 'data' / path.relative_to(PATH.data)
        if path.is_symlink() or not path.is_file():
            raise ReplayDifference(f'Missing or linked CNE5 source: {table}')
        with path.open('rb') as stream:
            hashes[table] = file_digest(stream, 'sha256').hexdigest()
    if baseline is None or baseline == _ADJUSTED_BASE:
        validate_industry_history(DB.load('information', 'industry', missing_ok=False))
    return hashes


def _quote_digest(dates: list[int], baseline: Path | None = None, *, adjusted: bool = False) -> str:
    """Include seed momentum, the lagged beta weights and the adjusted price consumers."""
    from src.res.risk.cne5 import TuShareCNE5_Calculator

    first = next((i for i, d in enumerate(dates) if d >= TuShareCNE5_Calculator.START_DATE), None)
    if first is None or first < 525 or dates != sorted(set(dates)):
        raise ReplayDifference('Missing CNE5 seed trading calendar')
    digest = sha256()
    for key, lookback in (('day', 525), ('day_val', 253), ('adjprice', int(adjusted))):
        sessions = dates[first - lookback:]
        if adjusted:
            sessions = [day for day in dates if day >= 19970102]
            if not sessions or sessions[0] != 19970102:
                raise ReplayDifference('Missing initial historical quote session')
        for i, day in enumerate(sessions):
            if i % 40 == 0 and (progress := _VALIDATION_PROGRESS.get()):
                progress(f'trade/{key}/{day}')
            path = DB.DBPath.PathExact('trade', key, day)
            if baseline is not None:
                path = baseline / 'data' / path.relative_to(PATH.data)
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ReplayDifference(f'Missing or linked CNE5 quote: {key}/{day}')
            with path.open('rb') as stream:
                content = file_digest(stream, 'sha256').hexdigest()
            digest.update(f'{key}/{day} {content}\n'.encode())
    return digest.hexdigest()


def _return_scope(policy: dict) -> dict:
    """This launcher only consumes the frozen quotes, never an unmounted correction plan."""
    from src.data.util.prices.supplement import AdjfactorBook
    from src.shared.numeric.return_version import RETURN_VERSION

    if policy.get('adjfactor_mode', 'frozen_raw') != 'frozen_raw' or 'review_asof' in policy:
        raise ReplayDifference('A restatement requires an admitted adjfactor consumer')
    book = AdjfactorBook()
    return dict(return_version=RETURN_VERSION, adjfactor_mode='frozen_raw', supplement=book.digest,
                visible_days=len(book.dates(asof=policy['through'])))


def check_factor_difference(name: str, day: int, before: pd.Series, after: pd.Series) -> None:
    """Compare before the write intent and allow only explicitly reviewed differences."""
    if not (directory := os.environ.get(REPLAY_GENERATION_ENV)):
        return
    if before.index.has_duplicates or after.index.has_duplicates:
        raise ReplayDifference(f'{name}/{day} contains duplicate securities')
    root = Path(directory)
    policy = _policy(root)
    left, right = before.align(after, join='inner')
    unequal = ~(left.eq(right).fillna(False) | (left.isna() & right.isna()))
    changes = set(map(int, left.index[unequal]))
    universe = set(map(int, before.index.symmetric_difference(after.index)))
    allowed = set()
    cross_section = False
    for rule in policy['differences'].get(name, ()):
        if int(rule['from']) <= day <= int(rule['through']):
            cross_section |= rule.get('cross_section', False) is True
            allowed.update(map(int, rule.get('securities', ())))
    allowed_universe = set(policy.get('universe', {}).get(f'{name}/{day}', ()))
    unknown = changes - allowed if not cross_section else set()
    if unknown or universe - allowed_universe:
        examples = sorted(unknown | (universe - allowed_universe))[:20]
        atomic_bytes(root / 'failure-sample.json', json.dumps(dict(
            factor=name, date=day, count=len(changes), universe=sorted(universe),
            examples=[dict(secid=code, old=_value(before, code), new=_value(after, code),
                           previously_present=code in before.index, present=code in after.index)
                      for code in examples],
        )).encode())
        raise ReplayDifference(f'Unexpected financial replay difference at {name}/{day}: {examples}')



def check_pit_conflict(key: str, candidates: tuple[str, ...], factor: str, asof: int) -> None:
    if not (directory := os.environ.get(REPLAY_GENERATION_ENV)) or not factor:
        return
    expected = _policy(Path(directory)).get('protected', {}).get(key, ())
    if any(set(entry['candidates']) == set(candidates)
           and entry['from'] <= asof <= entry['through'] for entry in expected):
        return
    raise ReplayDifference(f'{factor}/{asof} encountered an unreviewed PIT conflict: {key} {candidates}')


def _value(values: pd.Series, code: int) -> float | None:
    value = values.get(code)
    return None if pd.isna(value) else float(value)


def _publication_contents(path: Path) -> dict[str, str] | None:
    """Bind a partition or every file in a bundle to its published bytes."""
    if not path.exists():
        return None
    members = (path, *sorted(path.rglob('*'))) if path.is_dir() else (path,)
    identities = {}
    for member in members:
        if member.is_symlink():
            raise ReplayDifference(f'Replay publication contains a symbolic link: {member}')
        if member.is_file():
            before = member.stat()
            with member.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
            after = member.stat()
            if (before.st_ino, before.st_ctime_ns) != (after.st_ino, after.st_ctime_ns):
                raise ReplayDifference(f'Replay publication changed while hashing: {member}')
            identities[member.relative_to(path).as_posix()] = digest
    return identities


def _path_identity(path: Path) -> list[int]:
    state = path.stat()
    return [state.st_dev, state.st_ino]


def _frozen_admission(db: sqlite3.Connection) -> dict:
    try:
        rows = db.execute('SELECT scope FROM frozen').fetchall()
        if len(rows) == 1 and isinstance(scope := json.loads(rows[0][0]), dict) and scope:
            return scope
    except (sqlite3.Error, TypeError, ValueError) as exc:
        raise ReplayDifference('Replay admission record is missing or invalid') from exc
    raise ReplayDifference('Replay admission record is missing or invalid')


def _verify_publications(root: Path, db: sqlite3.Connection, *, resume: bool = False) -> None:
    try:
        recovered = []
        for path, receipt, pending in db.execute('SELECT path, receipt, pending FROM publications'):
            if progress := _VALIDATION_PROGRESS.get():
                progress(path)
            contents = _publication_contents(root / path)
            if pending is None:
                if contents != json.loads(receipt):
                    raise ReplayDifference(f'Replay publication changed: {path}')
                continue
            if not resume:
                raise ReplayDifference(f'Replay publication has an open intent: {path}')
            intent: _PublicationIntent = json.loads(pending)
            if (bundle := intent['bundle']) is not None:
                staged = _publication_contents(root / bundle)
                if staged is not None:
                    if staged != intent['after'] or contents != intent['before']:
                        raise ReplayDifference(f'Replay staged bundle changed after interruption: {bundle}')
                    # Keep checking the original staged bytes until the bundle is installed.
                    continue
                if contents != intent['after'] or _path_identity(root / path) != intent['bundle_identity']:
                    raise ReplayDifference(f'Replay staged bundle is missing after interruption: {bundle}')
            if contents == intent['after']:
                recovered.append((json.dumps(intent['after']), path))
                continue
            if contents != intent['before']:
                raise ReplayDifference(f'Replay publication changed: {path}')
            recovered.append((receipt, path))
        if recovered:
            with db:
                db.executemany('UPDATE publications SET receipt = ?, pending = NULL WHERE path = ?', recovered)
                db.execute('DELETE FROM publications WHERE receipt IS NULL AND pending IS NULL')
    except (KeyError, sqlite3.Error, TypeError, ValueError) as exc:
        raise ReplayDifference('Replay publication ledger is invalid') from exc


def _check_adjusted_layer(root: Path, db: sqlite3.Connection, returns: dict, *, complete: bool) -> None:
    """Frozen originals cannot detect an extra override in the writable overlay."""
    recorded = {p for p, in db.execute('SELECT path FROM publications WHERE receipt IS NOT NULL AND pending IS NULL')}
    if 'bse' in returns:
        for key in ('day_moneyflow', 'min', '5min', '15min', '30min'):
            source = DB.DBPath('trade', key)
            for descriptor in (source, *source.alternatives()):
                raw_dir = root / _upper_path(DB.DBPath.Parent(descriptor.src, key))
                if any(raw_dir.glob(f'*/{key}.*')):
                    raise ReplayDifference(f'Unexpected raw risk override: {descriptor.src}/{key}')
    for key in ('day', 'day_val', 'adjprice', 'day_limit'):
        folder = root / _upper_path(DB.DBPath.Parent('trade', key))
        expected = {_upper_path(DB.DBPath.PathExact('trade', key, day))
                    for day in returns['targets'].get(f'trade/{key}', ())}
        if key in ('day', 'day_val'):
            expected.update(_upper_path(DB.DBPath.PathExact('trade', key, day))
                            for day in returns.get('bse', {}).get('dates', ()))
        actual = {p.relative_to(root).as_posix() for p in folder.glob(f'*/{key}.*')}
        if actual != expected.intersection(recorded) or (complete and actual != expected):
            raise ReplayDifference(f'Unexpected or missing adjustment override: trade/{key}')
    for table in ('description', 'industry', 'list_day_price'):
        path = _upper_path(DB.DBPath.PathExact('information', table))
        installed = (root / path).exists()
        if installed != (table == 'list_day_price' and (complete or path in recorded)):
            raise ReplayDifference(f'Unexpected adjustment input: {table}')


def _upper_path(path: Path) -> str:
    # The interim mount is nested inside data and must be matched first.
    for name, folder in (('interim', PATH.interim), ('data', PATH.data), ('results', PATH.result)):
        if path.is_relative_to(folder):
            return (Path(f'{name}-upper') / path.relative_to(folder)).as_posix()
    raise ReplayDifference(f'Replay output is outside its overlays: {path}')


@contextmanager
def _open_admission(root: Path, frozen: dict):
    path = root / 'admission.sqlite'
    resume = path.exists()
    with closing(sqlite3.connect(path)) as db:
        if resume:
            if _frozen_admission(db) != frozen:
                raise ReplayDifference('Reviewed replay policy or inputs changed during resume')
            _verify_publications(root, db, resume=True)
        else:
            with db:
                db.execute('BEGIN')
                db.execute('CREATE TABLE frozen (scope TEXT NOT NULL)')
                db.execute('CREATE TABLE publications (path TEXT PRIMARY KEY, receipt TEXT, pending TEXT)')
                db.execute('INSERT INTO frozen VALUES (?)', (json.dumps(frozen),))
        yield db


class _IsolatedCheckpoint(Checkpoint):
    """Keep the worker lease and live diagnostics inside the replay generation."""

    def __init__(self, root: Path, admission: sqlite3.Connection):
        super().__init__()
        self.root = root
        self.admission = admission
        self.formula_ledger = root / _FORMULA_LEDGER
        self.factor_replay_job = JOB_KEY

    def check_after_prices(self) -> None:
        """Release the lease after adjusted price dependents and before components."""
        from src.ops.history_control import AFTER_PRICES_HOLD

        if (self.root / AFTER_PRICES_HOLD).exists():
            self(stage='adjfactor', item='hold after adjusted prices')
            raise MaintenanceYield('Operator hold after adjusted prices, before components')

    def check_before_risk(self) -> None:
        """Release the lease after composite receipts, before starting full CNE5."""
        from src.ops.history_control import BEFORE_RISK_HOLD

        if (self.root / BEFORE_RISK_HOLD).exists():
            self(stage='composite', item='hold before full CNE5')
            raise MaintenanceYield('Operator hold after components and composite, before full CNE5')

    def verify_formula_carry(self, actual: dict) -> None:
        """Require the declared scope even when the overlay is missing baseline files."""
        expected = _policy(self.root).get('formula_carry')
        if expected != actual:
            raise ReplayDifference(f'Frozen formula carry differs from the reviewed scope: {actual} != {expected}')
        atomic_bytes(self.root / 'formula-carry.json', json.dumps(actual).encode())

    def record_publication(self, path: Path, staged: Path | None = None) -> None:
        relative = _upper_path(path)
        if staged is not None:
            contents = _publication_contents(staged)
            if not contents:
                raise ReplayDifference(f'Replay output was not staged: {staged}')
            before = _publication_contents(self.root / relative)
            bundle = _upper_path(staged) if staged.is_dir() else None
            intent: _PublicationIntent = {
                'before': before, 'after': contents, 'bundle': bundle,
                'bundle_identity': _path_identity(self.root / bundle) if bundle is not None else None,
            }
            previous = self.admission.execute('SELECT receipt, pending FROM publications WHERE path = ?',
                                              (relative,)).fetchone()
            if previous is not None:
                if previous[1] is not None:
                    if intent != json.loads(previous[1]):
                        raise ReplayDifference(f'Replay publication no longer matches its staged intent: {path}')
                    return
                if before != json.loads(previous[0]):
                    raise ReplayDifference(f'Replay publication changed before replacement: {path}')
            with self.admission:
                self.admission.execute('INSERT INTO publications (path, pending) VALUES (?, ?) '
                                       'ON CONFLICT(path) DO UPDATE SET pending = excluded.pending',
                                       (relative, json.dumps(intent)))
        else:
            with self.admission:
                entry = self.admission.execute('SELECT pending FROM publications WHERE path = ?', (relative,)).fetchone()
                if entry is None:
                    raise ReplayDifference(f'Replay publication has no intent: {path}')
                if entry[0] is not None:
                    installed: _PublicationIntent = json.loads(entry[0])
                    if (bundle := installed['bundle']) is not None:
                        if ((self.root / bundle).exists()
                                or _path_identity(self.root / relative) != installed['bundle_identity']):
                            raise ReplayDifference(f'Replay bundle is not installed at {path}: {bundle}')
                    self.admission.execute('UPDATE publications SET receipt = ?, pending = NULL WHERE path = ?',
                                           (json.dumps(installed['after']), relative))

    def __call__(self, **position):
        if (self.root / 'stop').exists():
            raise ReplayDifference('Stop marker set for financial replay')
        if (self.root / 'yield').exists():
            raise MaintenanceYield('Priority work requested an isolated replay checkpoint')
        if not self.acquired:
            self.gate.acquire()
            self.acquired = True
            self.lease_generation += 1
        if any(key in position and position[key] != self.position.get(key) for key in ('task', 'stage')):
            self.work_progress = None
            self.position.pop('factor_replay', None)
            self.position.pop('factor_replay_activity', None)
            self.last_replay_report = float('-inf')
        self.checkpoints += 1
        self.position.update(position)
        if time() - self.last_report >= 2 or 'stage' in position:
            self._publish('running', time())

    def _publish(self, status, reached_at, *, reason=None, force=False):
        self.last_report = reached_at
        self._write_progress(status, reason)

    def _write_progress(self, status: str, reason: str | None) -> None:
        atomic_bytes(self.root / 'progress.json', json.dumps(dict(
            self.position, status=status, touched_at=self.last_report, reason=reason,
            checkpoints=self.checkpoints, work_progress=self.work_progress,
        )).encode())

    def parallel_observation(self, workers, events, *, force=False):
        now = monotonic()
        if not force and now - self.last_replay_report < 2:
            return
        self.last_replay_report = now
        self.position['factor_replay_activity'] = {'workers': workers, 'events': events}
        # A worker may be busy for minutes between safe barriers.
        self._write_progress('running', None)

    def parallel_drain_requested(self) -> bool:
        return (self.root / 'stop').exists() or (self.root / 'yield').exists()


@dataclass
class _BoundaryDay:
    selected: list[int] = field(default_factory=list)
    quarantined: list[int] = field(default_factory=list)


def _previous_day(day: int) -> int:
    return int((date.fromisoformat(str(day)) - timedelta(days=1)).strftime('%Y%m%d'))


def _review_key(entry: dict) -> tuple[int, int, int, int]:
    return int(entry['secid']), int(entry['end_date']), int(entry['vendor_date']), int(entry['available_date'])


def _check_quarantine(entry: dict, visible: pd.DataFrame, boundary: int) -> None:
    key = _review_key(entry)
    issuer, _, vendor, _ = key
    wrong = (visible['_version_issuer'].eq(issuer) & visible['_vendor_day'].eq(vendor)
             & visible['_vendor_digest'].notna())
    if entry['operation'] == 'exclude':
        wrong &= visible['_vendor_digest'].isin(str(entry['candidates']).split('|'))
    if entry['operation'] == 'move':
        wrong &= visible['_vendor_digest'].eq(entry['selected']).fillna(False)
    if wrong.any():
        raise ReplayDifference(f"Quarantined source row is visible for {entry['table']}/{key}/{boundary}")


def _check_selection(view: FinancialPIT, entry: dict, rows: pd.DataFrame, at: int) -> dict | None:
    key = _review_key(entry)
    issuer, period, vendor, effective = key
    table, day = str(entry['table']), int(entry['eligible_from'])
    applied = key in rows.attrs.get('applied_versions', ())
    if at > day:
        if applied:
            raise ReplayDifference(f'Reviewed row outlived its eligibility at {table}/{key}/{at}')
        return None
    if at == day and not applied:
        raise ReplayDifference(f'Vendor evidence changed for {table}/{key}')
    pair = view.supplements.issuer_transition(issuer, period) if view.supplements else None
    code = pair[int(at >= pair[2])] if pair else issuer
    current = rows.loc[rows.index.isin([(code, period)])]
    reviewed = (current.get('_review_vendor_date', pd.Series(pd.NA, index=current.index)).eq(vendor)
                & current.get('_review_available', pd.Series(pd.NA, index=current.index)).eq(effective))
    if at < day:
        if not current.empty and reviewed.any():
            raise ReplayDifference(f'Reviewed row is visible too early for {table}/{key}')
        return None
    operation = entry['operation']
    if operation not in ('exclude', 'withdraw'):
        if current.empty:
            raise ReplayDifference(f'Missing reviewed row for {table}/{key}')
        if reviewed.any():
            for name in str(entry['fields']).split('|'):
                if not current[name].eq(entry[name]).all():
                    raise ReplayDifference(f'Reviewed field differs for {table}/{name}/{key}')
        elif not current['_vendor_day'].gt(
                vendor if operation in ('select', 'combine') else entry['published_date']).all():
            raise ReplayDifference(f'Reviewed row is not selected for {table}/{key}')
    if operation == 'withdraw' and (current.empty or not current['_whole_blocked'].eq(True).all()):
        raise ReplayDifference(f'Reviewed withdrawal is not blocked for {table}/{key}')
    receipt = dict(table=table, key=key, eligible_from=day, before=_previous_day(day),
                   selected_day=int(current.available_date.iloc[0]) if not current.empty else None)
    if pd.notna(entry.get('eligible_until')):
        receipt['eligible_until'] = int(entry['eligible_until'])
    return receipt


def verify_disclosure_boundaries(view: FinancialPIT, *, records: list[dict] | None = None,
                                 on_error: Callable[[dict, Exception], None] | None = None,
                                 progress: Callable[[str], None] | None = None) -> list[dict]:
    """Share live observations for each partition/date and emit receipts in review order."""
    entries = records if records is not None else view.versions.records.to_dict('records')
    partitions: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, entry in enumerate(entries):
        partitions[str(entry['table']), int(entry['end_date'])].append(i)
    receipts: dict[int, dict] = {}
    errors: dict[int, tuple[int, Exception]] = {}

    def failed(index: int, rank: int, exc: Exception) -> None:
        if isinstance(exc, MaintenanceYield):
            raise exc
        # Preserve the first failing check per record: effective, preceding, quarantine, expiry.
        if index not in errors or rank < errors[index][0]:
            errors[index] = rank, exc.with_traceback(None)

    def selection_rank(index: int, at: int) -> int:
        day = int(entries[index]['eligible_from'])
        return 0 if at == day else 1 if at < day else 3

    tick = progress or _VALIDATION_PROGRESS.get()
    for (table, period), indices in partitions.items():
        plan: dict[int, _BoundaryDay] = defaultdict(_BoundaryDay)
        dates: set[int] | None = None
        for i in indices:
            entry = entries[i]
            try:
                _, _, vendor, effective = _review_key(entry)
                day = int(entry['eligible_from'])
                plan[day].selected.append(i)
                plan[_previous_day(day)].selected.append(i)
                until = entry.get('eligible_until')
                end = int(until) if pd.notna(until) else day
                if pd.notna(until):
                    plan[end].selected.append(i)
                if entry['operation'] in ('replace', 'exclude') or (entry['operation'] == 'move' and effective > vendor):
                    if dates is None:
                        dates = view.dates(table, period)
                    for at in {vendor, day, end} | {d for d in dates if vendor <= d <= end}:
                        plan[at].quarantined.append(i)
            except Exception as exc:
                failed(i, 2, exc)

        for number, at in enumerate(sorted(plan), 1):
            requests = plan[at]
            if tick:
                tick(f'{table}/{period}/asof={at} ({number}/{len(plan)})')
            try:
                visible = view.observations(table, period, at)
            except Exception as exc:
                for i in requests.selected:
                    failed(i, selection_rank(i, at), exc)
                for i in requests.quarantined:
                    failed(i, 2, exc)
                continue
            for i in requests.quarantined:
                try:
                    _check_quarantine(entries[i], visible, at)
                except Exception as exc:
                    failed(i, 2, exc)
            if not requests.selected:
                continue
            try:
                chosen, _ = view.select_observations(visible, table, period, at)
            except Exception as exc:
                for i in requests.selected:
                    failed(i, selection_rank(i, at), exc)
                continue
            for i in requests.selected:
                try:
                    receipt = _check_selection(view, entries[i], chosen, at)
                    if receipt is not None:
                        receipts[i] = receipt
                except Exception as exc:
                    failed(i, selection_rank(i, at), exc)

    result = []
    for i, entry in enumerate(entries):
        if i in errors:
            exc = errors[i][1]
            if on_error is None:
                raise exc
            on_error(entry, exc)
        else:
            result.append(receipts[i])
    return result


def _verify_indicator_import(root: Path) -> str:
    """Check the frozen vendor versions and their knowledge boundaries against the patch receipts."""
    from src.data.download.tushare.basic.financial_history import indicator_import_receipts
    from src.data.loader.financial_versions import source_row_digest
    from src.proj.db.io.vendor_versions import AVAILABLE_FROM, DOWNLOADED_AT

    digest = sha256()
    for source in indicator_import_receipts():
        period = int(source.stem.removeprefix('indicator-'))
        if progress := _VALIDATION_PROGRESS.get():
            progress(f'indicator-import/{period}')
        receipt = root / 'indicator-imports' / source.name
        payload = receipt.read_bytes()
        approved = json.loads(payload)
        rows = DB.load('financial', 'indicator', period, vendor_history=True, check_na_cols=False)
        if AVAILABLE_FROM not in rows:
            raise ReplayDifference(f'Frozen baseline is missing indicator version metadata for {period}')
        learned = rows.loc[rows[AVAILABLE_FROM].eq(approved['knowledge_day']) & rows[DOWNLOADED_AT].isna()]
        observed = Counter(source_row_digest(row) for row in learned.to_dict('records'))
        expected = Counter(approved['digests'])
        if not expected or sum(expected.values()) != approved['added'] or not expected <= observed:
            raise ReplayDifference(f'Frozen baseline is missing admitted indicator history for {period}')
        digest.update(payload)
    return digest.hexdigest()


def _scan_approval(scan: Path, frozen: dict) -> str:
    """Bind the reviewed clearance to exactly the run that is about to admit workers."""
    from src.ops.financial_pit_preflight import passed

    raw = (scan / 'report.json').read_bytes()
    report = json.loads(raw)
    proof = json.loads((scan / 'clearance.json').read_bytes())
    if (not passed(report) or report['through'] != frozen['through'] or proof['scope'] != frozen
            or proof['report'] != sha256(raw).hexdigest()
            or proof['disclosures'] != sha256((scan / 'disclosures.json').read_bytes()).hexdigest()):
        raise ReplayDifference('PIT clearance is incomplete or does not match the active generation')
    return report['identity']


def _run_inside(root: Path, *, scan_only: bool = False, adjusted: bool = False) -> None:
    from src.ops.financial_pit_preflight import passed, run_scan
    from src.ops.financial_replay_review import ReviewPending
    from src.data.loader.financial_versions import active_financial_versions, verified_replay_mounts
    from src.ops.factor_replay import worker_limit
    from src.ops.factor_replay_worker import replay_identity
    from src.ops.maintenance_jobs.factor_sequence import build as build_factor_sequence
    from src.ops.maintenance_jobs.financial_archive import replay_conflict_archive
    from src.ops.maintenance_jobs.financial_replay import run_reviewed
    from src.data.loader import financial_data as fin

    if os.environ.get(REPLAY_GENERATION_ENV) != str(root) or not verified_replay_mounts():
        raise ValueError('Reviewed replay requires an isolated data overlay')
    versions = active_financial_versions()
    if versions is None:
        raise ValueError('Reviewed replay requires Feather version corrections')
    policy = _policy(root)
    original = _ADJUSTED_BASE if adjusted else None
    if adjusted != _ADJUSTED_BASE.is_dir() or adjusted != (policy.get('adjfactor_mode') == 'reviewed'):
        raise ReplayDifference('Adjustment policy and frozen original mount disagree')
    formula_digest = sha256((root / _FORMULA_LEDGER).read_bytes()).hexdigest()
    if formula_digest != policy.get('formula_sha256'):
        raise ReplayDifference('Comparison policy does not match the frozen formula ledger')
    from src.proj import CALENDAR

    if int(CALENDAR.updated()) != policy.get('through'):
        raise ReplayDifference('Comparison policy does not match the frozen trading calendar cutoff')
    if not isinstance(policy.get('formula_carry'), dict):
        raise ReplayDifference('Comparison policy requires the reviewed formula statistics and block scope')
    with closing(sqlite3.connect(':memory:')) as pending:
        guard = _IsolatedCheckpoint(root, pending)
        token = _VALIDATION_PROGRESS.set((lambda item: guard(item=item)) if scan_only else None)
        try:
            scan = root / 'pit-scan'
            if scan_only:
                guard(task='financial_history_replay', stage='pit_scan', item='')
                view = FinancialPIT(versions, fin.INDI.supplements)

                def progress(done: int, total: int, item: str) -> None:
                    show_progress(guard, 'Financial PIT', done, total, 'partitions')
                    guard(item=item)

                result = run_scan(scan, view, policy['through'], progress=progress)
                if not passed(result):
                    return
            identity = replay_identity('financial')
            if identity.dirty is not False:
                raise ReplayDifference('A verified checkout is required for resumable replay')
            quote_days = list(map(int, CALENDAR.range(0, policy['through'], 'td', until_today=False)))
            step = None
            if original is not None:
                from src.data.util.prices.supplement import AdjfactorBook
                from src.ops.maintenance_jobs.financial_adjustments import _original, make_step, review_scope, reviewed_quotes
                from src.ops.maintenance_jobs.financial_price_history import PriceHistory

                book = AdjfactorBook()
                history = PriceHistory(book, original / 'first240.zip', policy['review_asof'], policy['through'])
                returns = review_scope(policy, book, original, quote_days, history)
                if scan_only:
                    history.verify_published(lambda day: _original(original, day), guard)
                    for day in returns['targets']['trade/day']:
                        guard(item=f'adjfactor/verify/{day}')
                        reviewed_quotes(book, original, returns, day, history)
                step = make_step(original, returns, history)
            else:
                returns = _return_scope(policy)
            frozen: dict = dict(source=policy['snapshot'], policy=sha256((root / 'comparison.json').read_bytes()).hexdigest(),
                                commit=identity.commit, inputs=identity.inputs, versions=versions.digest,
                                through=policy['through'], formula=formula_digest, financial_source=financial_snapshot_digest(),
                                full_cne5_v1=_cne5_sources(), returns=returns,
                                quotes=_quote_digest(quote_days, original, adjusted=adjusted),
                                st_source=STHistory.load(policy['through']).fingerprint(policy['through']),
                                indicator_import=_verify_indicator_import(root))
            if original is not None:
                from src.ops.maintenance_jobs.financial_consensus import check_grids, report_digest

                frozen['analyst_reports'] = report_digest(policy['through'], original)
                if report_digest(policy['through']) != frozen['analyst_reports']:
                    raise ReplayDifference('Analyst inputs differ from the frozen baseline')
                if scan_only:
                    from src.ops.maintenance_jobs import financial_bse_dependents

                    check_grids(policy['through'], guard, policy)
                    financial_bse_dependents.check_grids(policy['through'], guard)
            if scan_only:
                proof = dict(scope=frozen, report=sha256((scan / 'report.json').read_bytes()).hexdigest(),
                             disclosures=sha256((scan / 'disclosures.json').read_bytes()).hexdigest())
                atomic_bytes(scan / 'clearance.json', json.dumps(proof).encode())
                return
            frozen['pit_scan'] = _scan_approval(scan, frozen)
            _VALIDATION_PROGRESS.set(lambda item: guard(item=item))
            with _open_admission(root, frozen) as admission:
                guard.admission = admission
                if adjusted:
                    _check_adjusted_layer(root, admission, returns, complete=False)
                guard(task='financial_history_replay', stage='frozen_inputs')
                if worker_limit(guard, 'financial', 4) < 4:
                    raise MaintenanceYield('Waiting for headroom for four financial date workers')
                atomic_bytes(root / 'disclosure-boundaries.json', (scan / 'disclosures.json').read_bytes())
                with isolated_mmap_publication(PATH.interim, root / 'mmap-publication.json'):
                    with replay_conflict_archive():
                        state, detail = run_reviewed(guard) if step is None else run_reviewed(guard, adjfactor=step)
                    if state != 'complete':
                        raise ReplayDifference(detail)
                    guard(stage='factor_sequence', item='')
                    try:
                        sequence_state, sequence_detail = build_factor_sequence(guard, time(), allow_repair=False)
                    except ReviewPending as exc:
                        if not adjusted:
                            raise
                        # A manual replay has no scheduler to retry it. Keep all evidence
                        # and require the same manual command after decisions arrive.
                        raise MaintenanceYield(str(exc)) from exc
                guard(stage='validation', item='')
                financial_snapshot_digest.cache_clear()
                if _quote_digest(quote_days, original, adjusted=adjusted) != frozen['quotes']:
                    raise ReplayDifference('Frozen CNE5 quotes changed during replay')
                if _cne5_sources() != frozen['full_cne5_v1']:
                    raise ReplayDifference('Frozen CNE5 sources changed during replay')
                if replay_identity('financial') != identity:
                    raise ReplayDifference('Checkout or inputs changed during the reviewed replay')
                if sequence_state != 'complete':
                    raise ReplayDifference(sequence_detail)
                _verify_publications(root, admission)
                if adjusted:
                    _check_adjusted_layer(root, admission, returns, complete=True)
                atomic_bytes(root / 'computed.json', json.dumps(dict(
                    state=state, detail=detail, factor_sequence=sequence_detail, **frozen,
                )).encode())
                Logger.info(detail)
        finally:
            _VALIDATION_PROGRESS.reset(token)
            guard.close()


def _isolated_command(root: Path, baseline: Path, checkout: Path, executable: str, *,
                      scan_output: Path | None = None) -> list[str]:
    """Mount pinned baseline inputs as overlay lower dirs on the usual project paths."""
    from src.data.download.tushare.basic.financial_history import indicator_import_receipts

    if not baseline.is_dir() or root.is_relative_to(baseline) or baseline.is_relative_to(root) or baseline == PATH.production:
        raise ValueError('Use a separate frozen baseline and replay directory')
    policy = _policy(root)
    if policy.get('adjfactor_mode') == 'reviewed' and baseline.name != _ADJUSTED_GENERATION:
        raise ReplayDifference('The managed generation cannot consume adjustment inputs')
    if (baseline / 'snapshot-id').read_text().strip() != policy['snapshot']:
        raise ValueError('Baseline identity differs from the reviewed comparison policy')
    formula = baseline / _FORMULA_LEDGER
    if formula.is_symlink() or not formula.is_file() or sha256(formula.read_bytes()).hexdigest() != policy.get('formula_sha256'):
        raise ReplayDifference('A matching frozen formula ledger is required before starting financial replay')
    _prepare_generation(root, baseline)
    args = [executable, '--unshare-user', '--unshare-pid', '--unshare-net', '--unshare-ipc', '--unshare-uts',
            '--disable-userns', '--new-session', '--die-with-parent', '--cap-drop', 'ALL',
            '--ro-bind', '/', '/', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--tmpfs', '/run']
    for name, target in zip(_LAYERS, (PATH.data, PATH.interim, PATH.result)):
        lower = baseline / name
        if not lower.is_dir() or lower.is_symlink():
            raise ValueError(f'Frozen lower directory required: {lower}')
        upper = root / f'{name}-upper'
        work = root / f'{name}-work'
        args.extend(['--overlay-src', str(lower), '--overlay', str(upper), str(work), str(target)])
    for name, target in [('runtime', PATH.local), ('logs', PATH.logs)]:
        scratch = root / name
        args.extend(['--bind', str(scratch), str(target)])
    for name in _checkout_mounts(checkout):
        args.extend(['--ro-bind', str(checkout / name), str(PATH.main / name)])
    args.extend(['--bind', str(root), _MOUNTED_ROOT])
    adjusted = policy.get('adjfactor_mode') == 'reviewed'
    if adjusted:
        args.extend(['--ro-bind', str(baseline / 'data'), str(_ADJUSTED_BASE / 'data')])
        if 'price_history' in policy:
            args.extend(['--ro-bind', str(baseline / 'interim'), str(_ADJUSTED_BASE / 'interim')])
            evidence = baseline / 'first240.zip'
            if evidence.is_symlink() or not evidence.is_file():
                raise ReplayDifference('Missing or linked price publication evidence')
            args.extend(['--ro-bind', str(evidence), str(_ADJUSTED_BASE / 'first240.zip')])
    if scan_output is not None:
        args.extend(['--bind', str(scan_output), f'{_MOUNTED_ROOT}/pit-scan'])
    if receipts := indicator_import_receipts():
        args.extend(['--ro-bind', str(receipts[0].parent), f'{_MOUNTED_ROOT}/indicator-imports'])
    args.extend([
                 '--ro-bind', str(root / 'comparison.json'), f'{_MOUNTED_ROOT}/comparison.json',
                 '--ro-bind', str(formula), f'{_MOUNTED_ROOT}/{_FORMULA_LEDGER}',
                 '--setenv', REPLAY_GENERATION_ENV, _MOUNTED_ROOT, '--setenv', 'LEARNDL_FINANCIAL_VERSION_POLICY', 'reviewed',
                 '--unsetenv', 'LEARNDL_MAINTENANCE_FD', '--unsetenv', 'LEARNDL_MANAGED_RUN',
                 '--chdir', str(PATH.main), '--', sys.executable, '-B', '-m',
                 'src.ops.financial_version_replay', '--inside', _MOUNTED_ROOT])
    if adjusted:
        args.append('--start-adjusted')
    if scan_output is not None:
        args.append('--scan-only')
    return args


def _prepare_generation(root: Path, baseline: Path) -> None:
    """Create an empty generation or verify that its overlays and receipts still belong together."""
    marker = root / 'generation.json'
    admission = root / 'admission.sqlite'
    folders = {name: root / name for name in _GENERATION_DIRS}
    if any(path.is_symlink() for path in folders.values()):
        raise ReplayDifference('Replay generation cannot include a linked state directory')
    if (root / 'mmap-publication.json').exists():
        raise ReplayDifference('Replay generation has an interrupted DataBlock publication')
    if not marker.exists():
        if admission.exists() or any(path.exists() and any(path.iterdir()) for path in folders.values()):
            raise ReplayDifference('Replay state exists without its generation identity')
        for path in folders.values():
            path.mkdir(exist_ok=True)
    if any(not path.is_dir() for path in folders.values()):
        raise ReplayDifference('Replay generation is missing an overlay or runtime directory')
    identities = {name: _path_identity(path) for name, path in folders.items()}
    identity = {'baseline': str(baseline), 'directories': identities}
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ReplayDifference('Replay generation directories or baseline changed during resume')
        if admission.is_symlink() or admission.exists() and not admission.is_file():
            raise ReplayDifference('Replay admission record must be a regular file')
        if admission.is_file():
            with closing(sqlite3.connect(f'{admission.as_uri()}?mode=ro', uri=True)) as db:
                _frozen_admission(db)
        elif any(any(path.iterdir()) for name, path in folders.items() if name != 'logs'):
            raise ReplayDifference('Replay outputs or receipts exist without the admission record')
    else:
        atomic_bytes(marker, json.dumps(identity).encode(), replace=False)


class _ManualCheckpoint(Checkpoint):
    """Use the host compute gate without publishing over a managed run."""

    def _publish(self, status, reached_at, *, reason=None, force=False):
        if reason and reached_at - self.last_report >= 30:
            Logger.info(f'Financial replay {status}: {reason}')
            self.last_report = reached_at

    def parallel_observation(self, workers, events, *, force=False):
        # Manual diagnostics must not replace the managed task's live activity.
        pass


def _forward_progress(guard: Checkpoint, state: dict, previous: int) -> int:
    """Relay isolated work and live workers, advancing the watchdog only at a new boundary."""
    count = state['checkpoints']
    metrics = dict(state.get('factor_replay') or {}, isolated_checkpoints=count)
    activity = state.get('factor_replay_activity')
    guard.work_progress = state.get('work_progress')
    guard.position.update(stage=state.get('stage'), item=state.get('item'), work_progress=guard.work_progress)
    if activity is None:
        guard.position.pop('factor_replay_activity', None)
    if count != previous:
        guard.parallel_boundary(metrics)
    else:
        guard.position['factor_replay'] = metrics
    if activity is not None:
        guard.parallel_observation(activity['workers'], activity['events'], force=True)
    return count


def _coordinate(root: Path, work: Path, command: list[str], guard: Checkpoint) -> int:
    """Forward yield requests until the pinned process hands back its lease."""
    marker = work / 'yield'
    marker.unlink(missing_ok=True)
    guard.position.pop('factor_replay', None)
    task = guard.position.get('task') or 'financial_history_replay'
    guard(task=task, stage='isolated_replay', item='')
    progress = work / 'progress.json'
    # A resumed generation can still contain the previous process's last report.
    previous = progress.read_bytes() if progress.is_file() else None
    last_checkpoint = 0
    with subprocess.Popen(command) as child:
        try:
            code = None
            while code is None:
                try:
                    code = child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if guard.parallel_drain_requested() or (root / 'stop').exists():
                        atomic_bytes(marker, b'priority work\n')
                        continue
                if progress.is_file() and (payload := progress.read_bytes()) != previous:
                    last_checkpoint = _forward_progress(guard, json.loads(payload), last_checkpoint)
                    previous = payload
        finally:
            if child.poll() is None:
                atomic_bytes(marker, b'parent exit\n')
                child.wait()
    if code == _DEFERRED:
        marker.unlink(missing_ok=True)
        raise MaintenanceYield('Isolated financial replay reached a safe checkpoint')
    return code


def _scan_request(commit: str, root: Path, baseline: Path) -> str:
    """Identify frozen files, ignoring link-count changes when live partitions are replaced."""
    folder = baseline / 'data' / DB.DBPath.Parent('financial', 'income').parent.relative_to(PATH.data)
    digest = sha256(commit.encode() + (root / 'comparison.json').read_bytes()
                    + (baseline / 'snapshot-id').read_bytes())
    for path in sorted(folder.rglob('*.feather')):
        stat = path.stat()
        digest.update(f'{path.relative_to(folder)} {stat.st_dev} {stat.st_ino} {stat.st_mtime_ns} {stat.st_size}\n'.encode())
    return digest.hexdigest()


def _verify_frozen_st(root: Path, scope: dict) -> None:
    """Require the ST source pinned at snapshot review or in a prior admission."""
    policy = _policy(root)
    expected = policy.get('st_source')
    admission = root / 'admission.sqlite'
    if expected is None and admission.is_file():
        with closing(sqlite3.connect(admission.as_uri() + '?mode=ro', uri=True)) as db:
            expected = _frozen_admission(db).get('st_source')
    if (not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected)
            or scope.get('st_source') != expected or scope.get('through') != policy['through']
            or scope.get('source') != policy['snapshot']):
        raise ReplayDifference('Frozen ST source does not match the reviewed snapshot')


def _confirmed_report(scan: Path, request: str) -> bool:
    """Only a completed handoff may announce a successful scan, even after a parent restart."""
    path = scan / 'report.json'
    stamp = scan / 'reviewed-input'
    if not stamp.is_file() or not path.is_file():
        return False
    raw = path.read_bytes()
    if stamp.read_text() != request + sha256(raw).hexdigest():
        return False
    from src.ops.financial_pit_preflight import passed

    if passed(json.loads(raw)):
        try:
            _scan_approval(scan, json.loads((scan / 'clearance.json').read_bytes())['scope'])
        except (OSError, ValueError, KeyError, TypeError, ReplayDifference):
            return False
    return True


def _generation_commit(root: Path, head: str) -> str:
    """Resume the reviewed checkout, never relabel its scan or factor receipts as a newer commit."""
    from src.ops.patch_ledger import git

    start = root / 'operator-start.json'
    admission = root / 'admission.sqlite'
    if start.is_symlink() or admission.is_symlink():
        raise ReplayDifference('Linked financial replay identity')
    if not (start.exists() or admission.exists()):
        return head
    policy = _policy(root)
    digest = sha256((root / 'comparison.json').read_bytes()).hexdigest()
    commits = []
    if start.exists():
        record = json.loads(start.read_bytes())
        if (record.get('policy') != digest or record.get('snapshot') != policy['snapshot']
                or record.get('through') != policy['through']):
            raise ReplayDifference('Operator start does not match the frozen replay policy')
        commits.append(record.get('commit'))
    if admission.exists():
        with closing(sqlite3.connect(admission.as_uri() + '?mode=ro', uri=True)) as db:
            scope = _frozen_admission(db)
        if (scope.get('policy') != digest or scope.get('source') != policy['snapshot']
                or scope.get('through') != policy['through']):
            raise ReplayDifference('Admitted replay does not match its frozen policy')
        commits.append(scope.get('commit'))
    commit = commits[0]
    if (not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}(?:[0-9a-f]{24})?', commit)
            or any(value != commit for value in commits)):
        raise ReplayDifference('Missing or inconsistent financial replay commit')
    if commit != head:
        try:
            git(PATH.main, 'merge-base', '--is-ancestor', commit, head)
        except subprocess.CalledProcessError as exc:
            raise ReplayDifference('Frozen replay commit is unavailable or outside the installed history') from exc
    return commit


def _checkout_mounts(checkout: Path) -> tuple[str, ...]:
    """A historical checkout needs its own read-only Git index as well as its tracked files."""
    from src.ops.patch_ledger import git

    if not (checkout / '.git').is_dir():
        return _CODE_DIRS
    names = tuple(git(checkout, 'ls-tree', '-z', '--name-only', 'HEAD').decode().rstrip('\0').split('\0'))
    reserved = {'.git', '.local_resources', '.secret', '.venv', '.logs', 'data', 'results', 'models', 'diagnostic'}
    if (not set(_CODE_DIRS).issubset(names) or reserved.intersection(names)
            or any(not name or '/' in name or (checkout / name).is_symlink() for name in names)):
        raise ReplayDifference('Unexpected top-level paths in frozen replay checkout')
    return ('.git', *names)


def _stage_checkout(checkout: Path, commit: str, head: str) -> None:
    """Keep the host checkout untouched, including when the coordinator has been upgraded."""
    from src.ops.patch_ledger import git

    if commit == head:
        archive = checkout / 'checkout.tar'
        with archive.open('wb') as stream:
            subprocess.run(['git', 'archive', commit, *_CODE_DIRS], cwd=PATH.main, stdout=stream, check=True)
        with tarfile.open(archive) as source:
            source.extractall(checkout, filter='data')
        archive.unlink()
        return
    # capture_launch() in the isolated interpreter and every worker must see the actual old HEAD.
    git(PATH.main, 'clone', '--local', '--no-checkout', '--quiet', str(PATH.main), str(checkout), timeout=120)
    git(checkout, 'checkout', '--quiet', '--detach', commit, timeout=120)
    if (git(checkout, 'rev-parse', 'HEAD').decode().strip() != commit
            or git(checkout, 'status', '--porcelain', '--untracked-files=normal')):
        raise ReplayDifference('Cannot verify clean frozen replay checkout')
    Logger.info(f'Resuming isolated financial replay at {commit} under coordinator {head}')


def _check_values_hold(root: Path) -> None:
    if (root / VALUES_HOLD).exists() or (root / 'values-handoff.json').exists():
        raise ReplayDifference(f'Financial replay held after values pending operator handoff: {root}')
    if root.name == _ADJUSTED_GENERATION:
        from src.ops.history_control import handoff, require_hold
        from src.ops.scheduling.config import runtime_dir

        try:
            handoff(root)
            require_hold(runtime_dir() / 'data-maintenance')
        except (ValueError, OSError, TypeError, AttributeError, sqlite3.Error) as exc:
            raise ReplayDifference(f'Financial replay held after values pending operator handoff: {exc}') from exc


def _launch(root: Path, baseline: Path, guard: Checkpoint, *, scan_only: bool = False, force: bool = False,
            adjusted: bool = False, managed: bool = False) -> None:
    """Run a pinned overlay while the parent holds the ordinary production compute gate."""
    from src.ops.financial_pit_preflight import passed, queue_report
    from src.ops.scheduling.config import runtime_dir
    from src.ops.patch_admission import business_lease
    from src.ops.patch_ledger import git

    from src.ops.history_control import JOINT_COMPUTE, MANAGED_OWNER, managed_commit

    if adjusted:
        if ((managed and (guard.position.get('task') != JOINT_COMPUTE or isinstance(guard, _ManualCheckpoint)))
                or (not managed and not isinstance(guard, _ManualCheckpoint))
                or root != PATH.lc_machine / 'financial_version_replays' / _ADJUSTED_GENERATION
                or baseline != PATH.lc_machine / 'financial_version_snapshots' / _ADJUSTED_GENERATION
                or root.resolve() != root or baseline.resolve() != baseline
                or _policy(root).get('adjfactor_mode') != 'reviewed'):
            raise ReplayDifference('Manual adjustment replay requires its own frozen generation')
    elif root.name == _ADJUSTED_GENERATION:
        raise ReplayDifference('Adjustment replay requires an explicit separate manual launch')
    with portalocker.Lock(root.parent / 'reviewed-replay.lock', timeout=0):
        if adjusted and not managed and (root / MANAGED_OWNER).exists():
            raise ReplayDifference('The joint generation belongs to continuous maintenance')
        pinned_commit = managed_commit(root) if managed else None
        if not scan_only:
            _check_values_hold(root)
        scan = root / 'pit-scan'
        if scan.is_symlink():
            raise ReplayDifference('Unexpected PIT scan link')
        if ((root / 'paused.json').exists() and not scan_only) or (root / 'computed.json').exists():
            raise ReplayDifference(f'Financial replay is already paused or complete: {root}')
        executable = preflight()
        with business_lease(runtime_dir(), root=PATH.main), TemporaryDirectory(dir=root) as pinned:
            checkout = Path(pinned)
            head = git(PATH.main, 'rev-parse', 'HEAD').decode().strip()
            if git(PATH.main, 'status', '--porcelain', '--untracked-files=normal'):
                raise ReplayDifference('Commit the reviewed replay inputs before launching this generation')
            commit = _generation_commit(root, head)
            if pinned_commit is not None:
                git(PATH.main, 'merge-base', '--is-ancestor', pinned_commit, head)
                if any((root / name).exists() for name in ('operator-start.json', 'admission.sqlite')) and commit != pinned_commit:
                    raise ReplayDifference('Continuous owner differs from the admitted replay commit')
                commit = pinned_commit
            request = _scan_request(commit, root, baseline)
            stamp = scan / 'reviewed-input'
            report = scan / 'report.json'
            completed = _confirmed_report(scan, request)
            if (root / 'admission.sqlite').exists():
                if not completed or not passed(json.loads(report.read_bytes())):
                    raise ReplayDifference('Preserving admitted replay: scan or input identity changed')
                with closing(sqlite3.connect((root / 'admission.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
                    frozen = _frozen_admission(db)
                identity = frozen.pop('pit_scan', None)
                if _scan_approval(scan, frozen) != identity:
                    raise ReplayDifference('Preserving admitted replay: scan differs from admission')
            if completed or (report.is_file() and not passed(json.loads(report.read_bytes()))):
                if not adjusted:
                    queue_report(scan)
                if completed and scan_only and not force:
                    return
            _stage_checkout(checkout, commit, head)
            if completed and not force:
                result = json.loads(report.read_bytes())
                Logger.info('Reusing the completed frozen PIT scan. Admission will verify all input digests.')
            else:
                # Always use disposable upper layers for the scan. A pause or priority exit
                # cannot create an unadmitted factor generation or alter earlier receipts.
                scan.mkdir(exist_ok=True)
                work = checkout / 'diagnostic'
                atomic_bytes(work / 'comparison.json', (root / 'comparison.json').read_bytes())
                command = _isolated_command(work, baseline, checkout, executable, scan_output=scan)
                code = _coordinate(root, work, command, guard)
                if code or not report.is_file():
                    raise ReplayDifference('Isolated PIT scan failed, no factor workers admitted')
                raw = report.read_bytes()
                result = json.loads(raw)
                if request != _scan_request(commit, root, baseline):
                    raise ReplayDifference('The frozen financial inventory changed during the scan')
                if passed(result):
                    _scan_approval(scan, json.loads((scan / 'clearance.json').read_bytes())['scope'])
                if not result['errors']:
                    atomic_bytes(stamp, (request + sha256(raw).hexdigest()).encode())
                if not adjusted:
                    queue_report(scan)
            if scan_only:
                return
            if not passed(result):
                message = (f"PIT preflight failed: {len(result['errors'])} errors, "
                           f"{sum(i['blocking'] for i in result['issues'])} unresolved intervals")
                atomic_bytes(root / 'paused.json', json.dumps(dict(at=time(), reason=message)).encode())
                raise ReplayDifference(message)
            if (root / 'paused.json').exists() or (root / 'stop').exists():
                raise ReplayDifference('Financial replay was paused during preflight')
            # Only the frozen snapshot is mounted for computation. Never compare
            # with today's production data, even when resuming after a daily update.
            scope = json.loads((scan / 'clearance.json').read_bytes())['scope']
            try:
                _verify_frozen_st(root, scope)
            except ReplayDifference as exc:
                atomic_bytes(root / 'paused.json', json.dumps(dict(at=time(), reason=str(exc))).encode())
                raise
            _check_values_hold(root)
            if adjusted and not (root / 'operator-start.json').exists():
                policy = _policy(root)
                atomic_bytes(root / 'operator-start.json', json.dumps(dict(
                    policy=sha256((root / 'comparison.json').read_bytes()).hexdigest(),
                    snapshot=policy['snapshot'], through=policy['through'], commit=commit)).encode(), replace=False)
            command = _isolated_command(root, baseline, checkout, executable)
            code = _coordinate(root, root, command, guard)
            if code or not (root / 'computed.json').is_file():
                atomic_bytes(root / 'paused.json', json.dumps(dict(code=code, at=time())).encode())
                raise ReplayDifference(f'Financial replay paused at {root}')


def run_joint_managed(guard: Checkpoint, _slot: float) -> tuple[str, str]:
    """Run the existing authorized joint replay through the managed progress and lease path."""
    from src.ops.history_control import compute_wait_reason

    root = PATH.lc_machine / 'financial_version_replays' / _ADJUSTED_GENERATION
    baseline = PATH.lc_machine / 'financial_version_snapshots' / _ADJUSTED_GENERATION
    if reason := compute_wait_reason(root):
        return 'paused', reason
    try:
        _launch(root, baseline, guard, adjusted=True, managed=True)
    except portalocker.LockException:
        return 'waiting on data', 'Joint replay is handing over the coordinator lock'
    except MaintenanceYield:
        if reason := compute_wait_reason(root):
            return 'paused', reason
        raise
    except (ReplayDifference, OSError, ValueError, sqlite3.Error) as exc:
        if not (root / 'paused.json').exists():
            atomic_bytes(root / 'paused.json', json.dumps(dict(at=time(), reason=str(exc))).encode(),
                         replace=False)
        return 'paused', str(exc)
    return 'waiting on data', 'Joint replay awaiting acceptance and production cutover'


def run_managed(guard: Checkpoint, _slot: float) -> tuple[str, str]:
    """Resume the single admitted v4 generation and hold dependent production jobs."""
    from src.data.download.tushare.basic.financial_history import indicator_import_pending

    root = PATH.lc_machine / 'financial_version_replays' / 'v4'
    baseline = PATH.lc_machine / 'financial_version_snapshots' / 'v4'
    if (root / VALUES_HOLD).exists() or (root / 'values-handoff.json').exists():
        return 'paused', f'Financial replay held after values pending operator handoff: {root}'
    if (root / 'paused.json').exists():
        if (root / 'admission.sqlite').is_file():
            return 'paused', f'Financial replay awaiting review after admission: {root}'
        if ((root / 'focus-v4').is_file() and baseline_ready(PATH.lc_machine)
                and not any((root / name).exists() for name in ('computed.json', 'stop'))):
            try:
                _launch(root, baseline, guard, scan_only=True)
            except (portalocker.LockException, ReplayDifference) as exc:
                return 'paused', f'PIT scan waiting, previous pause retained: {exc}'
            report = root / 'pit-scan' / 'report.json'
            if report.is_file():
                result = json.loads(report.read_bytes())
                blocked = sum(i['blocking'] for i in result['issues'])
                if blocked or result['errors']:
                    return 'paused', f"PIT scan: {blocked} unresolved intervals, {len(result['errors'])} errors. {report}"
                return 'paused', f'PIT scan passed. Verify generation admission before resuming: {root}'
        return 'paused', f'Financial replay awaiting review: {root}'
    if (root / 'computed.json').exists():
        return 'waiting on data', f'Financial replay awaiting acceptance and production cutover: {root}'
    if not baseline_ready(PATH.lc_machine):
        return 'waiting on data', WAITING_FOR_BASELINE
    if indicator_import_pending():
        return 'waiting on data', 'Financial replay requires all six indicator import receipts'
    try:
        _launch(root, baseline, guard)
    except portalocker.LockException:
        return 'waiting on data', f'Financial replay generation already has a coordinator: {root}'
    except ReplayDifference as exc:
        if (root / 'paused.json').exists() or (root / VALUES_HOLD).exists():
            return 'paused', str(exc)
        raise
    return 'waiting on data', f'Financial replay awaiting acceptance and production cutover: {root}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--start-adjusted', action='store_true', help='Manually run the separate reviewed adjustment generation')
    parser.add_argument('--prioritize', action='store_true', help='Request a safe handoff from Huatai backfill')
    parser.add_argument('--scan-only', action='store_true', help='Check frozen statements without resuming any replay')
    parser.add_argument('--inside', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.inside:
        from src.ops.financial_version_replay import _run_inside as run_isolated

        try:
            run_isolated(root, scan_only=args.scan_only, adjusted=args.start_adjusted)
        except MaintenanceYield as exc:
            Logger.info(str(exc))
            return _DEFERRED
        return 0
    generation = _ADJUSTED_GENERATION if args.start_adjusted else 'v4'
    if args.start_adjusted and args.prioritize:
        parser.error('Manual adjustment replay cannot request v4 priority')
    expected = PATH.lc_machine / 'financial_version_replays' / generation
    baseline = PATH.lc_machine / 'financial_version_snapshots' / generation
    if root != expected or args.baseline is None or args.baseline.resolve() != baseline:
        parser.error(f'Use the designated {generation} generation and frozen baseline')
    if args.scan_only and args.prioritize:
        parser.error('A diagnostic scan cannot request replay priority')
    if args.prioritize:
        if not baseline_ready(PATH.lc_machine) or any((root / name).exists()
                                                       for name in (VALUES_HOLD, 'paused.json', 'computed.json', 'stop')):
            parser.error('An admitted, unpaused v4 generation is required for priority')
        atomic_bytes(root / PRIORITY_REQUEST, b'operator requested v4 priority\n')
    guard = _ManualCheckpoint()
    try:
        if args.scan_only:
            from src.ops.financial_pit_preflight import passed

            _launch(root, baseline, guard, scan_only=True, force=True, adjusted=args.start_adjusted)
            return 0 if passed(json.loads((root / 'pit-scan' / 'report.json').read_bytes())) else 1
        if args.start_adjusted:
            _launch(root, baseline, guard, adjusted=True)
            return 0 if (root / 'computed.json').is_file() else 1
        status, detail = run_managed(guard, time())
        Logger.info(detail)
        return 1 if status == 'paused' or not (root / 'computed.json').is_file() else 0
    except MaintenanceYield as exc:
        Logger.info(str(exc))
        return _DEFERRED
    finally:
        guard.close()


if __name__ == '__main__':
    raise SystemExit(main())
