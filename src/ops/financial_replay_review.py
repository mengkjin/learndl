"""Persist isolated numerical deltas before publication and gate v4 acceptance on their review."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sqlite3
from typing import TypedDict

import pandas as pd

from src.ops.financial_replay_admission import REPLAY_GENERATION_ENV
from src.ops.financial_version_replay import (
    ReplayDifference, _IsolatedCheckpoint, _frozen_admission, _policy, check_factor_difference,
)
from src.proj import Logger
from src.shared.file_ops import atomic_bytes

__all__ = ['ReviewPending', 'begin_review', 'compare_values', 'require_review', 'ReviewSummary', 'verify_review']


class ReviewPending(ReplayDifference):
    """Calculation is complete but the operator has not reviewed every numerical change."""


def _active(guard: object) -> bool:
    if not isinstance(guard, _IsolatedCheckpoint):
        return False
    if os.environ.get(REPLAY_GENERATION_ENV) != str(guard.root):
        raise ReplayDifference('Financial replay review is outside the isolated generation')
    mode = _policy(guard.root).get('numeric_review', 'strict')
    if mode not in ('strict', 'before_acceptance'):
        raise ReplayDifference('Invalid numerical review mode')
    return mode == 'before_acceptance'


def _digest(value: object) -> str:
    return sha256(json.dumps(value, allow_nan=False, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def _check_scope(root: Path, db: sqlite3.Connection) -> str:
    scope = _frozen_admission(db)
    if scope['policy'] != sha256((root / 'comparison.json').read_bytes()).hexdigest():
        raise ReplayDifference('Financial comparison policy changed')
    return _digest(scope)


def begin_review(guard: _IsolatedCheckpoint) -> None:
    """Use the coordinator's own admission transaction store across priority yields."""
    if not _active(guard):
        return
    db = guard.admission
    scope = _check_scope(guard.root, db)
    marker = guard.root / 'value-review-scope'
    if marker.is_symlink() or (marker.exists() and marker.read_text() != scope):
        raise ReplayDifference('Invalid numerical review scope')
    if not marker.exists():
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS value_review (scope TEXT PRIMARY KEY, batches INTEGER, rows INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS value_batches (factor TEXT, day INTEGER, size INTEGER, digest TEXT, '
                       'PRIMARY KEY(factor, day)) WITHOUT ROWID')
            db.execute('CREATE TABLE IF NOT EXISTS value_changes (factor TEXT, day INTEGER, secid INTEGER, '
                       'old_value REAL, new_value REAL, PRIMARY KEY(factor, day, secid)) WITHOUT ROWID')
            db.execute('INSERT OR IGNORE INTO value_review VALUES (?,0,0)', (scope,))
        atomic_bytes(marker, scope.encode())
    _counts(db, scope)
    Logger.info('Isolated value changes require review before financial replay acceptance')


def _counts(db: sqlite3.Connection, scope: str) -> tuple[int, int]:
    row = db.execute('SELECT scope, batches, rows FROM value_review').fetchall()
    actual = db.execute('SELECT count(*), coalesce(sum(size),0) FROM value_batches').fetchone()
    if row != [(scope, *actual)]:
        raise ReplayDifference('Numerical review inventory changed')
    return actual


def _number(value: float) -> float | None:
    if pd.isna(value):
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ReplayDifference('Non-finite financial factor value')
    return number if number else 0.0


def compare_values(guard: object, name: str, day: int, before: pd.Series, after: pd.Series) -> None:
    """Defer only numerical differences on identical, unique security grids."""
    if not isinstance(guard, _IsolatedCheckpoint) or not _active(guard):
        check_factor_difference(name, day, before, after)
        return
    if (not before.index.is_unique or not after.index.is_unique or before.index.hasnans or after.index.hasnans
            or len(before.index.symmetric_difference(after.index))):
        raise ReplayDifference(f'Financial replay universe changed at {name}/{day}')
    right = after.reindex(before.index)
    changed = ~(before.eq(right).fillna(False) | (before.isna() & right.isna()))
    if not changed.any():
        # A resumed publication may already contain the new values. Keep the original evidence.
        return
    rows = []
    for code, old, new in zip(before.index[changed], before[changed], right[changed], strict=True):
        if not isinstance(code, Integral):
            raise ReplayDifference(f'Invalid security at {name}/{day}')
        rows.append((int(code), _number(old), _number(new)))
    rows.sort()
    digest = _digest([name, int(day), rows])
    db = guard.admission
    key = (name, int(day))
    prior = db.execute('SELECT digest FROM value_batches WHERE factor=? AND day=?', key).fetchone()
    if prior:
        if prior != (digest,):
            raise ReplayDifference(f'Inconsistent numerical retry at {name}/{day}')
        return
    with db:
        db.executemany('INSERT INTO value_changes VALUES (?,?,?,?,?)', ((*key, *row) for row in rows))
        db.execute('INSERT INTO value_batches VALUES (?,?,?,?)', (*key, len(rows), digest))
        if db.execute('UPDATE value_review SET batches=batches+1, rows=rows+?', (len(rows),)).rowcount != 1:
            raise ReplayDifference('Missing numerical review identity')


def _approvals(root: Path, scope: str) -> dict:
    path = root / 'value-approvals.json'
    if path.is_symlink():
        raise ReplayDifference('Linked numerical review decisions')
    if not path.exists():
        return {}
    record = json.loads(path.read_bytes())
    if record.get('scope') != scope or not isinstance(record.get('decisions'), dict):
        raise ReplayDifference('Numerical decisions do not match this replay')
    return record['decisions']


class ReviewSummary(TypedDict):
    scope: str
    batches: int
    rows: int
    pending: dict[str, dict]


def verify_review(root: Path, db: sqlite3.Connection, *, progress: Callable[[str], None] | None = None) -> ReviewSummary:
    """Reconcile approvals and individual security values without publishing a decision."""
    scope = _check_scope(root, db)
    marker = root / 'value-review-scope'
    if marker.is_symlink() or marker.read_text() != scope:
        raise ReplayDifference('Missing numerical review scope')
    batches, total = _counts(db, scope)
    if db.execute('SELECT count(*) FROM value_changes').fetchone() != (total,):
        raise ReplayDifference('Numerical evidence count changed')
    decisions = _approvals(root, scope)
    pending = {}
    for name, day, size, digest in db.execute('SELECT factor,day,size,digest FROM value_batches ORDER BY factor,day'):
        item = f'{name}/{day}'
        if progress is not None:
            progress(item)
        rows = db.execute('SELECT secid,old_value,new_value FROM value_changes '
                          'WHERE factor=? AND day=? ORDER BY secid', (name, day)).fetchall()
        if len(rows) != size or _digest([name, day, rows]) != digest:
            raise ReplayDifference(f'Numerical review evidence changed at {item}')
        decision = decisions.pop(item, None)
        if decision is None:
            pending[item] = dict(rows=size, digest=digest)
        elif (not isinstance(decision, dict) or decision.get('digest') != digest
              or decision.get('accept') is not True or not isinstance(decision.get('evidence'), str)
              or not decision['evidence'].strip()):
            raise ReplayDifference(f'Unverified numerical decision at {item}')
    if decisions:
        raise ReplayDifference('Numerical decisions include unknown factor dates')
    return ReviewSummary(scope=scope, batches=batches, rows=total, pending=pending)


def require_review(guard: object) -> None:
    """After all isolated calculations, withhold computed.json until every batch is explained."""
    if not isinstance(guard, _IsolatedCheckpoint) or not _active(guard):
        return
    summary = verify_review(guard.root, guard.admission, progress=lambda item: guard(item=f'value-review/{item}'))
    pending = summary['pending']
    atomic_bytes(guard.root / 'value-review.json', json.dumps(summary, sort_keys=True).encode())
    if _policy(guard.root).get('adjfactor_mode') == 'reviewed':
        from src.ops.maintenance_jobs.financial_roster import require

        require(guard)
    if pending:
        raise ReviewPending(f'Isolated calculation finished with {len(pending)} factor dates pending value review')
