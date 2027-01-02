"""Two independent reviews of consensus grid corrections in the manual adjusted generation."""
from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path
import sqlite3

import pandas as pd

from src.ops import financial_replay_review as review
from src.ops import financial_version_replay as replay
from src.ops.financial_version_replay import ReplayDifference
from src.proj import DB, Load, PATH
from src.shared.file_ops import atomic_bytes, real_tree

from .financial_consensus import FORECASTS

__all__ = ['check_scope', 'record', 'require', 'verify']


def _rules(policy: dict) -> dict:
    rules = policy.get('consensus_roster', {})
    if not isinstance(rules, dict) or (rules and (policy.get('adjfactor_mode') != 'reviewed'
                                                 or policy.get('numeric_review') != 'before_acceptance')):
        raise ReplayDifference('Invalid adjusted roster policy')
    return rules


def _check_item(item: str, rule: dict, missing: list[int], extra: list[int]) -> None:
    if (item.partition('/')[0] not in FORECASTS or not isinstance(rule, dict)
            or set(rule) != {'missing', 'extra', 'evidence'} or not (missing or extra)
            or not isinstance(rule['evidence'], str) or not rule['evidence'].strip()
            or rule['missing'] != missing or rule['extra'] != extra
            or any(type(code) is not int for code in rule['missing'] + rule['extra'])):
        raise ReplayDifference(f'Unreviewed consensus grid at {item}')


def check_scope(policy: dict, observed: dict[str, tuple[list[int], list[int]]]) -> None:
    """The operator must identify every missing and removed security before calculation."""
    rules = _rules(policy)
    if rules.keys() != observed.keys():
        raise ReplayDifference(f'Unexpected consensus roster scope: {sorted(rules.keys() ^ observed.keys())[:8]}')
    for item, (missing, extra) in observed.items():
        _check_item(item, rules[item], missing, extra)


def _partition(series: pd.Series) -> dict[int, float | None]:
    if (series.empty or series.index.hasnans or not series.index.is_unique
            or any(not isinstance(code, Integral) or isinstance(code, bool) for code in series.index)):
        raise ReplayDifference('Invalid consensus security keys')
    return dict(zip(map(int, series.index), map(review._number, series), strict=True))


def _proof(name: str, day: int, before: pd.Series, after: pd.Series, policy: dict, scope: str) -> dict:
    old, new = _partition(before), _partition(after)
    item = f'{name}/{day}'
    missing, extra = sorted(new.keys() - old.keys()), sorted(old.keys() - new.keys())
    _check_item(item, _rules(policy).get(item, {}), missing, extra)
    common = [[k, old[k], new[k]] for k in sorted(old.keys() & new.keys())]
    if not common:
        raise ReplayDifference(f'No common securities for {item}')
    changes = [row for row in common if row[1] != row[2]]
    # Membership is explicit. A missing row and a stored null are distinct.
    details = dict(scope=scope, factor=name, day=int(day),
                   added=[[k, new[k]] for k in missing], removed=[[k, old[k]] for k in extra],
                   common_count=len(common), common_digest=review._digest(common),
                   numerical_digest=review._digest([name, int(day), changes]) if changes else None)
    return dict(**details, digest=review._digest(details))


def _identity(root: Path, db: sqlite3.Connection) -> str:
    frozen = replay._frozen_admission(db)
    if frozen.get('returns', {}).get('adjfactor_mode') != 'reviewed' or not frozen.get('analyst_reports'):
        raise ReplayDifference('Consensus grid review requires an adjusted admission')
    return review._check_scope(root, db)


def record(guard: object, name: str, day: int, before: pd.Series, after: pd.Series) -> bool:
    """Journal a scoped grid change before an isolated write, preserving the ordinary common-value gate."""
    if (name not in FORECASTS or not isinstance(guard, replay._IsolatedCheckpoint)
            or guard.root != Path(replay._MOUNTED_ROOT) or not replay._ADJUSTED_BASE.is_dir()
            or not len(before.index.symmetric_difference(after.index))):
        return False
    policy = replay._policy(guard.root)
    if not _rules(policy) or not review._active(guard):
        return False
    db = guard.admission
    proof = _proof(name, day, before, after, policy, _identity(guard.root, db))
    common = before.index.intersection(after.index)
    review.compare_values(guard, name, day, before.loc[common], after.loc[common])
    raw = json.dumps(proof, sort_keys=True, allow_nan=False)
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS consensus_roster (factor TEXT, day INTEGER, receipt TEXT, '
                   'PRIMARY KEY(factor,day)) WITHOUT ROWID')
        db.execute('INSERT OR IGNORE INTO consensus_roster VALUES (?,?,?)', (name, int(day), raw))
        prior = db.execute('SELECT receipt FROM consensus_roster WHERE factor=? AND day=?', (name, int(day))).fetchone()
        if prior != (raw,):
            raise ReplayDifference(f'Inconsistent consensus grid retry at {name}/{day}')
    return True


def _read(path: Path, name: str, day: int) -> pd.Series:
    frame = Load.pandas(real_tree(path), missing_ok=False, key_column=None)
    if 'date' in frame and not frame['date'].eq(day).fillna(False).all():
        raise ReplayDifference(f'Incorrect partition date for {name}/{day}')
    return frame.set_index('secid')[name]


def _reconcile(root: Path, baseline: Path, db: sqlite3.Connection, *, finishing: bool) -> set[str]:
    policy = replay._policy(root)
    rules = _rules(policy)
    if not rules:
        return set()
    scope = _identity(root, db)
    path = root / 'roster-approvals.json'
    if path.is_symlink():
        raise ReplayDifference('Linked consensus roster decisions')
    approvals = json.loads(path.read_bytes()) if path.exists() else dict(scope=scope, decisions={})
    decisions = approvals.get('decisions')
    if approvals.get('scope') != scope or not isinstance(decisions, dict):
        raise ReplayDifference('Invalid consensus roster approval scope')
    records = {}
    pending = {}
    for name, day, raw in db.execute('SELECT factor,day,receipt FROM consensus_roster ORDER BY factor,day'):
        item = f'{name}/{day}'
        if item not in rules or name not in FORECASTS:
            raise ReplayDifference(f'Unplanned consensus roster evidence at {item}')
        target = DB.DBPath.PathExact('stock_factor', name, day)
        original = _read(baseline / 'data' / target.relative_to(PATH.data), name, day)
        candidate = _read(root / replay._upper_path(target), name, day)
        proof = _proof(name, day, original, candidate, policy, scope)
        batch = db.execute('SELECT digest FROM value_batches WHERE factor=? AND day=?', (name, day)).fetchone()
        if proof != json.loads(raw) or batch != ((proof['numerical_digest'],) if proof['numerical_digest'] else None):
            raise ReplayDifference(f'Consensus roster or common-value evidence changed at {item}')
        records[item] = proof
        if item not in decisions:
            pending[item] = proof
            continue
        decision = decisions.pop(item)
        if (not isinstance(decision, dict) or decision.get('digest') != proof['digest']
                or decision.get('accept') is not True or not isinstance(decision.get('evidence'), str)
                or not decision['evidence'].strip()):
            raise ReplayDifference(f'Invalid consensus roster approval at {item}')
    if rules.keys() != records.keys() or decisions:
        raise ReplayDifference('Consensus roster decisions or evidence differ from frozen inventory')
    if finishing:
        summary = dict(scope=scope, batches=len(records), pending=pending)
        atomic_bytes(root / 'roster-review.json', json.dumps(summary, sort_keys=True).encode())
    if pending:
        raise review.ReviewPending(f'{len(pending)} consensus grid changes require independent review')
    return set(records)


def require(guard: object) -> None:
    """Withhold completion until both the roster and existing numerical decisions are checked."""
    if (isinstance(guard, replay._IsolatedCheckpoint) and guard.root == Path(replay._MOUNTED_ROOT)
            and replay._ADJUSTED_BASE.is_dir() and review._active(guard)):
        _reconcile(guard.root, replay._ADJUSTED_BASE, guard.admission, finishing=True)


def verify(root: Path, baseline: Path, db: sqlite3.Connection) -> set[str]:
    """Read back approved adjusted partitions during acceptance without changing the ledger."""
    if root.name != replay._ADJUSTED_GENERATION:
        return set()
    return _reconcile(root, baseline, db, finishing=False)
