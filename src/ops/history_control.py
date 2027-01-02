"""Read the manual joint generation and control admission of the Huatai task only."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import re
from pathlib import Path
import sqlite3

from src.ops.financial_replay_admission import REVIEWED_REPLAY, VALUES_HOLD
from src.ops.scheduling.maintenance_activity import CONTINUOUS_TASK
from src.ops.tasks.readonly_sqlite import read_connection
from src.shared.file_ops import file_sha256, real_tree

__all__ = [
    'JOINT', 'JOINT_COMPUTE', 'MANAGED_OWNER', 'GENERATION', 'HT', 'HT_KEY', 'HOLD', 'CONSUMERS', 'held', 'set_hold',
    'history_status', 'release_id', 'handoff', 'phase_summary', 'require_hold', 'BEFORE_RISK_HOLD', 'AFTER_PRICES_HOLD',
    'compute_wait_reason', 'managed_commit',
]

JOINT = 'joint_history_acceptance'
JOINT_COMPUTE = 'joint_history_compute'
MANAGED_OWNER = 'continuous-owner.json'
GENERATION = 'cne5_adj_v1'
HT = 'ht_master_backfill'
HT_KEY = HT + '/ht_master_panels_v1'
HOLD = 'Operator hold: ht_master_backfill'
BEFORE_RISK_HOLD = 'hold-before-risk'
AFTER_PRICES_HOLD = 'hold-after-prices'
CONSUMERS = (HT, 'factorseq_stock_blocks', 'factorseq_tracking_ready')
_PHASES = (
    'bse', 'inventory', 'values', 'adjfactor', 'components', 'composite', 'exposure',
    'risk', 'labels', 'residuals', 'statistics', 'datablocks', 'factor_sequence',
)


def held(directory: Path) -> bool:
    """The old worker also honors the infinite retry on its next dispatch."""
    path = directory / 'work.sqlite'
    if not path.exists():
        return False
    with read_connection(path) as db:
        row = db.execute('SELECT status,detail FROM work WHERE channel=? AND job=?',
                         (CONTINUOUS_TASK, HT_KEY)).fetchone()
        return row == ('paused', HOLD)


def set_hold(directory: Path, *, pause: bool) -> None:
    """Preserve stage checkpoints. Release only our own pause, never a failure or a prior success."""
    path = real_tree(directory / 'work.sqlite')
    with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        key = (CONTINUOUS_TASK, HT_KEY)
        row = db.execute('SELECT status,detail FROM work WHERE channel=? AND job=?', key).fetchone()
        if pause:
            if row == ('paused', HOLD):
                return
            if row and row[0] not in ('pending', 'waiting on data'):
                raise ValueError('Review existing Huatai outcome before placing a hold')
            db.execute('INSERT OR REPLACE INTO work(channel,job,status,detail,retry) VALUES(?,?,?,?,?)',
                       (*key, 'paused', HOLD, float('inf')))
        else:
            if row != ('paused', HOLD):
                raise ValueError('No matching Huatai operator hold')
            db.execute("UPDATE work SET status='pending',detail='',retry=0 WHERE channel=? AND job=?", key)


def _json(path: Path) -> dict:
    value = json.loads(real_tree(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f'Invalid record {path.name}')
    return value


def require_hold(directory: Path) -> None:
    """A queued pause alone cannot drain the pre-upgrade monthly writer."""
    from src.ops.scheduling.run_store import active_runs

    if not held(directory):
        raise ValueError('Missing Huatai operator hold')
    if any(r.get('owner') == CONTINUOUS_TASK and 'exited_at' not in r
           for r in active_runs(directory.parent / 'runs.sqlite')):
        if _json(directory / f'{CONTINUOUS_TASK}.json').get('task') == HT:
            raise ValueError('Huatai writer has not exited')


def _ledger(root: Path) -> Path:
    return root / 'runtime' / root.parent.parent.name / REVIEWED_REPLAY / 'progress.sqlite'


def handoff(root: Path) -> str:
    """Validate the explicit values-only handoff. The original v4 remains paused and unpublished."""
    old = root.parent / 'v4'
    hold = _json(old / VALUES_HOLD)
    approval = _json(old / 'values-handoff.json')
    if (root.name != GENERATION or hold != _json(old / 'paused.json')
            or hold.get('operator_hold') is not True or hold.get('stage') != 'values'
            or type(hold.get('done')) is not int or hold['done'] <= 0 or hold['done'] != hold.get('total')
            or any((old / key).exists() for key in ('computed.json', 'stop', 'focus-v4', 'prioritize-v4'))
            or approval.get('approved') is not True or approval.get('publish_old') is not False
            or approval.get('target') != GENERATION or not isinstance(approval.get('operator'), str)
            or not approval['operator'].strip() or not isinstance(approval.get('evidence'), dict)
            or approval.get('target_policy') != file_sha256(real_tree(root / 'comparison.json'))):
        raise ValueError('Values-only handoff missing or inconsistent')
    for name in (VALUES_HOLD, 'comparison.json', 'operator-start.json', 'progress.json', 'values-review.md'):
        path = real_tree(old / name)
        if not path.read_bytes().strip() or approval['evidence'].get(name) != file_sha256(path):
            raise ValueError(f'Unbound handoff input {name}')
    with read_connection(real_tree(_ledger(old))) as db:
        complete = db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?',
                              (REVIEWED_REPLAY + '_values/complete', 'values')).fetchone()
        if not complete or json.loads(complete[0]) is not True:
            raise ValueError('Missing v4 values receipt')
    path = old / 'values-handoff.json'
    raw = real_tree(path).read_bytes()
    if json.loads(raw) != approval:
        raise ValueError('Values-only handoff changed during verification')
    return sha256(raw).hexdigest()


def release_id(machine: Path) -> str:
    """Small immutable publication identity for scheduler, consumer and fresh training admission."""
    root = machine / 'financial_version_replays' / GENERATION
    try:
        if any((root / name).exists() for name in ('revoked', 'stop', 'paused.json', 'failure-sample.json', 'mmap-publication.json', VALUES_HOLD)):
            return ''
        raw = real_tree(root / 'production.json').read_bytes()
        record = json.loads(raw)
        if (not isinstance(record, dict) or record.get('generation') != GENERATION
                or record.get('published') is not True or not isinstance(record.get('batch'), str)
                or not record['batch'].strip() or not isinstance(record.get('evidence'), dict)
                or record.get('handoff_sha256') != file_sha256(real_tree(root.parent / 'v4/values-handoff.json'))
                or record.get('computed_sha256') != file_sha256(real_tree(root / 'computed.json'))):
            return ''
        from src.data.util.residual_labels import ACTIVE_RESIDUAL_POLICY, ResidualPolicy

        if ACTIVE_RESIDUAL_POLICY != ResidualPolicy.HOLDING:
            return ''
        return sha256(raw).hexdigest()
    except (OSError, ValueError):
        return ''


def phase_summary(root: Path) -> dict[str, str]:
    """Report only durable stage completions. Progress snapshots may outlive a process."""
    ledger = _ledger(root)
    done: set[str] = set()
    if ledger.is_file():
        with read_connection(ledger) as db:
            for phase in _PHASES[:-1]:
                row = db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?',
                                 (f'{REVIEWED_REPLAY}_{phase}/complete', phase)).fetchone()
                if row and json.loads(row[0]) is True:
                    done.add(phase)
    if (root / 'computed.json').is_file() and _json(root / 'computed.json').get('state') == 'complete':
        done.add('factor_sequence')
    return {stage: 'complete' if stage in done else 'pending' for stage in _PHASES}


def compute_wait_reason(root: Path) -> str | None:
    """Watch the operator's admission and durable holds without dispatching repeatedly."""
    if not (root / MANAGED_OWNER).is_file():
        return 'Joint replay awaits explicit continuous-maintenance admission'
    if any((root / name).exists() for name in ('paused.json', 'stop', 'failure-sample.json')):
        return 'Joint replay paused pending review'
    if (root / 'computed.json').exists():
        return 'Joint replay awaiting acceptance and production cutover'
    holds = {AFTER_PRICES_HOLD: ('adjfactor', 'prices'), BEFORE_RISK_HOLD: ('composite', 'composite')}
    if any((root / marker).exists() for marker in holds):
        phases = phase_summary(root)
        for marker, (stage, label) in holds.items():
            if (root / marker).exists() and phases[stage] == 'complete':
                return f'Joint replay held after {label}'
    return None


def managed_commit(root: Path) -> str:
    """Bind continuous maintenance to the same operator decision and frozen checkout."""
    owner = _json(root / MANAGED_OWNER)
    commit = owner.get('commit')
    if (not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit)
            or owner.get('handoff_sha256') != handoff(root)
            or owner.get('policy_sha256') != file_sha256(real_tree(root / 'comparison.json'))):
        raise ValueError('Invalid joint replay owner or frozen scope')
    return commit


def history_status(directory: Path, machine: Path) -> str:
    """Render the last confirmed phase without claiming a live worker or granting approval."""
    root = machine / 'financial_version_replays' / GENERATION
    old = root.parent / 'v4'
    try:
        if not root.exists() and not (old / VALUES_HOLD).exists() and not held(directory):
            return ''
        status = ['Huatai paused'] if held(directory) else []
        if (old / VALUES_HOLD).exists():
            status.append('v4 held after values')
        if not root.exists():
            status.append('manual generation not started')
        else:
            phases = phase_summary(root)
            pending = [k for k, v in phases.items() if v != 'complete']
            status.append(f'{len(phases) - len(pending)}/{len(phases)} stages verified')
            if (root / 'revoked').exists():
                status.append('publication revoked')
            elif (root / 'paused.json').exists() or (root / 'stop').exists():
                status.append('manual generation paused')
            elif (root / AFTER_PRICES_HOLD).exists() and phases['adjfactor'] == 'complete':
                status.append('operator hold after adjusted prices')
            elif (root / BEFORE_RISK_HOLD).exists() and phases['composite'] == 'complete':
                status.append('operator hold before full CNE5')
            elif pending:
                status.append('pending ' + ', '.join(pending))
            elif not release_id(machine):
                status.append('awaiting acceptance and production cutover')
            else:
                status.append('publication receipt present')
        return GENERATION + ' · ' + ' · '.join(status)
    except (OSError, ValueError, sqlite3.Error) as exc:
        return f'{GENERATION} status unavailable ({type(exc).__name__})'
