"""Verify completed v4 receipts and inventory candidate files without changing the replay or production."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import batched
import json
from pathlib import Path
import sqlite3
import subprocess

import portalocker

from src.ops import financial_version_replay as replay
from src.ops.financial_replay_admission import REVIEWED_REPLAY
from src.ops.financial_replay_plan import acceptance_batch
from src.ops.financial_replay_review import verify_review
from src.ops.financial_version_replay import ReplayDifference
from src.ops.patch_ledger import git
from src.ops.tasks.readonly_sqlite import read_rows
from src.proj import DB, Logger, PATH
from src.proj.db import Load
from src.shared.file_ops import atomic_bytes, real_tree

__all__ = ['main']

_PHASES = ('values', 'components', 'composite', 'residuals')
_STAGES = ('inventory', *_PHASES, 'exposure', 'risk', 'labels', 'statistics', 'datablocks')


def _record(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ReplayDifference(f'Missing or linked receipt: {path}')
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict):
        raise ReplayDifference(f'Invalid receipt: {path}')
    return record


def _identity(root: Path, baseline: Path, db: sqlite3.Connection) -> dict:
    marker = _record(root / 'generation.json')
    directories = {name: replay._path_identity(root / name) for name in replay._GENERATION_DIRS}
    if (marker != dict(baseline=str(baseline), directories=directories)
            or any((root / name).is_symlink() or not (root / name).is_dir() for name in directories)):
        raise ReplayDifference('Replay generation or overlay identity changed')
    scope = replay._frozen_admission(db)
    computed = _record(root / 'computed.json')
    if (computed['state'] != 'complete' or not computed['factor_sequence'] or not computed['detail']
            or any(computed.get(key) != value for key, value in scope.items())
            or not all(scope[key] for key in ('inputs', 'versions', 'indicator_import', 'financial_source'))):
        raise ReplayDifference('Computed receipt differs from admission')
    head = git(PATH.main, 'rev-parse', 'HEAD').decode().strip()
    replay._policy.cache_clear()
    commit = replay._generation_commit(root, head)
    policy = replay._policy(root)
    replay._verify_frozen_st(root, scope)
    formula = baseline / 'formula.sqlite'
    if (commit != scope['commit'] or policy.get('numeric_review') != 'before_acceptance'
            or (baseline / 'snapshot-id').read_text().strip() != scope['source']
            or formula.is_symlink() or scope['formula'] != policy['formula_sha256']
            or _record(root / 'formula-carry.json') != policy['formula_carry']):
        raise ReplayDifference('Frozen snapshot, policy or formula scope changed')
    with formula.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != scope['formula']:
            raise ReplayDifference('Frozen formula ledger changed')
    scan = root / 'pit-scan'
    frozen = scope.copy()
    expected = frozen.pop('pit_scan')
    if (scan.is_symlink() or not replay._confirmed_report(scan, replay._scan_request(commit, root, baseline))
            or replay._scan_approval(scan, frozen) != expected
            or (root / 'disclosure-boundaries.json').read_bytes() != (scan / 'disclosures.json').read_bytes()):
        raise ReplayDifference('PIT report or disclosure boundaries changed')
    return scope


def _frozen_dates(baseline: Path, through: int) -> list[int]:
    """Use only the trading calendar that was mounted in this generation."""
    path = DB.DBPath.PathExact('information', 'calendar').relative_to(PATH.data)
    frame = Load.pandas(real_tree(baseline / 'data' / path), missing_ok=False, key_column=None)
    dates = frame.loc[frame['trade'].eq(1) & frame['calendar'].le(through), 'calendar'].tolist()
    if len(dates) < 11 or dates[-1] != through or dates != sorted(set(dates)):
        raise ReplayDifference('Incomplete frozen trading calendar')
    return dates


def _downstream(ledger: Path, publications: set[str], plan: dict, dates: list[int]) -> None:
    """Rebuild expected outputs from stage plans even when a publication and its file both vanished."""
    def records(phase: str, stage: str) -> dict:
        rows = read_rows(ledger, 'SELECT item,value FROM checkpoints WHERE stage=?',
                         (f'{REVIEWED_REPLAY}_{phase}/{stage}',), strict=True)
        return {key: json.loads(value) for key, value in rows}

    def completed(phase: str, stage: str, expected: set[str] | None = None) -> set[str]:
        items = records(phase, stage)
        if (expected is not None and items.keys() != expected) or any(v is not True for v in items.values()):
            raise ReplayDifference(f'Incomplete downstream receipts: {phase}/{stage}')
        return set(items)

    def require(src: str, key: str, day: int | None = None) -> None:
        path = DB.DBPath.PathExact(src, key, day)
        if replay._upper_path(path) not in publications:
            raise ReplayDifference(f'Missing downstream publication: {src}/{key}/{day}')

    exposure = records('exposure', 'scope')
    chronology = exposure['chronology']
    exposures = set(map(str, chronology['exposures']))
    regressions = set(map(str, chronology['regressions']))
    risk = set(map(str, records('risk', 'scope')['risk']))
    if (not exposures or not regressions or not regressions <= risk
            or regressions != set(map(str, exposure['regression']))
            or regressions != records('exposure', 'st_sample').keys()
            or not exposures <= records('exposure', 'st_estuniv').keys()):
        raise ReplayDifference('Incomplete CNE5 chronology or ST coverage')
    completed('exposure', 'chronology', exposures | regressions | {'complete'})
    completed('exposure', 'regression_writes', regressions)
    completed('exposure', 'regression_done', regressions)
    completed('risk', 'risk', risk | {'complete'})
    changed = completed('exposure', 'exposure_writes')
    if not changed <= exposures:
        raise ReplayDifference('Unexpected exposure write')
    for days, keys in ((changed, ('exp',)), (regressions, ('coef', 'res')), (risk, ('cov', 'spec'))):
        for day in days:
            for key in keys:
                require('models', f'tushare_cne5_{key}', int(day))

    labels = records('labels', 'scope')['labels']
    targets = {f'{key}/{day}' for key, (_, _, days) in labels.items() for day in days}
    completed('labels', 'labels', targets)
    writes = completed('labels', 'label_writes')
    if not targets or not writes <= targets:
        raise ReplayDifference('Incomplete residual label scope')
    for item in writes:
        key, day = item.split('/')
        require('labels', key, int(day))

    limits = records('statistics', 'scope')['maturity']
    stats = records('statistics', 'stats-plan')
    carry = plan.get('pending_stats', {})
    values = plan['values']
    if limits != {'daily': dates[-2], 'weekly': dates[-6]} or stats.keys() != values.keys() | carry.keys():
        raise ReplayDifference('Incomplete statistics scope or maturity')
    batches = set()
    for name, periods in stats.items():
        for period, end in limits.items():
            days = sorted(day for day in set(values.get(name, ())).union(carry.get(name, {}).get(period, ()))
                          if day <= end)
            if periods[period] != days:
                raise ReplayDifference(f'Incomplete statistics coverage: {name}/{period}')
            if days:
                require(f'factor_stats_{period}', name)
            for batch in batched(days, 40):
                batches.add(f'{name}/{period}/{batch[0]}-{batch[-1]}')
    completed('statistics', 'stats', batches)


def _coverage(root: Path, baseline: Path, through: int, db: sqlite3.Connection) -> dict[str, int]:
    runtime = root / 'runtime' / PATH.lc_machine.name
    ledger = runtime / REVIEWED_REPLAY / 'progress.sqlite'

    def receipt(stage: str, item: str, path: Path = ledger):
        rows = read_rows(path, 'SELECT value FROM checkpoints WHERE stage=? AND item=?', (stage, item), strict=True)
        if len(rows) != 1:
            raise ReplayDifference(f'Missing checkpoint: {stage}/{item}')
        return json.loads(rows[0][0])

    for phase in _STAGES:
        if receipt(f'{REVIEWED_REPLAY}_{phase}/complete', phase) is not True:
            raise ReplayDifference(f'Incomplete stage: {phase}')
    plan = receipt(f'{REVIEWED_REPLAY}_inventory/scope', 'manifest')
    blocks = receipt(f'{REVIEWED_REPLAY}_datablocks/scope', 'blocks')
    if (plan['through'] != through or set(plan['groups']) != set(_PHASES)
            or sorted(n for names in plan['groups'].values() for n in names) != sorted(plan['values'])
            or any(not blocks.get(f'fit/{key}') for key in ('style', 'y', 'y_lag0'))):
        raise ReplayDifference('Incomplete factor inventory or fit blocks')
    publications = {path for path, in db.execute('SELECT path FROM publications')}
    changes = {f'{name}/{day}' for name, day in db.execute('SELECT factor, day FROM value_batches')
               if name in plan['values']}
    counts = {}
    for phase in _PHASES:
        expected = {f'{name}/{day}' for name in plan['groups'][phase] for day in plan['values'][name]}
        prefix = f'{REVIEWED_REPLAY}_{phase}/'
        actual = dict(read_rows(ledger, 'SELECT item,value FROM checkpoints WHERE stage=?',
                                (prefix + 'values',), strict=True))
        if not expected or expected != actual.keys() or set(actual.values()) - {'true', 'false'}:
            raise ReplayDifference(f'Incomplete factor-date coverage: {phase}')
        changed = {item for item, value in actual.items() if value == 'true'}
        writes = read_rows(ledger, 'SELECT item FROM checkpoints WHERE stage=?', (prefix + 'writes',), strict=True)
        if changed != {item for item, in writes} or changed != expected.intersection(changes):
            raise ReplayDifference(f'Factor writes differ from numerical evidence: {phase}')
        for item in changed:
            name, day = item.split('/')
            path = DB.DBPath.PathExact('stock_factor', name, int(day))
            if replay._upper_path(path) not in publications:
                raise ReplayDifference(f'Missing factor publication: {item}')
        counts[phase] = len(expected)
    dates = _frozen_dates(baseline, through)
    _downstream(ledger, publications, plan, dates)
    revision = 'factorseq_stock_daily_v1'
    sequence = runtime / revision / 'progress.sqlite'
    spans = receipt(f'{revision}/verify', 'complete', sequence)
    for key in ('factorseq', 'factorperf'):
        if spans[key].get('fit', 0) < dates[-11] or spans[key]['predict'] < through or spans[key]['overlap'] < 60:
            raise ReplayDifference(f'Incomplete fit/predict sequence: {key}')
    sequence_keys = {f'{frame}/{key}' for frame in ('fit', 'predict') for key in ('factorseq', 'factorperf')}
    for path, prefix, required in ((ledger, f'{REVIEWED_REPLAY}_datablocks', set(blocks)),
                                   (sequence, revision, sequence_keys)):
        for key in required:
            rows = read_rows(path, 'SELECT value FROM checkpoints WHERE stage=? AND item IN (?,?)',
                             (f'{prefix}/{prefix}_block', key, f'{key}/masked'), strict=True)
            if len(rows) != 1 or replay._upper_path(Path(json.loads(rows[0][0])['path'])) not in publications:
                raise ReplayDifference(f'Missing block publication: {key}')
    return counts


def _candidates(root: Path, db: sqlite3.Connection) -> tuple[int, bytes]:
    records = bytearray()
    count = 0
    for path, raw, pending in db.execute('SELECT path,receipt,pending FROM publications ORDER BY path'):
        relative = Path(path)
        if (pending is not None or not raw or not json.loads(raw) or len(relative.parts) < 2
                or relative.parts[0] not in {f'{name}-upper' for name in replay._LAYERS}
                or path != relative.as_posix() or '..' in relative.parts
                or (root / relative).resolve() != root.resolve() / relative):
            raise ReplayDifference(f'Invalid or pending publication: {path}')
        records.extend((json.dumps(dict(path=path, receipt=json.loads(raw)), sort_keys=True) + '\n').encode())
        count += 1
    if not count:
        raise ReplayDifference('No publication receipts')
    replay._verify_publications(root, db)
    return count, bytes(records)


def _verify(root: Path, baseline: Path, export: str | None) -> dict:
    admission = root / 'admission.sqlite'
    if admission.is_symlink() or not admission.is_file():
        raise ReplayDifference('Missing or linked admission database')
    with closing(sqlite3.connect(admission.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        scope = _identity(root, baseline, db)
        coverage = _coverage(root, baseline, scope['through'], db)
        review = verify_review(root, db)
        if review['pending'] or review != _record(root / 'value-review.json'):
            raise ReplayDifference('Pending or inconsistent numerical review')
        count, manifest = _candidates(root, db)
    summary = dict(status='verified', scope=review['scope'], commit=scope['commit'], snapshot=scope['source'],
                   through=scope['through'], publications=count, publications_sha256=sha256(manifest).hexdigest(),
                   batches=review['batches'], rows=review['rows'], factor_dates=coverage, cutover_authorized=False)
    if export is not None:
        target = acceptance_batch(export, create=True)
        atomic_bytes(target / 'publications.jsonl', manifest, replace=False)
        atomic_bytes(target / 'summary.json', json.dumps(summary, indent=2).encode(), replace=False)
        Logger.stdout(f'Candidate inventory: {target}')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', help='New batch name under results/custom/financial_pit_review/v4_acceptance')
    args = parser.parse_args()
    root = PATH.lc_machine / 'financial_version_replays' / 'v4'
    baseline = PATH.lc_machine / 'financial_version_snapshots' / 'v4'
    try:
        if not root.is_dir() or root.is_symlink():
            raise ReplayDifference(f'Missing or linked v4 generation: {root}')
        blocked = [name for name in ('paused.json', 'stop', 'failure-sample.json') if (root / name).exists()]
        if blocked or not (root / 'computed.json').is_file():
            for name, keys in [('progress.json', ('stage', 'status', 'work_progress')),
                               ('value-review.json', ('batches', 'rows', 'pending'))]:
                if (root / name).is_file():
                    record = _record(root / name)
                    if 'pending' in record:
                        record['pending'] = len(record['pending'])
                    Logger.stdout(json.dumps({key: record.get(key) for key in keys}))
            if blocked:
                raise ReplayDifference(f'Resolve {blocked} before acceptance')
            Logger.stdout('Incomplete v4 generation. No cutover or archive authorized.')
            return 2
        with portalocker.Lock(root.parent / 'reviewed-replay.lock', mode='rb', timeout=0,
                              flags=portalocker.LOCK_SH | portalocker.LOCK_NB):
            for name in ('paused.json', 'stop', 'failure-sample.json', 'mmap-publication.json'):
                if (root / name).exists():
                    raise ReplayDifference(f'Resolve {name} before acceptance')
            summary = _verify(root, baseline, args.export)
        Logger.stdout(json.dumps(summary))
        return 0
    except (ReplayDifference, OSError, sqlite3.Error, TypeError, ValueError, KeyError, AttributeError,
            subprocess.SubprocessError, portalocker.LockException) as exc:
        Logger.stdout(f'Blocked v4 acceptance: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
