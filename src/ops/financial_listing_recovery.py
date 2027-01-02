"""Inspect pending v4 grids and recover one paused listing date in the pinned overlay."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict

import pandas as pd
import portalocker

from src.ops import financial_version_replay as replay
from src.ops.financial_replay_admission import REPLAY_GENERATION_ENV, REVIEWED_REPLAY
from src.ops.scheduling.data_maintenance import MaintenanceYield
from src.proj import CALENDAR, DB, Logger, PATH
from src.shared.file_ops import atomic_bytes, file_sha256

__all__ = ['main']

# This bridge implements the receipts of this admitted checkout only.
_COMMIT = '2695b0d970d7fee2961fd2e920a025bb8ee55d5f'
_SCOPE = 'a480d8a99fb17e2a28a752f780d40895ece45cbc104163a7882b7a92d415cf72'
_STAGE = f'{REVIEWED_REPLAY}_values'
_ERROR = 'src.ops.financial_version_replay.ReplayDifference:'


class _Member(TypedDict):
    secid: int
    list_date: int
    exchange: str
    first_day_quote: bool
    value: float | None
    direct_recalculation_verified: bool
    quote_date: NotRequired[int]
    eligible_reports: NotRequired[int]


@dataclass(frozen=True)
class _Candidate:
    name: str
    day: int
    before: pd.Series
    digest: str
    frame: pd.DataFrame
    members: list[_Member]


def _require(ok: object, message: str) -> None:
    if not ok:
        raise replay.ReplayDifference(message)


def _trigger(log: str) -> tuple[str, int]:
    errors = [line for line in log.splitlines() if line.startswith(_ERROR)]
    if len(errors) == 1:
        match = re.fullmatch(re.escape(_ERROR) + r' Financial replay universe changed at ([a-z][a-z0-9_]*)/(\d{8})',
                             errors[0])
        if match:
            return match[1], int(match[2])
    raise replay.ReplayDifference('Expected one unambiguous listing pause in the maintenance journal')


def _pause(root: Path) -> bytes:
    pause = root / 'paused.json'
    _require(not pause.is_symlink() and pause.is_file() and not any(
        (root / name).exists() for name in ('stop', 'computed.json', 'value-review.json')), 'Not a recoverable pause')
    raw = pause.read_bytes()
    marker = json.loads(raw)
    _require(set(marker) == {'code', 'at'} and marker['code'] == 1, 'Manual hold or unrelated pause')
    return raw


def _pending(work: sqlite3.Connection) -> dict[int, list[str]]:
    raw = work.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?',
                       (f'{REVIEWED_REPLAY}_inventory/scope', 'manifest')).fetchone()
    _require(raw and not work.execute('SELECT 1 FROM checkpoints WHERE stage=?', (f'{_STAGE}/complete',)).fetchone(),
             'Missing inventory or sealed values stage')
    manifest = json.loads(raw[0])
    done = dict(work.execute('SELECT item,value FROM checkpoints WHERE stage=?', (f'{_STAGE}/values',)))
    _require(set(done.values()) <= {'true', 'false'}, 'Invalid completion marker')
    days: dict[int, list[str]] = defaultdict(list)
    for name in manifest['groups']['values']:
        for day in manifest['values'][name]:
            if f'{name}/{day}' not in done:
                days[day].append(name)
    return dict(sorted(days.items()))


def _roster(db: sqlite3.Connection, name: str, day: int) -> list[tuple[str]]:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='universe_additions'").fetchone():
        return []
    return db.execute('SELECT receipt FROM universe_additions WHERE factor=? AND day=?', (name, day)).fetchall()


def _completed_day(root: Path, db: sqlite3.Connection, work: sqlite3.Connection, day: int) -> None:
    """Check the same writes, publication and exclusive evidence required at final acceptance."""
    from src.res.factor.calculator import FactorCalculator

    from src.ops.financial_replay_review import _digest
    for item, value in work.execute('SELECT item,value FROM checkpoints WHERE stage=? AND item LIKE ?',
                                    (f'{_STAGE}/values', f'%/{day}')):
        name = item.split('/')[0]
        wrote = work.execute('SELECT 1 FROM checkpoints WHERE stage=? AND item=?',
                             (f'{_STAGE}/writes', item)).fetchone()
        numeric = db.execute('SELECT size,digest FROM value_batches WHERE factor=? AND day=?', (name, day)).fetchone()
        roster = _roster(db, name, day)
        path = replay._upper_path(FactorCalculator.get(name).target_path(day))
        published = db.execute('SELECT 1 FROM publications WHERE path=? AND pending IS NULL', (path,)).fetchone()
        _require(value in ('true', 'false') and (value == 'true') == bool(wrote) == bool(published)
                 and int(bool(numeric)) + len(roster) == int(bool(wrote)), f'Incomplete sibling evidence: {item}')
        changes = db.execute('SELECT secid,old_value,new_value FROM value_changes '
                             'WHERE factor=? AND day=? ORDER BY secid', (name, day)).fetchall()
        expected = (len(changes), _digest([name, day, changes])) if changes else None
        _require(numeric == expected, f'Numerical sibling evidence changed: {item}')
        if roster:
            audit = root / f'reviewed-universe-{name}-{day}.json'
            proof = json.loads(roster[0][0])
            _require(audit.is_file() and not audit.is_symlink() and proof == json.loads(audit.read_bytes())
                     and proof['status'] == 'verified' and proof['day'] == day and proof['factor'] == name
                     and proof['total_value_changes'] == 0 and proof['numerical_digest'] is None
                     and proof['after_sha256'] == file_sha256(root / path), f'Invalid listing evidence: {item}')


def _keys(index: pd.Index, item: str) -> None:
    _require(len(index) and index.is_unique and not index.hasnans and pd.api.types.is_integer_dtype(index.dtype),
             f'Empty, invalid or duplicate securities at {item}')


def _listings(day: int, added: pd.Index, description: pd.DataFrame) -> dict[int, tuple[int, str]]:
    from src.data.loader import DATAVENDOR

    previous = int(CALENDAR.td(day, -1).td)
    rows = description.loc[description.secid.isin(added)]
    _require(len(rows) == len(added) and rows.secid.is_unique, f'Ambiguous issuer at {day}')
    result = {}
    for row in rows.to_dict('records'):
        code, listed = int(row['secid']), int(row['list_dt'])
        _require(listed in (previous, day) and row['delist_dt'] > day and row['exchange_name'] in ('SZSE', 'SSE', 'BSE'),
                 f'Not a recent listing: {day}/{code}')
        prior = int(CALENDAR.td(listed, -1).td)
        _require(code not in DATAVENDOR.secid(prior) and code in DATAVENDOR.secid(listed),
                 f'Unverified listing boundary: {listed}/{code}')
        quotes = DB.load('trade', 'day', listed, missing_ok=False)
        close = quotes.loc[quotes.secid.eq(code), 'close']
        _require(len(close) == 1 and math.isfinite(float(close.iloc[0])) and float(close.iloc[0]) > 0,
                 f'Invalid first-day quote: {listed}/{code}')
        result[code] = (listed, str(row['exchange_name']))
    return result


def _scan(day: int, names: list[str], applying: bool) -> dict[str, tuple[int, ...]]:
    from src.data.loader import DATAVENDOR
    from src.res.factor.calculator import FactorCalculator

    expected = pd.Index(DATAVENDOR.secid(day))
    _keys(expected, str(day))
    found = {}
    for name in names:
        factor = FactorCalculator.get(name)
        if factor.db_src != 'stock_factor' or factor.meta_type != 'stock' or not factor.target_path(day).is_file():
            continue
        old = pd.Index(factor.load_factor(day)['secid'])
        _keys(old, f'{name}/{day}')
        added, removed = expected.difference(old), old.difference(expected)
        if len(added) or len(removed):
            Logger.stdout(json.dumps(dict(factor=name, day=day, added=added.tolist(), removed=removed.tolist())))
            if applying:
                _require(not len(removed), f'Unexpected removed securities at {name}/{day}')
            found[name] = tuple(map(int, added))
    return found


def _check_sources(name: str, day: int, members: list[_Member]) -> None:
    """Retain the two source checks used in the original single-item recovery."""
    from src.data.loader import DATAVENDOR

    if name == 'cov_inst_12m_anndt':
        reports = DATAVENDOR.ANALYST.get_trailing_reports(day, 12)
        reports = reports.loc[reports.report_date.le(day) & reports.secid.isin([m['secid'] for m in members])]
        if not reports.empty:
            events = DATAVENDOR.IS.get_ann_calendar(day, after_days=7, within_days=365)
            events = events.rename_axis(index={'date': 'report_date'})
            reports = reports.join(events[['anndt']], on=['secid', 'report_date'], validate='many_to_one')
            reports = reports.loc[reports.anndt.gt(0)]
        for member in members:
            selected = reports.loc[reports.secid.eq(member['secid'])]
            _require(selected.org_name.nunique() == member['value'], 'Unverified institution coverage')
            member['eligible_reports'] = len(selected)
    if name == 'anndt_phigh':
        events = DATAVENDOR.IS.get_ann_dt(day, 1, within_days=365).reset_index()
        for member in members:
            rows = events.loc[events.secid.eq(member['secid'])]
            _require(len(rows) == 1, 'Ambiguous announcement')
            event = rows.iloc[0]
            date = int(event.td_forward)
            prices = DATAVENDOR.TRADE.get_quotes(date, date, ['close', 'high'], pivot=False).reset_index()
            quote = prices.loc[prices.secid.eq(member['secid'])]
            if member['value'] is None:
                _require(quote.empty and max(date, int(event.available_date)) < member['list_date'],
                         'Unexplained missing announcement price')
            else:
                _require(member['list_date'] <= date <= day and len(quote) == 1 and quote.iloc[0].high > 0
                         and quote.iloc[0].close / quote.iloc[0].high - 1 == member['value'],
                         'Unverified announcement price')
            member['quote_date'] = date


def _calculate(name: str, day: int, added: tuple[int, ...], listings: dict[int, tuple[int, str]],
               check: Callable[[], None]) -> _Candidate:
    from src.data.loader import DATAVENDOR, financial_observation_cache
    from src.data.loader.financial_data import financial_conflict_context
    from src.data.loader.pit_windows import replay_windows
    from src.ops.maintenance_jobs.financial_indicators import _listing_changes
    from src.res.factor.calculator import FactorCalculator
    from src.res.factor.calculator.factor_calc import existing_factor_inputs
    from src.res.factor.calculator.factor_families import factor_family
    from src.res.factor.defs.stock.level0.fundamental.valuation_static import _replay_valuation_cache

    factor = FactorCalculator.get(name)
    digest = file_sha256(factor.target_path(day))
    old = factor.load_factor(day).set_index('secid')[name]
    _keys(old.index, name)
    with (existing_factor_inputs(), financial_observation_cache(after_snapshot=check), replay_windows(check),
          _replay_valuation_cache(), factor_family(name).context(day, (name,)),
          financial_conflict_context(name, factor_day=day)):
        frame = factor.validate_value(factor(day), day, strict=True)
    new = frame.set_index('secid')[name]
    _keys(new.index, name)
    _require(new.index.symmetric_difference(pd.Index(DATAVENDOR.secid(day))).empty
             and old.index.difference(new.index).empty and tuple(new.index.difference(old.index)) == added,
             f'Calculated listing grid differs from preview at {name}/{day}')
    changes = _listing_changes(f'{name}/{day}', day, old.index.difference(new.index),
                               new.index.difference(old.index), new, reconcile_listings=True)
    peers = new.reindex(old.index)
    if any(date != day for date in changes['listed'].values()):
        _require((old.eq(peers).fillna(False) | (old.isna() & peers.isna())).all(),
                 f'Prior-day listing exception also changes peers at {name}/{day}')
    selected = new.loc[list(added)]
    if selected.isna().all() and (old.eq(peers).fillna(False) | (old.isna() & peers.isna())).all():
        _require(peers.equals(old), f'Null listing would change peer dtype at {name}/{day}')
    if selected.notna().any():
        check()
        DATAVENDOR.clear_all()
        with (existing_factor_inputs(), financial_observation_cache(after_snapshot=check),
              financial_conflict_context(name, factor_day=day)):
            direct = factor.validate_value(factor(day), day, strict=True).set_index('secid')[name]
        _keys(direct.index, name)
        _require(direct.index.symmetric_difference(new.index).empty, f'Inconsistent direct grid at {name}/{day}')
        pd.testing.assert_series_equal(selected, direct.loc[selected.index], check_exact=True)
    members: list[_Member] = []
    for code, value in zip(added, selected.to_numpy(), strict=True):
        listed, exchange = listings[int(code)]
        number = None if pd.isna(value) else float(value)
        _require(number is None or math.isfinite(number), f'Invalid listing value at {name}/{day}')
        members.append(_Member(secid=int(code), list_date=listed, exchange=exchange, first_day_quote=True,
                            value=number, direct_recalculation_verified=number is not None))
    check()
    with financial_observation_cache(after_snapshot=check), financial_conflict_context(name, factor_day=day):
        _check_sources(name, day, members)
    return _Candidate(name, day, old, digest, frame, members)


def _untouched(root: Path, db: sqlite3.Connection, work: sqlite3.Connection, name: str, day: int) -> Path:
    from src.res.factor.calculator import FactorCalculator

    audit = root / f'reviewed-universe-{name}-{day}.json'
    path = replay._upper_path(FactorCalculator.get(name).target_path(day))
    prior = work.execute('SELECT 1 FROM checkpoints WHERE item=? AND stage IN (?,?,?)',
                         (f'{name}/{day}', f'{_STAGE}/values', f'{_STAGE}/writes', f'{_STAGE}/universe_errors'))
    _require(not prior.fetchone() and not audit.exists() and not audit.is_symlink()
             and not (root / path).exists() and not (root / path).is_symlink()
             and not db.execute('SELECT 1 FROM publications WHERE path=?', (path,)).fetchone()
             and not _roster(db, name, day)
             and not db.execute('SELECT 1 FROM value_changes WHERE factor=? AND day=?', (name, day)).fetchone()
             and not db.execute('SELECT 1 FROM value_batches WHERE factor=? AND day=?', (name, day)).fetchone(),
             f'Prior evidence requires review at {name}/{day}')
    return audit


def _publish(guard: replay._IsolatedCheckpoint, work: sqlite3.Connection, candidate: _Candidate) -> None:
    from src.ops.financial_replay_review import compare_values
    from src.ops.nightly_factor_repair import Repair
    from src.ops.nightly_maintenance import disk_reserve_gib
    from src.res.factor.calculator import FactorCalculator

    root, db = guard.root, guard.admission
    name, day = candidate.name, candidate.day
    factor = FactorCalculator.get(name)
    item = f'{name}/{day}'
    target = factor.target_path(day)
    audit = _untouched(root, db, work, name, day)
    _require(file_sha256(target) == candidate.digest, f'Baseline changed at {item}')
    new = candidate.frame.set_index('secid')[name]
    before = candidate.before.reindex(new.index)
    equal = before.eq(new).fillna(False) | (before.isna() & new.isna())
    changes = int((~equal).sum())
    shared = changes - sum(m['value'] is not None for m in candidate.members)
    book = Repair(work, guard, disk_reserve_gib() * (1 << 30), revision=_STAGE, scoped=True)
    frozen = replay._frozen_admission(db)
    proof: dict[str, object] = dict(factor=name, day=day, commit=_COMMIT, scope=_SCOPE, snapshot=frozen['source'], policy=frozen['policy'],
                 before_sha256=candidate.digest, before_rows=len(candidate.before), after_rows=len(new),
                 securities=candidate.members, matched_value_changes=shared, total_value_changes=changes, status='prepared')
    atomic_bytes(audit, json.dumps(proof).encode(), replace=False)
    compare_values(guard, name, day, before, new)
    batch = db.execute('SELECT size,digest FROM value_batches WHERE factor=? AND day=?', (name, day)).fetchone()
    _require(batch and batch[0] == changes if changes else batch is None, f'Unknown numerical delta at {item}')
    book.mark('writes', item, dict(missing=int((before.notna() & new.isna()).sum()),
                                   filled=int((before.isna() & new.notna()).sum()),
                                   revised=int((~equal & before.notna() & new.notna()).sum()),
                                   listed={str(m['secid']): m['list_date'] for m in candidate.members}))
    book.publish(candidate.frame, factor.db_src, factor.db_key, day, guard=False)
    pd.testing.assert_frame_equal(factor.load_factor(day), candidate.frame, check_exact=True)
    path = replay._upper_path(target)
    receipt = db.execute('SELECT receipt,pending FROM publications WHERE path=?', (path,)).fetchone()
    _require(receipt and receipt[1] is None and json.loads(receipt[0]) == replay._publication_contents(root / path),
             f'Publication readback failed at {item}')
    proof.update(after_sha256=file_sha256(target), numerical_digest=batch[1] if batch else None, status='verified')
    if not changes:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS universe_additions (factor TEXT, day INTEGER, receipt TEXT, '
                       'PRIMARY KEY(factor, day))')
            db.execute('INSERT INTO universe_additions VALUES (?,?,?)', (name, day, json.dumps(proof, sort_keys=True)))
    atomic_bytes(audit, json.dumps(proof, indent=2).encode())
    book.mark('values', item)
    Logger.stdout(json.dumps(proof))


def _verify(root: Path, db: sqlite3.Connection) -> None:
    from src.data.loader.financial_versions import active_financial_versions
    from src.data.util.st_history import STHistory
    from src.ops.factor_replay_worker import replay_identity
    from src.ops.financial_replay_review import _digest, _counts

    frozen = replay._frozen_admission(db)
    _require(frozen['policy'] == file_sha256(root / 'comparison.json')
             and _digest(frozen) == _SCOPE == (root / 'value-review-scope').read_text()
             and frozen['commit'] == _COMMIT and replay._policy(root).get('numeric_review') == 'before_acceptance',
             'Unexpected replay scope')
    _counts(db, _SCOPE)
    scan = frozen.pop('pit_scan')
    _require(replay._scan_approval(root / 'pit-scan', frozen) == scan, 'PIT preflight mismatch')
    identity = replay_identity('financial')
    versions = active_financial_versions()
    day = int(CALENDAR.updated())
    _require(identity.dirty is False and identity.commit == _COMMIT and identity.inputs == frozen['inputs']
             and versions and versions.digest == frozen['versions'] and day == frozen['through']
             and replay._verify_indicator_import(root) == frozen['indicator_import']
             and STHistory.load(day).fingerprint(day) == frozen['st_source'], 'Frozen replay inputs changed')
    replay._verify_publications(root, db)


def _recover(root: Path, db: sqlite3.Connection, work: sqlite3.Connection, trigger: str, day: int, pause: bytes) -> None:
    from src.ops.maintenance_jobs.financial_archive import replay_conflict_archive
    from src.proj.db.io.output_lock import output_lock
    from src.res.factor.calculator import FactorCalculator

    def check() -> None:
        _require(_pause(root) == pause, 'Paused job changed')
        if (root / 'yield').exists():
            raise MaintenanceYield('Priority work requested')

    check()
    names = _pending(work).get(day, [])
    _require(trigger in names, 'Paused partition is outside pending values')
    _completed_day(root, db, work, day)
    # A process can die after replacement but before the final values receipt.
    # Check pending siblings even when their grid now looks complete.
    for name in names:
        _untouched(root, db, work, name, day)
    differences = _scan(day, names, True)
    _require(trigger in differences, 'No listing difference at paused partition')
    description = DB.load('information', 'description', missing_ok=False)
    codes = pd.Index(sorted({code for added in differences.values() for code in added}))
    listings = _listings(day, codes, description)
    # Publish the trigger last so an orderly yield can resume from the remaining items.
    prepared = []
    with replay_conflict_archive():
        for name in sorted(differences, key=lambda n: n == trigger):
            check()
            prepared.append(_calculate(name, day, differences[name], listings, check))
    guard = replay._IsolatedCheckpoint(root, db)
    for candidate in prepared:
        with output_lock(FactorCalculator.get(candidate.name).target_path(day)):
            check()
            _publish(guard, work, candidate)
    _completed_day(root, db, work, day)


def _inside(name: str, day: int, digest: str, apply: bool) -> int:
    from src.data.loader.financial_versions import verified_replay_mounts

    root = Path(replay._MOUNTED_ROOT)
    _require(os.environ.get(REPLAY_GENERATION_ENV) == str(root) and verified_replay_mounts(), 'Missing v4 overlay')
    pause = _pause(root)
    _require(sha256(pause).hexdigest() == digest, 'Pause identity changed')
    ledger = PATH.lc_machine / REVIEWED_REPLAY / 'progress.sqlite'
    mode = 'rw' if apply else 'ro'
    with (closing(sqlite3.connect((root / 'admission.sqlite').as_uri() + '?mode=' + mode, uri=True)) as db,
          closing(sqlite3.connect(ledger.as_uri() + '?mode=' + mode, uri=True)) as work):
        try:
            def checkpoint(_item: str) -> None:
                if (root / 'yield').exists() or (root / 'stop').exists():
                    raise MaintenanceYield('Recovery verification interrupted')

            token = replay._VALIDATION_PROGRESS.set(checkpoint)
            try:
                _verify(root, db)
            finally:
                replay._VALIDATION_PROGRESS.reset(token)
            if apply:
                _recover(root, db, work, name, day, pause)
            else:
                pending = _pending(work)
                count = 0
                for date, names in pending.items():
                    if (root / 'yield').exists() or (root / 'stop').exists():
                        raise MaintenanceYield('Preview interrupted')
                    count += len(_scan(date, names, False))
                Logger.stdout(f'Pending dates: {len(pending)}, existing stock partitions with grid differences: {count}')
        except MaintenanceYield:
            return replay._DEFERRED
    return 0


def _launch(root: Path, baseline: Path, apply: bool) -> int:
    from src.ops.patch_admission import business_lease
    from src.ops.patch_ledger import git
    from src.ops.scheduling.autofix_sandbox import preflight
    from src.ops.scheduling.config import runtime_dir
    from src.shared.file_ops import move_no_replace

    with (portalocker.Lock(root.parent / 'reviewed-replay.lock', timeout=0),
          business_lease(runtime_dir(), root=PATH.main), TemporaryDirectory(dir=root.parent) as temp):
        if apply:
            replay._check_values_hold(root)
        raw = _pause(root)
        name, day = '', 0
        if apply:
            at = int(json.loads(raw)['at'])
            journal = subprocess.check_output(
                ['journalctl', '-u', 'learndl-aux-continuous-maintenance.service', '--since', f'@{at-10}',
                 '--until', f'@{at+2}', '--no-pager', '-o', 'cat'], text=True, timeout=15)
            name, day = _trigger(journal)
        archive = root / f'paused-{name}-{day}.json'
        _require(not archive.exists() and not archive.is_symlink(), 'Existing pause archive')
        head = git(PATH.main, 'rev-parse', 'HEAD').decode().strip()
        _require(not git(PATH.main, 'status', '--porcelain', '--untracked-files=normal')
                 and replay._generation_commit(root, head) == _COMMIT, 'Unexpected or uncommitted recovery checkout')
        scan = root / 'pit-scan'
        _require(not scan.is_symlink() and replay._confirmed_report(scan, replay._scan_request(_COMMIT, root, baseline)),
                 'PIT handoff is missing or stale')
        checkout = Path(temp)
        replay._stage_checkout(checkout, _COMMIT, head)
        args = replay._isolated_command(root, baseline, checkout, preflight())
        split = args.index('--')
        # Expose only the bridge alongside the historical code. Do not patch the pinned checkout.
        script = str(Path(replay._MOUNTED_ROOT).parent / Path(__file__).name)
        program = ("import runpy,sys\nentry=runpy.run_path(sys.argv[1])['_inside']\n"
                   "sys.exit(entry(sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]=='apply'))")
        command = [*args[:split], '--ro-bind', str(Path(__file__).resolve()), script,
                   *args[split:split+3], '-c', program, script, name, str(day), sha256(raw).hexdigest(),
                   'apply' if apply else 'preview']
        guard = replay._ManualCheckpoint()
        try:
            code = replay._coordinate(root, root, command, guard)
        finally:
            guard.close()
        if apply and code == 0:
            _require(_pause(root) == raw, 'Pause changed during recovery')
            proof = json.loads((root / f'reviewed-universe-{name}-{day}.json').read_bytes())
            _require(proof['status'] == 'verified' and proof['scope'] == _SCOPE and proof['factor'] == name
                     and proof['day'] == day, 'Missing trigger receipt')
            replay._check_values_hold(root)
            move_no_replace(root / 'paused.json', archive)
        return code


def main() -> int:
    """Preview pending grids, or explicitly repair the single paused date."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Recover the paused date and archive that pause on success')
    args = parser.parse_args()
    root = PATH.lc_machine / 'financial_version_replays' / 'v4'
    baseline = PATH.lc_machine / 'financial_version_snapshots' / 'v4'
    _require(root.resolve() == root and baseline.resolve() == baseline and (root / 'admission.sqlite').is_file(),
             'An existing admitted v4 generation is required')
    try:
        return _launch(root, baseline, args.apply)
    except MaintenanceYield:
        return replay._DEFERRED


if __name__ == '__main__':
    raise SystemExit(main())
