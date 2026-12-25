"""Persist disclosure-level evidence for outstanding financial conflicts before the factor replay."""
from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.data.loader import BS, CF, INDI, IS
from src.data.loader.financial_data import prior_financial_selection
from src.data.loader.financial_review import review_disclosure
from src.ops.maintenance_stages import bounds, progress
from src.ops.nightly_factor_repair import Repair, _fingerprint
from src.ops.scheduling.data_maintenance import show_progress
from src.proj import DB, Logger, PATH

from .financial_archive import record_review

__all__ = ['audit_baseline', 'audit_conflicts', 'audit_focus', 'verify_focus']

_FIELDS = {'income': ('ebit', 'ebitda'), 'indicator': ('invest_capital', 'roic')}
_TABLES = {'income': IS, 'indicator': INDI, 'balance': BS, 'cashflow': CF}


def _inventory(path: Path, first: int, last: int) -> dict[str, dict[str, str]]:
    targets = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if not first <= int(row['ann_date']) <= last:
                continue
            item = '/'.join(row[key] for key in ('table', 'field', 'secid', 'end_date', 'ann_date'))
            if item in targets or (row['preferred_candidate'] and
                                   row['preferred_candidate'] not in row['candidates'].split('|')):
                raise ValueError(f'Invalid financial review entry: {item}')
            targets[item] = row
    return targets


def _review_inventory(first: int, last: int) -> dict[str, dict[str, str]]:
    """Retain the frozen December 19 cases, enriching only unlogged legacy entries."""
    folder = PATH.conf / 'automation'
    targets = _inventory(folder / 'financial_pit_20261219.csv', first, last)
    for key, row in _inventory(folder / 'financial_pit_20261222.csv', first, last).items():
        if key in targets and (targets[key]['review'] != 'legacy' or targets[key]['candidates']):
            raise ValueError(f'Conflicting financial review entry: {key}')
        targets[key] = {**targets.get(key, {}), **row}
    extra = _inventory(folder / 'financial_pit_20261223.csv', first, last)
    if duplicates := targets.keys() & extra.keys():
        raise ValueError(f'Duplicate financial review entries: {sorted(duplicates)}')
    return targets | extra


def _candidate_check(entry: dict[str, str], targets: dict[str, dict[str, str]],
                     evidence: dict[str, object]) -> dict[str, str]:
    """Compare vendor rows at the logged priority, independently of any PIT correction."""
    if not entry['candidates']:
        return {'candidate_check': 'unlogged'}
    rows = evidence.get('rows')
    if not isinstance(rows, list) or not rows:
        return {'candidate_check': 'no_rows'}
    frame = pd.DataFrame(rows)
    flags = pd.to_numeric(frame.update_flag, errors='coerce').fillna(-1)
    top = frame.loc[flags.eq(flags.max())]
    field = entry['field']
    source = 'rd_exp' if field == 'core_rd_exp' else field
    expected = {None if x == 'null' else float(x) for x in entry['candidates'].split('|')}
    actual = {None if pd.isna(x) else float(x) for x in top[source]}
    result = {'candidate_check': 'same' if expected == actual else 'changed'}
    if not entry['preferred_candidate'] or field not in ('ebit', 'ebitda'):
        return result
    other = 'ebitda' if field == 'ebit' else 'ebit'
    key = '/'.join(('income', other, entry['secid'], entry['end_date'], entry['ann_date']))
    partner = targets.get(key, {}).get('preferred_candidate')
    if not partner:
        return result
    result['preferred_pair'] = 'absent'
    if other in top and 'report_type' in top:
        matched = (top.report_type.astype(str).eq('1')
                   & pd.to_numeric(top[field], errors='coerce').eq(float(entry['preferred_candidate']))
                   & pd.to_numeric(top[other], errors='coerce').eq(float(partner)))
        if matched.any():
            result['preferred_pair'] = 'present'
    return result


def _policy_ties(table: str, period: int, raw: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Include previously unlogged ties. Aliases are used only to find possible collisions."""
    access = INDI if table == 'indicator' else IS
    if raw.empty:
        raise RuntimeError(f'Empty financial PIT source: {table}/{period}')
    fields = [field for field in _FIELDS[table] if field in raw]
    rows = raw[['secid', access.ANN_DATA_COL, 'update_flag', *fields]].copy()
    rows = rows.assign(end_date=period, day=pd.to_numeric(rows[access.ANN_DATA_COL], errors='coerce'),
                       flag=pd.to_numeric(rows.update_flag, errors='coerce').fillna(-1))
    if access.supplements is not None:
        rows = access.supplements.alias(rows, 99991231)
    if table == 'indicator':
        rows = rows.loc[rows.secid.between(920000, 929999)]
    rows = rows.loc[rows.day.notna() & rows.secid.ge(0)]
    groups = ['secid', 'day']
    top = rows.loc[rows.flag.eq(rows.groupby(groups).flag.transform('max'))]
    result = {}
    for field in fields:
        counts = top.groupby(groups)[field].nunique(dropna=False)
        for code, day in counts[counts.gt(1)].index:
            item = f'{table}/{field}/{int(code)}/{period}/{int(day)}'
            result[item] = dict(table=table, field=field, secid=str(int(code)), end_date=str(period),
                                ann_date=str(int(day)), candidates='', preferred_candidate='', review='scan')
    return result


def _focus_inventory(ledger: Repair) -> dict[str, dict[str, str]]:
    # A disclosure before a replay segment may still affect that segment.
    # Keep the recorded log codes alongside any canonical issuer keys.
    targets = _inventory(PATH.conf / 'automation' / 'financial_pit_20261225.csv', 0, 99991231)
    if len(targets) != 705:
        raise ValueError('Incomplete financial PIT focus inventory')
    periods = ledger.read('scope', 'periods')
    if periods is None:
        periods = {table: [int(p) for p in DB.dates('financial', table)
                           if p % 10000 in (331, 630, 930, 1231)] for table in _FIELDS}
        if not all(periods.values()):
            raise ValueError('Missing financial PIT input partitions')
        ledger.mark('scope', 'periods', periods)
    for table, days in periods.items():
        for period in days:
            item = f'{table}/{period}'
            path = DB.DBPath('financial', table).path_exact(period)
            stamp = _fingerprint(path)
            record = ledger.read('ties', item)
            if record is None or stamp != record['stamp']:
                ledger.guard(stage='pit_focus', item=f'inventory/{item}')
                raw = _TABLES[table].get(period, table, overwrite=True)
                record = {'stamp': stamp, 'ties': _policy_ties(table, period, raw)}
                if _fingerprint(path) != stamp:
                    raise RuntimeError(f'Concurrent financial PIT publication: {item}')
                ledger.mark('ties', item, record)
            for key, row in record['ties'].items():
                targets.setdefault(key, row)
    return targets


def _dependencies(targets: dict[str, dict[str, str]]) -> dict[tuple[str, int], set[int]]:
    sources: dict[tuple[str, int], set[int]] = {}
    for row in targets.values():
        code, period = int(row['secid']), int(row['end_date'])
        table, field = row['table'], row['field']
        partitions = [(table, period)]
        if table == 'income':
            partitions.append(('cashflow' if field in _FIELDS['income'] else 'indicator', period))
        if table == 'indicator':
            partitions.append(('balance', period))
            if field == 'roic':
                annual = (period // 10000 - 1) * 10000 + 1231
                partitions.extend([('indicator', annual), ('balance', annual), ('income', period)])
        for source, day in partitions:
            alias = INDI.supplements.issuer_transition(code, day) if INDI.supplements else None
            sources.setdefault((source, day), set()).update(alias[:2] if alias else (code,))
    return sources


def verify_focus(ledger: Repair) -> None:
    """Check the frozen tie set and relevant issuer rows, ignoring unrelated daily appends."""
    targets = ledger.read('scope', 'disclosures')
    if targets is None or targets != _focus_inventory(ledger):
        raise RuntimeError('PIT tie inventory changed. Advance pit_focus before reusing comparisons.')
    for (table, period), codes in _dependencies(targets).items():
        item = f'{table}/{period}'
        path = DB.DBPath('financial', table).path_exact(period)
        stamp = _fingerprint(path)
        record = ledger.read('inputs', item)
        if record is not None and stamp == record['stamp']:
            continue
        ledger.guard(stage='pit_focus', item=f'verify/{item}')
        frame = _TABLES[table].get(period, table, overwrite=True)
        rows = frame.loc[frame.secid.isin(codes)] if not frame.empty else frame
        # Include column names and retain multiplicity independently of row order.
        payload = rows.sort_index(axis=1).to_json(orient='records', lines=True, double_precision=15)
        digest = sha256('\n'.join(sorted(payload.splitlines())).encode()).hexdigest()
        if stamp != _fingerprint(path):
            raise RuntimeError(f'Concurrent financial PIT publication: {item}')
        if record is not None and record['digest'] != digest:
            raise RuntimeError(f'Financial evidence changed at {item}. Advance pit_focus before reuse.')
        ledger.mark('inputs', item, {'stamp': stamp, 'digest': digest})


def _intervals(before: dict, after: dict) -> list[list[int]]:
    """Only changed as-of values or protection states can reopen a verified comparison."""
    if before.keys() != after.keys():
        raise ValueError('Financial selection boundaries changed during comparison')
    dates = sorted(map(int, after))
    intervals: list[list[int]] = []
    for start, stop in zip(dates, dates[1:] + [99991231]):
        if before[str(start)] == after[str(start)]:
            continue
        if intervals and intervals[-1][1] == start:
            intervals[-1][1] = stop
        else:
            intervals.append([start, stop])
    return intervals


def audit_focus(ledger: Repair, anchor: Repair) -> None:
    """Compare the live selector with the exact prior history contract, in a separate ledger."""
    latest = anchor.read('priority', 'latest')
    baseline = None
    if latest:
        prior = Repair(ledger.db, ledger.guard, ledger.reserve, revision=latest['revision'], scoped=True)
        plan = prior.read('scope', 'priority')
        if plan:
            baseline = plan['contract']
    audit_conflicts(ledger, focus=True, server=baseline != 'pit_cumulative_basis_v3')
    verify_focus(ledger)
    targets = ledger.read('scope', 'disclosures')
    if targets is None:
        raise RuntimeError('Missing frozen PIT focus scope')
    results = ledger.receipts('disclosures')
    changes = {key: results[key]['intervals'] for key in targets if results[key].get('intervals')}
    ledger.mark('scope', 'selection', {'contract': baseline, 'changes': changes})
    logged = [results[key] for key, row in targets.items() if row.get('review') != 'scan']
    blocked = [row for row in logged if row.get('blocked_days')]
    later = sum(row['status'] != 'blocked' for row in blocked)
    detail = (f'PIT focus: {len(logged)} logged keys {dict(Counter(row["status"] for row in logged))}, '
              f'{len(blocked)} blocked at any boundary ({later} only at additional boundaries), '
              f'{len(targets) - len(logged)} additional ties scanned, '
              f'{len(changes)} selection changes. Pending downstream acceptance.')
    Logger.info(detail, vb_level=0)
    progress(ledger.guard, len(targets), detail)


def _baseline_inventory() -> dict[str, dict[str, str]]:
    frozen = _inventory(PATH.conf / 'automation' / 'financial_pit_20261225_baseline.csv', 0, 99991231)
    counts = Counter((row['review'], row['baseline_status']) for row in frozen.values())
    if (len(frozen) != 1020 or counts['pending', 'blocked'] != 606 or counts['scan', 'blocked'] != 106
            or any(row['preferred_candidate'] for row in frozen.values())):
        raise ValueError('Incomplete frozen financial review baseline')
    # Evidence only. Retain old case labels separately so a previous resolution
    # cannot silently change a new candidate list or a later withdrawal.
    targets = _review_inventory(0, 99991231)
    for key, row in frozen.items():
        targets[key] = dict(row, earlier_review=targets.get(key, {}).get('review', ''))
    if len(targets) != 1382:
        raise ValueError('Financial review baseline changed')
    return targets


def audit_baseline(ledger: Repair) -> None:
    """Fresh disclosure checks for the complete known set, without inheriting any v1 receipts."""
    targets = _baseline_inventory()
    stored = ledger.read('scope', 'disclosures')
    if stored is None:
        ledger.mark('scope', 'disclosures', targets)
    elif stored != targets:
        raise ValueError('Review inventory differs from the frozen scope')
    audit_conflicts(ledger, archive=True)
    results = ledger.receipts('disclosures')
    groups: dict[str, dict[str, int]] = {}
    for key, entry in targets.items():
        row = results[key]
        blocked = bool(row.get('blocked_days'))
        cohort = ('original' if entry['review'] == 'pending' else 'extra') if (
            entry.get('baseline_status') == 'blocked') else 'other'
        counts = groups.setdefault(cohort, {})
        status = str(row['status'])
        if blocked and status != 'blocked':
            status = 'later_blocked'
        counts[status] = counts.get(status, 0) + 1
    ledger.mark('scope', 'boundary_counts', groups)
    Logger.info(f'Financial review by baseline cohort: {groups}. Awaiting downstream checks.', vb_level=0)


def audit_conflicts(ledger: Repair, *, focus: bool = False, server: bool = False, archive: bool = False) -> None:
    """Complete evidence collection only. Open questions must stay visible after a restart."""
    guard = ledger.guard
    targets = ledger.read('scope', 'disclosures')
    if targets is None:
        first, last = bounds(guard, 0, 99991231)
        targets = _focus_inventory(ledger) if focus else _review_inventory(first, last)
        ledger.mark('scope', 'disclosures', targets)
    if focus:
        verify_focus(ledger)
    done = ledger.receipts('disclosures')
    counts = Counter(str(done[key]['status']) for key in targets if key in done)
    checks = Counter(str(done[key]['candidate_check']) for key in targets if key in done)
    pairs = Counter(str(done[key]['preferred_pair']) for key in targets if key in done and 'preferred_pair' in done[key])
    total = len(targets)
    count = sum(counts.values())
    phase = 'pit_focus' if focus else 'pit_review'
    show_progress(guard, phase, count, total, 'disclosures')
    for key, entry in targets.items():
        if key in done:
            continue
        guard(stage=phase, item=key)
        case = (entry['table'], entry['field'], int(entry['secid']), int(entry['end_date']), int(entry['ann_date']))
        result = review_disclosure(*case)
        if focus and entry['field'] in _FIELDS.get(entry['table'], ()):
            with prior_financial_selection(server=server):
                previous = review_disclosure(*case)
            before, after = previous.get('pit', {}), result.get('pit', {})
            if not isinstance(before, dict) or not isinstance(after, dict) or not before or not after:
                raise RuntimeError(f'Missing financial PIT selection evidence: {key}')
            if previous['rows'] != result['rows']:
                raise ValueError(f'Financial input changed during PIT selection check: {key}')
            result.update(previous_pit=before, intervals=_intervals(before, after))
        check = _candidate_check(entry, targets, result)
        result.update(check)
        if archive:
            record_review(key, entry, result)
        ledger.mark('disclosures', key, result)
        checks[check['candidate_check']] += 1
        if 'preferred_pair' in check:
            pairs[check['preferred_pair']] += 1
        counts[str(result['status'])] += 1
        count += 1
        show_progress(guard, phase, count, total, 'disclosures', last_completed=key)
        progress(guard, count, f'{count}/{total} financial disclosure checks recorded')
    detail = (f'Financial PIT review: {count}/{total} checked, {dict(counts)}. '
              f'Candidate checks: {dict(checks)}. Preferred pair by key: {dict(pairs)}. Pending acceptance.')
    Logger.info(detail, vb_level=0)
    progress(guard, count, detail)
