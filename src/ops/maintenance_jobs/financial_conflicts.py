"""Persist disclosure-level evidence for outstanding financial conflicts before the factor replay."""
from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path

import pandas as pd

from src.data.loader.financial_review import review_disclosure
from src.ops.maintenance_stages import bounds, progress
from src.ops.nightly_factor_repair import Repair
from src.ops.scheduling.data_maintenance import show_progress
from src.proj import Logger, PATH

__all__ = ['audit_conflicts']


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


def audit_conflicts(ledger: Repair) -> None:
    """Complete evidence collection only. Open questions must stay visible after a restart."""
    guard = ledger.guard
    targets = ledger.read('scope', 'disclosures')
    if targets is None:
        first, last = bounds(guard, 0, 99991231)
        targets = _review_inventory(first, last)
        ledger.mark('scope', 'disclosures', targets)
    done = ledger.receipts('disclosures')
    counts = Counter(str(done[key]['status']) for key in targets if key in done)
    checks = Counter(str(done[key]['candidate_check']) for key in targets if key in done)
    pairs = Counter(str(done[key]['preferred_pair']) for key in targets if key in done and 'preferred_pair' in done[key])
    total = len(targets)
    count = sum(counts.values())
    show_progress(guard, 'pit_review', count, total, 'disclosures')
    for key, entry in targets.items():
        if key in done:
            continue
        guard(stage='pit_review', item=key)
        result = review_disclosure(entry['table'], entry['field'], int(entry['secid']),
                                   int(entry['end_date']), int(entry['ann_date']))
        check = _candidate_check(entry, targets, result)
        result.update(check)
        ledger.mark('disclosures', key, result)
        checks[check['candidate_check']] += 1
        if 'preferred_pair' in check:
            pairs[check['preferred_pair']] += 1
        counts[str(result['status'])] += 1
        count += 1
        show_progress(guard, 'pit_review', count, total, 'disclosures', last_completed=key)
        progress(guard, count, f'{count}/{total} financial disclosure checks recorded')
    detail = (f'Financial PIT review: {count}/{total} checked, {dict(counts)}. '
              f'Candidate checks: {dict(checks)}. Preferred pair by key: {dict(pairs)}. Pending acceptance.')
    Logger.info(detail, vb_level=0)
    progress(guard, count, detail)
