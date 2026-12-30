"""Verify synchronized PIT journal pages and collect disclosure keys for local investigation."""
from __future__ import annotations

import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from src.ops.artifact_exchange.core import Config
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.maintenance_jobs.financial_journal import REPLAY_REVISION
from src.ops.maintenance_jobs.financial_conflicts import _baseline_inventory
from src.ops.tasks.log_handoff import task_key
from src.proj import Logger, PATH
from src.shared.file_ops import atomic_bytes

__all__ = ['collect', 'main']


def _events(root: Path, published: int):
    cursor = 1
    for path in sorted(root.glob('*.jsonl.gz')):
        start, end, digest = path.name.removesuffix('.jsonl.gz').split('-')
        if int(start) > published:
            break
        data = path.read_bytes()
        if int(start) != cursor or int(end) < cursor or int(end) > published or sha256(data).hexdigest() != digest:
            raise ValueError(f'Incomplete or inconsistent PIT journal at {path.name}')
        rows = gzip.decompress(data).splitlines()
        if len(rows) != int(end) - cursor + 1:
            raise ValueError(f'PIT journal row count mismatch at {path.name}')
        for row in rows:
            yield cursor, json.loads(row)
            cursor += 1
    if cursor != published + 1:
        raise ValueError(f'Waiting for PIT journal events {cursor} through {published}')


def collect(root: Path, output: Path) -> Path:
    """Only summarize a continuous published prefix. Keep candidate history and receipts apart."""
    index = json.loads((root / 'index.json').read_bytes())
    if (index['revision'] != REPLAY_REVISION or root.parent.name != task_key(index['host'])
            or not 0 <= index['published'] <= index['recorded']):
        raise ValueError('Invalid financial archive identity or cursor')
    known = _baseline_inventory()
    groups: dict[str, dict] = {}
    for ordinal, event in _events(root, index['published']):
        key = event['key']
        case = groups.setdefault(key, dict(first=ordinal, blocked=0, factors=set(), dates=set(), sets=set(), cutoffs=set(),
                                           versions=set(), review='', blocked_days=[], check='', prelisting=0))
        case['last'] = ordinal
        case['versions'].add(event['identity']['commit'])
        if event['kind'] == 'review':
            case['review'] = event['receipt']['status']
            case['blocked_days'] = event['receipt'].get('blocked_days', [])
            case['check'] = event['receipt']['candidate_check']
        elif event['kind'] == 'blocked':
            if event.get('prelisting') is True:
                case['prelisting'] += 1
                continue
            case['blocked'] += 1
            case['cutoffs'].add(event['asof'])
            case['sets'].add(tuple(event['candidates']))
            if event['factor']:
                case['factors'].add(event['factor'])
            if event['factor_day']:
                case['dates'].add(event['factor_day'])
        else:
            raise ValueError('Unknown journal event')
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['table', 'field', 'secid', 'period', 'available_date', 'cohort', 'previous', 'review',
                     'blocked_days', 'candidate_check', 'blocked_events', 'candidate_sets', 'factors',
                     'factor_days', 'first_event', 'last_event', 'commits', 'earlier_review', 'prior_blocked_days', 'asof',
                     'prelisting_events'])
    for key, row in sorted(groups.items()):
        entry = known.get(key, {})
        writer.writerow([*key.split('/'), entry.get('review', 'new'), entry.get('baseline_status', ''),
                         row['review'], json.dumps(row['blocked_days']), row['check'], row['blocked'],
                         json.dumps(sorted(row['sets'])), '|'.join(sorted(row['factors'])),
                         json.dumps(sorted(row['dates'])), row['first'], row['last'], '|'.join(sorted(row['versions'])),
                         entry.get('earlier_review') or entry.get('review', ''), entry.get('blocked_days', ''),
                         json.dumps(sorted(row['cutoffs'])), row['prelisting']])
    target = output / f'{REPLAY_REVISION}.csv'
    atomic_bytes(target, buffer.getvalue().encode('utf-8-sig'))
    Logger.stdout(f"{index['published']}/{index['recorded']} PIT events, {len(groups)} keys, "
                  f"{len(set(groups) - known.keys())} outside baseline. {target}", vb_level=0)
    return target


def main() -> None:
    """Run on the Mac with the configured receiver and the original journal still on the share."""
    config = Config.load()
    if config.role != 'receiver':
        raise RuntimeError('Collect the financial review archive on the receiver')
    roots = [p.parent for p in RUNTIME_STATE.root(config.shared_root).glob(f'*/{REPLAY_REVISION}/index.json')]
    if len(roots) != 1:
        raise RuntimeError(f'Expected one synchronized financial archive, found {len(roots)}')
    collect(roots[0], PATH.rslt_custom / 'financial_pit_review')


if __name__ == '__main__':
    main()
