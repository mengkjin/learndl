"""Scan a stable local snapshot for financial candidate differences and archived conflicts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from typing import NotRequired, TypedDict

import pandas as pd

from src.data.loader import INDI
from src.ops.financial_review_archive import _events
from src.ops.maintenance_jobs.financial_conflicts import _baseline_inventory
from src.ops.tasks.log_handoff import task_key
from src.proj import DB, Logger
from src.proj.db.io.vendor_versions import observed_rows
from src.shared.file_ops import atomic_bytes

__all__ = ['scan', 'combine_archives', 'main']

_TABLES = ('income', 'balance', 'cashflow', 'indicator')
_META = {'secid', 'end_date', 'date', 'ann_date', 'f_ann_date', 'update_flag', 'report_type', 'comp_type', 'end_type'}


class _Case(TypedDict):
    raw: list[float | None]
    journal: set[tuple[str, ...]]
    factors: set[str]
    versions: set[str]
    review: NotRequired[str]
    reason: NotRequired[str]
    baseline: NotRequired[str]
    readback: NotRequired[list[float | str | None]]
    canonical_key: NotRequired[str]
    conflicting_fields: NotRequired[set[str]]
    prelisting: NotRequired[set[tuple[str, ...]]]
    prelisting_events: NotRequired[int]


def _case() -> _Case:
    return {'raw': [], 'journal': set(), 'factors': set(), 'versions': set()}


def _partitions():
    return {(table, int(period)): DB.DBPath('financial', table).path_exact(int(period)).stat().st_mtime_ns
            for table in _TABLES for period in DB.dates('financial', table)
            if int(period) % 10000 in {331, 630, 930, 1231}}


def scan():
    """Yield a per-quarter inventory of numeric differences at the top provider priority."""
    stamps = _partitions()
    if set(table for table, _ in stamps) != set(_TABLES):
        raise ValueError('Financial scan requires all four tables')
    for table, period in sorted(stamps):
        raw = observed_rows(DB.load('financial', table, period, check_na_cols=False, vendor_history=True))
        if raw.empty:
            yield dict(table=table, period=period, empty=True, keys=[])
            continue
        axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
        raw = raw.loc[raw.secid.ge(0) & raw[axis].notna()]
        if table != 'indicator':
            raw = raw.loc[raw.report_type.astype(str).isin({'1', '5'})]
        fields = sorted({str(col) for col in raw.select_dtypes(include='number')} - _META)
        raw = raw.assign(_source_secid=raw.secid, end_date=period)
        if INDI.supplements is not None:
            raw = INDI.supplements.alias(raw, 99991231)
        scope = ['secid', axis]
        multi = raw.loc[raw.duplicated(scope, keep=False)]
        flags = pd.to_numeric(multi.update_flag, errors='coerce').fillna(-1)
        top = multi.loc[flags.eq(flags.groupby([multi[key] for key in scope]).transform('max'))]
        differences = top.groupby(scope)[fields].nunique(dropna=False)
        keys = []
        source_codes = {}
        for scope_key, columns in differences.iterrows():
            if not isinstance(scope_key, tuple):
                raise ValueError(f'Invalid financial comparison key: {scope_key}')
            code, day = scope_key
            disputed = list(columns.index[columns.gt(1)])
            if not disputed:
                continue
            matching = top.loc[top.secid.eq(code) & top[axis].eq(day)]
            candidates = matching[disputed]
            codes = sorted(set(map(int, matching['_source_secid'])))
            if codes != [int(code)]:
                source_codes[f'{code}/{day}'] = codes
            for field in disputed:
                values = [None if pd.isna(value) else float(value) for value in candidates[field].unique()]
                keys.append([int(code), int(day), field, values])
        path = DB.DBPath('financial', table).path_exact(period)
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        yield dict(table=table, period=period, digest=digest, observations=len(raw), fields=len(fields), keys=keys, source_codes=source_codes)
    if stamps != _partitions():
        raise RuntimeError('Financial input partitions changed during scan')
    yield dict(final=True, partitions=len(stamps), unchanged=True)


def combine_archives(scan_rows, archives: list[Path], decisions: Path | None = None, readback: Path | None = None):
    """Preserve each raw and journal key, with its distinct candidate sets and factor contexts."""
    cases: defaultdict[str, _Case] = defaultdict(_case)
    for batch in scan_rows:
        for code, day, field, values in batch.get('keys', []):
            key = f"{batch['table']}/{field}/{code}/{batch['period']}/{day}"
            cases[key]['raw'] = values
    for key, entry in _baseline_inventory().items():
        cases[key]['baseline'] = entry.get('baseline_status', 'listed')
    if readback is not None:
        seen = set()
        for line in readback.read_text().splitlines():
            if not line.startswith('PIT='):
                continue
            for key, observation in json.loads(line.removeprefix('PIT=')).items():
                if key in seen or key not in cases or not cases[key]['raw']:
                    raise ValueError(f'Unmatched or duplicate financial readback: {key}')
                seen.add(key)
                cases[key]['readback'] = observation
        if len(seen) != sum(bool(entry['raw']) for entry in cases.values()):
            raise ValueError('Financial readback does not cover the scan')
    watermarks = {}
    def record(event: dict) -> None:
        if event['kind'] != 'blocked':
            return
        entry = cases[event['key']]
        if event.get('prelisting') is True:
            entry.setdefault('prelisting', set()).add(tuple(event['candidates']))
            entry['prelisting_events'] = entry.get('prelisting_events', 0) + 1
            entry['versions'].add(str(event['identity']['commit']))
            return
        entry['journal'].add(tuple(event['candidates']))
        entry['versions'].add(str(event['identity']['commit']))
        if event['factor'] and not event.get('prelisting'):
            entry['factors'].add(event['factor'])
        if '/_whole_row/' in event['key']:
            fields = entry.setdefault('conflicting_fields', set())
            for row in event.get('rows', ()):
                fields.update(filter(None, str(row.get('_whole_fields') or '').split('|')))

    for archive in archives:
        if archive.is_file() and archive.suffix == '.sqlite':
            key = str(archive.resolve())
            if key in watermarks:
                raise ValueError(f'Duplicate financial journal: {key}')
            with closing(sqlite3.connect(f'{archive.resolve().as_uri()}?mode=ro', uri=True)) as db:
                count = 0
                for count, (ordinal, body) in enumerate(db.execute('SELECT id,body FROM events ORDER BY id'), 1):
                    if ordinal != count:
                        raise ValueError(f'Incomplete financial journal: {archive}/{count}')
                    record(json.loads(body))
            watermarks[key] = dict(published=None, recorded=count)
        else:
            index = json.loads((archive / 'index.json').read_text())
            if (not 0 <= index['published'] <= index['recorded'] or archive.name != index['revision']
                    or archive.parent.name != task_key(index['host'])):
                raise ValueError(f'Inconsistent archive index: {archive}')
            key = f"{index['host']}/{index['revision']}"
            if key in watermarks:
                raise ValueError(f'Duplicate financial archive: {key}')
            watermarks[key] = dict(published=index['published'], recorded=index['recorded'])
            for _, event in _events(archive, index['published']):
                record(event)
    if decisions is not None:
        with decisions.open(newline='', encoding='utf-8-sig') as stream:
            for decision in csv.DictReader(stream):
                cases[decision['key']]['review'] = decision['status']
                cases[decision['key']]['reason'] = decision['reason']
    if INDI.supplements is not None:
        for key, row in cases.items():
            table, field, secid, period, day = key.split('/')
            if pair := INDI.supplements.issuer_transition(int(secid), int(period)):
                row['canonical_key'] = f'{table}/{field}/{pair[1]}/{period}/{day}'
    return dict(watermarks=watermarks, keys={
        key: {column: sorted(value) if isinstance(value, set) else value for column, value in row.items()}
        for key, row in sorted(cases.items())})


def main():
    """Write an offline audit; no production paths or provider requests are used."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Report file under the local custom financial results directory')
    parser.add_argument('--scan', type=Path, help='Reuse a completed SCAN log from the source host')
    parser.add_argument('--archive', type=Path, action='append', default=[],
                        help='Published archive directory or a local read-only conflicts.sqlite journal')
    parser.add_argument('--decisions', type=Path)
    parser.add_argument('--readback', type=Path, help='Completed source PIT probe over every raw scan key')
    args = parser.parse_args()
    from src.proj import PATH

    root = (PATH.main / 'results' / 'custom' / 'financial_pit_review').resolve()
    target = args.output.resolve()
    if not target.is_relative_to(root):
        parser.error(f'Output must be under {root}')
    if args.scan is None:
        rows = list(scan())
    else:
        rows = [json.loads(line.removeprefix('SCAN=')) for line in args.scan.read_text().splitlines()
                if line.startswith('SCAN=')]
    if not rows or rows[-1] != dict(final=True, partitions=len(rows) - 1, unchanged=True):
        raise ValueError('Missing complete stable financial scan')
    inventory = combine_archives(rows, args.archive, args.decisions, args.readback)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(target, json.dumps(dict(partitions=rows, **inventory), ensure_ascii=False).encode())
    Logger.stdout(f'{len(rows) - 1} financial partitions, {len(inventory["keys"])} unique keys', vb_level=0)


if __name__ == '__main__':
    main()
