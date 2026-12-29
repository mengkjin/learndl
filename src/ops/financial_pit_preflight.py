"""Persist independently verifiable quarterly PIT checks and a complete replay admission report."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from hashlib import file_digest, sha256
import gzip
import json
from pathlib import Path
from typing import TypedDict

import pandas as pd

from src.data.loader.financial_pit import FinancialPIT, financial_pit_cache
from src.data.loader.free_cash_flow import FREE_CASH_FLOW_START
from src.ops.financial_pit_scan import audit_period
from src.ops.financial_pit_types import Issue, Report, ScanError
from src.ops.scheduling.data_maintenance import MaintenanceYield
from src.proj import DB, Logger, PATH
from src.shared.file_ops import atomic_bytes, atomic_json

__all__ = ['run_scan', 'passed', 'queue_report', 'daily_scan']

_CORE = ('balance', 'income', 'cashflow', 'indicator')
_RELATED = ('disclosure', 'forecast', 'express')


class _Partition(TypedDict):
    identity: str
    issues: list[Issue]
    counts: dict[str, int]
    disclosures: list[dict]


def _encode(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, default=int).encode()


def _digest(path: Path) -> str:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked PIT input: {path}')
    before = path.stat()
    with path.open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'PIT input changed during audit: {path}')
    return digest


def _rules() -> str:
    # A new implementation invalidates the proofs. A dated Feather decision only affects its own partition.
    inputs = PATH.resource / 'default_data'
    supplement = inputs / 'supplement' / 'financial'
    paths = [inputs / 'mapping' / 'financial' / 'issuer_history.csv',
             *(p for p in supplement.rglob('*') if p.is_file() and p.suffix in ('.json', '.feather', '.csv')
               and p != supplement / 'versions.feather'),
             *(PATH.main / 'src' / 'data' / 'loader').glob('financial*.py'),
             PATH.main / 'src' / 'data' / 'loader' / 'free_cash_flow.py',
             *(inputs / 'mapping' / 'code').glob('*.json'),
             *(PATH.main / 'src' / 'proj' / 'db').rglob('*.py'),
             *(PATH.main / 'src' / 'ops' / name for name in
               ('financial_version_replay.py', 'financial_pit_scan.py', 'financial_pit_preflight.py'))]
    return sha256(_encode({str(path.relative_to(PATH.main)): _digest(path) for path in paths})).hexdigest()


def _inventory(through: int) -> list[tuple[int, str]]:
    return sorted((int(p), table) for table in _CORE for p in DB.dates('financial', table)
                  if int(p) <= through and int(p) % 10000 in (331, 630, 930, 1231))


def _identity(view: FinancialPIT, rules: str, table: str, period: int, through: int) -> str:
    sources = {}
    dependencies = (table, 'cashflow') if table == 'indicator' and period >= FREE_CASH_FLOW_START else (table,)
    for source in (*dependencies, *_RELATED):
        path = DB.DBPath('financial', source).path_exact(period)
        sources[source] = _digest(path) if source == table or path.exists() else None
    decisions = [{k: v for k, v in r.items() if pd.notna(v)} for target in dependencies
                 for r in view.versions.period(target, period).to_dict('records')]
    return sha256(_encode([rules, through, table, period, sources, decisions])).hexdigest()


def _load(path: Path, identity: str) -> _Partition | None:
    try:
        payload = path.read_bytes()
        if path.with_suffix('.sha256').read_text() != sha256(payload).hexdigest():
            return None
        receipt: _Partition = json.loads(payload)
        if receipt['identity'] == identity and set(receipt) == set(_Partition.__annotations__):
            return receipt
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def passed(report: Report) -> bool:
    return (0 < report['partitions'] == report['checked'] and not report['errors']
            and not any(i['blocking'] for i in report['issues']))


def run_scan(root: Path, view: FinancialPIT, through: int, *,
             progress: Callable[[int, int, str], None]) -> Report:
    """Never carry a failed partition over a retry. Only the complete report can open the gate."""
    from src.ops.financial_version_replay import verify_disclosure_boundaries

    rules = _rules()
    inventory = _inventory(through)
    errors: list[ScanError] = []
    coverage = {name: [period for period, table in inventory if table == name] for name in _CORE}
    # A frozen generation may never silently shrink between retries, even without reviewed rows.
    for name, periods in coverage.items():
        for path in sorted((root / 'parts').glob(f'{name}-????????.json')):
            value = path.stem.split('-')[-1]
            if value.isdecimal() and int(value) <= through and int(value) not in periods:
                errors.append({'table': name, 'period': int(value), 'error': 'Previously scanned partition missing'})
    missing = set(_CORE).difference(t for _, t in inventory)
    for name in sorted(missing):
        errors.append({'table': name, 'period': 0, 'error': 'No frozen partitions'})
    for entry in view.versions.records.to_dict('records'):
        if (entry['end_date'], entry['table']) not in inventory:
            errors.append({'table': entry['table'], 'period': int(entry['end_date']), 'error': 'Missing reviewed partition'})
    counts: Counter[str] = Counter()
    signatures = []
    issues: list[Issue] = []
    disclosures: list[dict] = []
    checked = 0
    for period, table in inventory:
        label = f'{table}/{period}'
        progress(checked, len(inventory), label)
        try:
            identity = _identity(view, rules, table, period, through)
            signatures.append((label, identity))
            path = root / 'parts' / f'{table}-{period}.json'
            receipt = _load(path, identity)
            if receipt is None:
                before = len(errors)
                boundaries: list[dict] = []
                with financial_pit_cache():
                    for record in view.versions.period(table, period).to_dict('records'):
                        progress(checked, len(inventory), f"{label}/{record['secid']}")
                        try:
                            boundaries.extend(verify_disclosure_boundaries(view, records=[record]))
                        except MaintenanceYield:
                            raise
                        except Exception as exc:
                            errors.append({'table': table, 'period': period,
                                           'error': f"{record['secid']}: {type(exc).__name__}: {exc}"})
                    found, summary = audit_period(view, table, period, through)
                if _identity(view, rules, table, period, through) != identity:
                    raise ValueError('Financial partition changed during audit')
                receipt = _Partition(identity=identity, issues=found, counts=summary, disclosures=boundaries)
                payload = _encode(receipt)
                if before != len(errors):
                    issues.extend(found)
                    continue
                atomic_bytes(path, payload)
                atomic_bytes(path.with_suffix('.sha256'), sha256(payload).hexdigest().encode())
            issues.extend(receipt['issues'])
            disclosures.extend(receipt['disclosures'])
            counts.update(receipt['counts'])
            checked += 1
        except MaintenanceYield:
            raise
        except Exception as exc:
            Logger.warning(f'PIT scan {label} failed: {type(exc).__name__}: {exc}')
            errors.append({'table': table, 'period': period, 'error': f'{type(exc).__name__}: {exc}'})
    progress(checked, len(inventory), 'summary')
    # Also verify all cache hits, and re-check early inputs after later quarters have been read.
    for label, digest in signatures:
        table, key = label.split('/')
        progress(checked, len(inventory), f'verify/{label}')
        try:
            if _identity(view, rules, table, int(key), through) != digest:
                raise ValueError('Input changed after partition validation')
        except MaintenanceYield:
            raise
        except Exception as exc:
            errors.append({'table': table, 'period': int(key), 'error': f'{type(exc).__name__}: {exc}'})
    if inventory != _inventory(through) or rules != _rules():
        errors.append({'table': 'scope', 'period': 0, 'error': 'Input scope changed during the scan'})
    if len(disclosures) != len(view.versions.records):
        errors.append({'table': 'scope', 'period': 0, 'error': 'Incomplete disclosure receipts'})
    counts['disclosures'] = len(disclosures)
    report = Report(identity=sha256(_encode([through, rules, view.versions.digest, signatures])).hexdigest(),
                    through=through, checked=checked, partitions=len(inventory), errors=errors,
                    issues=issues, counts=dict(counts), coverage=coverage)
    atomic_json(root / 'disclosures.json', disclosures)
    atomic_bytes(root / 'report.json', _encode(report))
    return report


def daily_scan(day: int, changes: dict[tuple[str, int], set[int]]) -> tuple[bytes | None, bool]:
    """Check the reviewed read path on published daily changes without switching the production loader."""
    from src.data.loader import INDI
    from src.data.loader.financial_versions import FinancialVersions

    versions = FinancialVersions(PATH.resource / 'default_data' / 'supplement' / 'financial' / 'versions.feather')
    view = FinancialPIT(versions, INDI.supplements)
    parts: dict[tuple[str, int], set[int]] = {}
    for (source, period), codes in changes.items():
        canonical = set()
        for code in codes:
            pair = view.supplements.issuer_transition(code, period) if view.supplements else None
            canonical.add(pair[1] if pair else code)
        affected = _CORE if source in _RELATED else (source,)
        if source == 'cashflow' and period >= FREE_CASH_FLOW_START:
            affected = ('cashflow', 'indicator')
        for table in affected:
            if table in _CORE and (source == table or DB.DBPath('financial', table).path_exact(period).exists()):
                parts.setdefault((table, period), set()).update(canonical)
    errors: list[ScanError] = []
    issues: list[Issue] = []
    counts: Counter[str] = Counter()
    signatures = []
    rules = _rules()
    for (table, period), codes in sorted(parts.items()):
        try:
            identity = _identity(view, rules, table, period, day)
            # Include both tickers for every transfer. Keep all events and reviewed versions for
            # these issuers, while the full partition still participates in both integrity checks.
            raw_codes = set(codes)
            if view.supplements is not None:
                for code in codes:
                    pair = view.supplements.issuer_transition(code, period)
                    if pair:
                        raw_codes.update(pair[:2])
            scope = frozenset(raw_codes)
            scoped = FinancialPIT(view.versions.for_issuers(period, scope), view.supplements)
            with financial_pit_cache(issuers=scope):
                found, summary = audit_period(scoped, table, period, day, issuers=codes)
            if identity != _identity(view, rules, table, period, day):
                raise ValueError('Daily financial inputs changed during review')
            signatures.append([identity, sorted(codes)])
            issues.extend(found)
            counts.update(summary)
        except Exception as exc:
            errors.append({'table': table, 'period': period, 'error': f'{type(exc).__name__}: {exc}'})
    summary_line = (f"Daily PIT {day} | checked {len(signatures)}/{len(parts)} partitions, "
                    f"{counts['intervals']} intervals, {sum(i['blocking'] for i in issues)} replay blockers, "
                    f"{len(issues)} findings, {len(errors)} check errors")
    if not errors and not issues:
        Logger.info(summary_line)
        return None, True
    Logger.warning(f'{summary_line} | daily processing continues')
    for error in errors:
        Logger.warning(f"Daily PIT check failed {error['table']}/{error['period']} | {error['error']}")
    for issue in issues:
        Logger.warning(f"Daily PIT {issue['kind']} {issue['table']}/{issue['secid']:06}/{issue['period']} "
                       f"{issue['from']}–{issue['through']} | fields={','.join(issue['fields'])} "
                       f"candidates={len(issue['candidates'])}")
    report = Report(identity=sha256(_encode([day, versions.digest, signatures])).hexdigest(),
                    through=day, checked=len(signatures), partitions=len(parts), errors=errors,
                    issues=issues, counts=dict(counts))
    return gzip.compress(_encode(report), mtime=0), not errors


def queue_report(root: Path) -> None:
    """Retry an interrupted handoff before replacing a report, outside the isolated mount."""
    from src.ops.financial_pit_report import deliver_scan

    path = root / 'report.json'
    if not path.is_file():
        return
    digest = _digest(path)
    receipt = root / 'queued'
    if receipt.is_file() and receipt.read_text() == digest:
        return
    deliver_scan(root)
    atomic_bytes(receipt, digest.encode())
