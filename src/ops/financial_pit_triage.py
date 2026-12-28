"""Group archived PIT scan evidence on the review machine without choosing a filing."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
from datetime import date
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re

from src.data.loader import INDI
from src.data.loader.financial_versions import FinancialVersions, source_row_digest, vendor_exclusions
from src.ops.financial_pit_types import Issue, Report
from src.proj import DB, Logger, PATH
from src.shared.file_ops import atomic_bytes, atomic_json

__all__ = ['triage', 'main']

_GUIDANCE = {
    'vendor_cash_masked': '一般企业同版其他字段一致。保留原行，仅屏蔽有分歧的供应商自由现金流字段，核对自算输入。',
    '核定生效前': '该组候选已有较晚生效的整行选择。检查生效前的披露和上市限制，不能提前套用后版。',
    '供应商自由现金流': '仅供应商自由现金流不同。核对供应商定义、原始现金流明细及同版计算，不能按自算值直接选行。',
    '减值正负号': '核对原版合并利润表的减值列报方向和营业利润，不批量翻转符号。',
    '利润指标': '同一原行核对 EBIT、EBITDA、利息、减值和同版现金流折摊，差额相同仍可能多解。',
    '多代码': '对照证券换码记录、发行人和合并范围，核实是否同一主体及模板。',
    '零与空': '查原报区分明确零值、未披露与不适用，不批量填零。',
    'missing': '核对前后原始快照和撤回公告，缺行不能证明发行人撤回。',
    'withdrawn': '核对明确撤回证据和有效区间，检查后续合法更正。',
    'quarantined': '复核隔离原行摘要和前一可信版本，核查相同坏行重现及后版。',
    'evidence': '逐版比对补充依赖的候选集合、可用日和接替边界。',
    'invalid_date': '核实供应商日期、实际公开日及首次可见时间，禁止用期末日替代。',
    '其他': '查合并报表、附注及后续更正，核对各版生效前后和下游依赖。',
}


def _load(path: Path) -> tuple[Report, str]:
    raw = path.read_bytes()
    if path.suffix == '.gz':
        raw = gzip.decompress(raw)
    report: Report = json.loads(raw)
    if (type(report['through']) is not int or not re.fullmatch('[0-9a-f]{64}', report['identity'])
            or not isinstance(report['errors'], list)
            or not isinstance(report['issues'], list) or not 0 <= report['checked'] <= report['partitions']):
        raise ValueError(f'Invalid PIT scan report: {path}')
    date.fromisoformat(str(report['through']))
    for issue in report['issues']:
        if (issue['table'] not in ('income', 'balance', 'cashflow', 'indicator')
                or type(issue['secid']) is not int or type(issue['blocking']) is not bool
                or not all(type(day) is int for day in (issue['period'], issue['from'], issue['through']))
                or not issue['from'] <= issue['through'] <= report['through']
                or not re.fullmatch('[a-z_]+', issue['kind'])
                or not all(isinstance(items, list) and all(isinstance(s, str) for s in items)
                           for items in (issue['modes'], issue['fields'], issue['candidates']))
                or not isinstance(issue['rows'], list) or not all(isinstance(row, dict) for row in issue['rows'])):
            raise ValueError(f'Invalid PIT scan issue: {path}')
        for day in (issue['period'], issue['from'], issue['through']):
            date.fromisoformat(str(day))
    return report, sha256(raw).hexdigest()


def _categories(issue: Issue, reviews: Sequence[dict] = ()) -> list[str]:
    if issue['kind'] != 'conflict':
        return [issue['kind'] if issue['kind'] in _GUIDANCE else '其他']
    rows, fields = issue['rows'], set(issue['fields'])
    categories = []
    digests = set(issue['candidates'])
    for entry in reviews:
        if (entry.get('operation') == 'select' and entry.get('status') == 'confirmed'
                and entry['eligible_from'] > issue['through'] and entry['selected'] in digests
                and digests <= set(entry['candidates'].split('|'))
                and all(row.get('_vendor_day') == entry['vendor_date'] for row in rows)):
            categories.append('核定生效前')
            break
    if issue['table'] == 'cashflow' and fields == {'free_cashflow'}:
        categories.append('供应商自由现金流')
    if len({r['ts_code'] for r in rows if r.get('ts_code')}) > 1:
        categories.append('多代码')
    if fields == {'assets_impair_loss'} and len(rows) == 2:
        a, b = (r.get('assets_impair_loss') for r in rows)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a and a == -b:
            categories.append('减值正负号')
    if fields.intersection(('ebit', 'ebitda')):
        categories.append('利润指标')
    # The wire format omits nulls. A disputed field absent from one row is an explicit blank.
    if any({r.get(field) for r in rows} == {None, 0} for field in fields):
        categories.append('零与空')
    return categories or ['其他']


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _scope(issue: Issue) -> str:
    return f"{issue['table']}/{issue['secid']}/{issue['period']}/{issue['from']}/{issue['kind']}"


def _signature(issue: Issue, cutoff: int) -> str:
    # A later cutoff alone does not reopen unchanged evidence.
    return _json([issue['through'] if issue['through'] != cutoff else None, issue['blocking'],
                  sorted(issue['modes']), sorted(issue['fields']), sorted(issue['candidates']),
                  sorted(_json(r) for r in issue['rows']) if not issue['candidates'] else []])


def _source_rows(table: str, period: int, codes: set[int]) -> dict[int, set[str]]:
    raw = DB.load('financial', table, period, vendor_history=True, check_na_cols=False)
    result: dict[int, set[str]] = defaultdict(set)
    if not raw.empty:
        for row in raw.loc[raw.secid.isin(codes)].to_dict('records'):
            result[int(row['secid'])].add(source_row_digest(row))
    return result


def _local_evidence(issues: list[Issue], versions: FinancialVersions, errors: list[str]):
    table, period = issues[0]['table'], issues[0]['period']
    supplements = INDI.supplements
    aliases = {}
    for code in {issue['secid'] for issue in issues}:
        pair = supplements.issuer_transition(code, period) if supplements else None
        aliases[code] = set(pair[:2]) if pair else {code}
    try:
        local = _source_rows(table, period, set().union(*aliases.values()))
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f'{table}/{period}: {exc}')
        local = {}
    filings = versions.period(table, period).to_dict('records')
    exclusions = vendor_exclusions().get((table, period), {})
    for issue in issues:
        codes = aliases[issue['secid']]
        matches = {digest for code in codes for digest in local.get(code, set())}
        reviews = [{k: r[k] for k in ('vendor_date', 'eligible_from', 'operation', 'status', 'selected', 'candidates', 'evidence')}
                   for r in filings if r['secid'] in codes]
        for (issuer, day), digests in exclusions.items():
            if issuer in codes:
                reviews.append(dict(vendor_date=day, operation='exclude', digests=sorted(digests)))
        if supplements:
            for field in supplements.reviewed_fields(table, tuple(issue['fields'])):
                extra = supplements.field_rows(table, field, (period,))
                for row in extra.loc[extra.secid.isin(codes)].to_dict('records'):
                    reviews.append(dict(field=field, available_date=row['ann_date'], value=str(row[field])))
        # A failed review contains the supplement payload, whose digest is not a provider row.
        requested = set(issue['candidates'])
        if issue['kind'] == 'evidence':
            requested.update(digest for row in issue['rows'] for digest in str(row.get('candidates', '')).split('|'))
        yield issue, len(matches), sorted(matches.intersection(requested)), reviews


def triage(report: Path, *, previous: Path | None = None) -> Path:
    """Write local investigation queues. An absent case is never evidence of resolution."""
    prior: dict[str, set[str]] = defaultdict(set)
    previous_digest = ''
    if previous is not None:
        old, previous_digest = _load(previous)
        for issue in old['issues']:
            prior[_scope(issue)].add(_signature(issue, old['through']))
        del old
    current, digest = _load(report)
    versions = FinancialVersions(PATH.resource / 'default_data' / 'supplement' / 'financial' / 'versions.feather')
    output = PATH.rslt_custom / 'financial_pit_review' / 'pit_scan' / digest
    if previous_digest:
        output /= previous_digest
    parts: dict[tuple[str, int], list[Issue]] = defaultdict(list)
    for issue in current['issues']:
        parts[issue['table'], issue['period']].append(issue)
    batches: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    cases, summary = io.StringIO(), io.StringIO()
    writer = csv.writer(cases)
    writer.writerow(['表/证券/报告期/起日/类型', '截至日', '查询口径', '阻断', '增量', '批次', '复核线索',
                     '差异字段', '服务器候选摘要', '服务器差异值', '本机同报告期原行种数', '本机原行匹配摘要', '本机同报告期补充', '建议'])
    errors: list[str] = []
    seen = set()
    for _, issues in sorted(parts.items()):
        for issue, count, matches, reviews in _local_evidence(issues, versions, errors):
            key = _scope(issue)
            seen.add(key)
            delta = '首次' if previous is None else '新增'
            if key in prior:
                delta = '延续' if _signature(issue, current['through']) in prior[key] else '变化'
            categories = _categories(issue, reviews)
            bucket = batches[issue['table'], categories[0]]
            bucket[delta] += 1
            bucket['阻断'] += int(issue['blocking'])
            metadata = ['ts_code', 'ann_date', 'f_ann_date', '_vendor_day', 'available_date', 'report_type',
                        'comp_type', 'update_flag', '_vendor_digest', 'vendor_date', 'eligible_from', 'eligible_until',
                        'operation', 'status', 'selected', 'candidates']
            values = [{k: row[k] for k in metadata if k in row} | {k: row.get(k) for k in issue['fields']}
                      for row in issue['rows']]
            writer.writerow([key, issue['through'], _json(issue['modes']), int(issue['blocking']), delta,
                             categories[0], '|'.join(categories), _json(issue['fields']), _json(issue['candidates']),
                             _json(values), count, _json(matches), _json(reviews), ''.join(_GUIDANCE[c] for c in categories)])
    group_writer = csv.writer(summary)
    columns = ['阻断', '首次', '新增', '变化', '延续']
    group_writer.writerow(['表', '批次', *columns, '建议'])
    for (table, category), bucket in sorted(batches.items(), key=lambda kv: -kv[1]['阻断']):
        group_writer.writerow([table, category, *(bucket[c] for c in columns), _GUIDANCE[category]])
    atomic_bytes(output / 'cases.csv', cases.getvalue().encode('utf-8-sig'))
    atomic_bytes(output / 'batches.csv', summary.getvalue().encode('utf-8-sig'))
    atomic_json(output / 'summary.json', dict(
        identity=current['identity'], through=current['through'], sha256=digest, previous=previous_digest,
        versions=versions.digest, checked=current['checked'], partitions=current['partitions'],
        errors=current['errors'], local_errors=errors, cases=len(current['issues']),
        blocking=sum(issue['blocking'] for issue in current['issues']), not_seen=sorted(prior.keys() - seen),
        note='本机原行只提供比对线索，补充可能尚未生效。本次未列出仍需复核，所有项目均未经自动核销。',
    ))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, help='report.json or the archived financial-pit-report.json.gz')
    parser.add_argument('--previous', type=Path, help='Previous scan report for comparison')
    args = parser.parse_args()
    target = triage(args.report, previous=args.previous)
    Logger.stdout(f'PIT review batches and evidence: {target}', vb_level=0)


if __name__ == '__main__':
    main()
