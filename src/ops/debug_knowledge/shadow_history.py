"""Summarize related evidence and retain original judgments within one observation window."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .gates import fingerprint
from .pipeline import read_jsonl

__all__ = ['freeze', 'rollup']

_HINTS = ('similar', 'leads', 'avoid')
_BATCH = re.compile(r'\d{8}T\d{12}Z')


def _subject(group: dict, run: str) -> tuple[str, ...]:
    """A shared symptom is a display key only. Keep identities and receipts on each group."""
    title, scope = group['title'], group['scope']
    task = group['task']
    if title in ('交易组合缺产物', '卖方信号陈旧') and task in ('daily_update', 'daily_update_force'):
        task = 'daily_update'
    elif title in ('财务 PIT 待取证', '财务补充需复核', '财务供应商日期异常',
                   '财务供应商撤行待核', '财务供应商候选变化'):
        task = 'financial_pit'
    elif title == '财务回放缺证券':
        task = 'financial_replay'
    elif title == '公告分区未齐':
        # A generic failure without dated partitions cannot identify the same incident.
        receipt = group['receipts'].get(run, '')
        if re.fullmatch(r'[a-z]+/\d{8}=\w+(?:, [a-z]+/\d{8}=\w+)*', receipt):
            scope = '|'.join(sorted(part.split('=')[0] for part in receipt.split(', ')))
            if task in ('daily_update', 'daily_update_force'):
                task = 'daily_update'
        else:
            scope = run
    elif title not in ('持仓发布等待', '复权价重复证券'):
        task = group['id']
    return group['host'], task, title, scope


def rollup(groups: list[dict]) -> list[dict]:
    """Link retries, independent task launches and mail without counting mail as execution."""
    items: dict[tuple[str, ...], dict] = {}
    for group in groups:
        for run in group['attempts']:
            key = _subject(group, run)
            item = items.setdefault(key, dict(host=key[0], task=key[1], title=key[2], scope=key[3],
                                              groups=[], sources={}, roles={}, risk=group['risk']))
            if group.get('report_section'):
                item['report_section'] = group['report_section']
            if group['id'] not in item['groups']:
                item['groups'].append(group['id'])
            item['risk'] = max(item['risk'], group['risk'])
            item['sources'][run] = group['source']
            item['roles'][run] = group['roles'][run]
    for item in items.values():
        item['counts'] = dict(Counter(item['sources'].values()))
        item['stops'] = sum(role == '终止异常' for role in item['roles'].values())
    return list(items.values())


def _key(group: dict) -> tuple[str, str]:
    """Link legacy unclassified replay errors to their partition, never to a different run."""
    scope = group['scope']
    if group['title'] == '未归类失败':
        if match := re.search(r'(\w+/\d{8}) original partition also lacks listed securities', scope):
            return '财务回放缺证券', match[1] + '|original partition also lacks listed securities'
    return group['title'], scope


def _history(folder: Path, start: str, name: str) -> tuple[list[dict], list[dict], set[str]]:
    first: list[dict] = []
    previous: list[dict] = []
    seen: set[str] = set()
    for batch in sorted(folder.glob('*Z')):
        if not _BATCH.fullmatch(batch.name) or batch.name >= name or not (batch / 'summary.json').is_file():
            continue
        summary = json.loads((batch / 'summary.json').read_text(encoding='utf-8'))
        if summary['start'] != start:
            continue
        rows = read_jsonl(batch / 'runs.jsonl')
        previous = read_jsonl(batch / 'groups.jsonl')
        if len(rows) != sum(summary['sources'].values()) or len(previous) != summary['human']['total']:
            raise ValueError(f'Incomplete observation history: {batch.name}')
        first.extend(_initial(previous, seen, batch.name, summary.get('knowledge')))
        seen.update(str(row['id']) for row in rows)
    return first, previous, seen


def _initial(groups: list[dict], seen: set[str], batch: str, knowledge: str | None) -> list[dict]:
    records = []
    for group in groups:
        attempts = [run for run in group['attempts'] if run not in seen]
        if attempts:
            # Older snapshots predate the separate diagnostic and rejected-case lists.
            records.append(dict(batch=batch, knowledge=knowledge, attempts=attempts,
                                **{k: group[k] for k in ('revision', 'id', 'title', 'scope', 'risk', 'route')},
                                **{k: group.get(k) for k in _HINTS}))
    return records


def freeze(batch: Path, start: str, groups: list[dict], runs: dict[str, dict],
           cases: Path) -> tuple[list[dict], dict]:
    """Separate the latest advice from the first evidence and decision for each launch."""
    first, previous, seen = _history(batch.parent, start, batch.name)
    knowledge = sha256(cases.read_bytes()).hexdigest() if cases.is_file() else None
    prior = {g['id']: g for g in previous}
    changes = Counter(new_runs=len(runs.keys() - seen), hints_only=0, revised=0, added=0,
                      absent=len(prior.keys() - {g['id'] for g in groups}))
    for group in groups:
        # Hints and later successes provide context, never evidence for the original judgment.
        core = {k: v for k, v in group.items() if k not in (*_HINTS, 'later_success')}
        core['attempts'] = sorted(group['attempts'])
        group['revision'] = fingerprint({i: json.dumps(runs[i], sort_keys=True).encode() for i in group['attempts']}
                                        | {'group': json.dumps(core, sort_keys=True).encode()})
        old = prior.get(group['id'])
        if old is None:
            changes['added'] += 1
        elif old['revision'] != group['revision']:
            changes['revised'] += 1
        elif any(old.get(k) != group[k] for k in _HINTS):
            changes['hints_only'] += 1
    first.extend(_initial(groups, seen, batch.name, knowledge))
    index = {(run, *_key(g)): g['revision'] for g in first for run in g['attempts']}
    counts = Counter((run, g['scope'].split('|')[0]) for g in groups if g['title'] == '财务回放缺证券'
                     for run in g['attempts'])
    for group in groups:
        title, scope = _key(group)
        partition = scope.split('|')[0]
        links = {}
        for run in group['attempts']:
            revision = index.get((run, title, scope))
            if not revision and title == '财务回放缺证券' and counts[run, partition] == 1:
                revision = index.get((run, title, partition + '|未知'))
            links[run] = revision
        group['first_revisions'] = links
    return first, dict(knowledge=knowledge, changes=dict(changes), first_count=len(first))
