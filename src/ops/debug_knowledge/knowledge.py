"""Search and validate the machine-local troubleshooting knowledge base."""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
from math import log
from pathlib import Path
import re
from typing import cast

from .grading import check_decision, decision_state, make_decision, reliance
from .pipeline import KnowledgeStore, candidate_revision, objects, read_jsonl, write_jsonl

__all__ = ['archive_case', 'archive_confirmed', 'search_cases', 'search_pit', 'validate']

_TERM = re.compile(r'[a-z0-9_]+(?:[.-][a-z0-9_]+)*|[\u3400-\u9fff]+')
_HAN = re.compile(r'[\u3400-\u9fff]')
_CASE_FIELDS = ('id', 'title', 'category', 'cause', 'action', 'status', 'date', 'domain')
_WEIGHTS = {
    'title': 5, 'symptoms': 4, 'keywords': 4, 'category': 2, 'cause': 2,
    'action': 1, 'domain': 1, 'reason': 4, 'checks': 2,
}
_GENERIC_HINTS = frozenset({'财务', '完成', '分区', '输入', '证券', '冲突', '数据', '重复', '失败', '缺失', '发布', '错误'})
_PIT_WEIGHTS = {'company': 5, 'period': 5, 'field': 4, 'choice': 3, 'evidence': 2, 'gap': 1}


def _terms(text: str) -> list[str]:
    result: list[str] = []
    for token in _TERM.findall(text.casefold()):
        if _HAN.match(token):
            result.extend(token[start:start + 2] for start in range(len(token) - 1))
            if len(token) == 1:
                result.append(token)
        else:
            result.append(token)
            result.extend(part for part in re.split(r'[_.-]+', token) if part != token and len(part) > 1)
    return result


def _record_terms(record: dict[str, object], weights: dict[str, int]) -> Counter[str]:
    frequencies: Counter[str] = Counter()
    for field, weight in weights.items():
        value = record.get(field, '')
        terms = set(_terms(str(value)))
        frequencies.update({term: weight for term in terms})
    return frequencies


def _search(
    records: list[dict[str, object]], query: str, limit: int, weights: dict[str, int],
) -> list[dict[str, object]]:
    if limit < 1:
        raise ValueError('Search limit must be positive')
    query_terms = set(_terms(query))
    if not query_terms:
        return []
    frequencies = [_record_terms(record, weights) for record in records]
    document_count = Counter(term for terms in frequencies for term in query_terms & terms.keys())
    scores = [
        sum(log(1 + (len(records) - document_count[term] + 0.5) / (document_count[term] + 0.5))
            * (1 + log(terms[term])) for term in sorted(query_terms & terms.keys()))
        for terms in frequencies
    ]
    ranked = sorted(
        zip(scores, records, strict=True),
        key=lambda item: (-item[0], str(item[1].get('id', ''))),
    )
    return [case for score, case in ranked[:limit] if score > 0]


def search_cases(
    path: Path, query: str, *, limit: int = 5, category: str = '', domain: str = '',
    state: str = '', use: str = '', topic: str = '',
) -> list[dict[str, object]]:
    """Rank manually recorded cases without reading conversation excerpts."""
    cases: list[dict[str, object]] = []
    terms = set(_terms(topic))
    anchors = (terms - _GENERIC_HINTS) or terms
    for case in read_jsonl(path):
        if category and str(case.get('category', '')).casefold() != category.casefold():
            continue
        if domain and str(case.get('domain', '')).casefold() != domain.casefold():
            continue
        allowed = reliance(case)
        if (state and decision_state(case) != state) or (use and allowed != use):
            continue
        # Automatic hints need topical overlap outside generic causes and checks.
        if anchors and str(case.get('id', '')).casefold() != topic.casefold():
            fields = ('title', 'domain', 'keywords', 'symptoms')
            if anchors.isdisjoint(_terms(' '.join(str(case.get(k, '')) for k in fields))):
                continue
        cases.append({**case, 'state': decision_state(case), 'use': allowed})
    normalized = query.strip().casefold()
    exact = [case for case in cases if str(case.get('id', '')).casefold() == normalized]
    if exact or re.fullmatch(r'(?:ld|ex)-\d+', normalized):
        if limit < 1:
            raise ValueError('Search limit must be positive')
        return exact[:limit]
    return _search(cases, query, limit, _WEIGHTS)


def search_pit(path: Path, query: str, *, limit: int = 5) -> list[dict[str, object]]:
    """Rank the local financial evidence register by company, period, field or evidence."""
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as stream:
        value: object = json.load(stream)
    if isinstance(value, dict):
        value = next((value[name] for name in ('items', 'records', 'reviews', 'entries') if name in value), [])
    return _search(objects(value), query, limit, _PIT_WEIGHTS)


def _iso_date(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_cases(cases: list[dict[str, object]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for number, case in enumerate(cases, 1):
        loc = f'cases.jsonl line {number}'
        try:
            check_decision(case)
        except ValueError as error:
            errors.append(f'{loc}: {error}')
        for field in _CASE_FIELDS:
            if not _nonempty(case.get(field)):
                errors.append(f'{loc}: missing {field}')
        evidence = case.get('evidence')
        if not isinstance(evidence, list) or not evidence or not all(_nonempty(item) for item in evidence):
            errors.append(f'{loc}: evidence requires at least one nonempty reference')
        key = case.get('id')
        if isinstance(key, str):
            if key in seen:
                errors.append(f'{loc}: duplicate case ID')
            seen.add(key)
        if not _iso_date(case.get('date')):
            errors.append(f'{loc}: expected an ISO date (YYYY-MM-DD)')
    return errors


def archive_confirmed(store: KnowledgeStore, case: dict[str, object], *, confirmation: str,
                      excerpt: str, repair: str, verification: str, acceptance: str = '') -> bool:
    """Archive a verified repair. Higher maturity needs a separate original task receipt."""
    if case.get('level') not in ('L2', 'L3', 'L4'):
        raise ValueError('Expected a verified repair')
    return archive_case(store, case, state='accepted' if acceptance else 'confirmed', confirmation=confirmation,
                        excerpt=excerpt, repair=repair, verification=verification, acceptance=acceptance)


def archive_case(store: KnowledgeStore, case: dict[str, object], *, state: str,
                 confirmation: str = '', excerpt: str = '', repair: str = '', verification: str = '',
                 acceptance: str = '', reason: str = '', counterevidence: str = '') -> bool:
    """Record a reviewed real incident or advance one solution without erasing its history."""
    if not isinstance(case.get('image'), bool):
        raise ValueError('Missing image flag')
    if state in ('pending', 'rejected') and not _references(case):
        raise ValueError('Missing original incident evidence')
    entry = make_decision(store, case, state=state, confirmation=confirmation, excerpt=excerpt,
                          repair=repair, verification=verification, acceptance=acceptance,
                          counterevidence=counterevidence, reason=reason)
    path = store.root / 'cases.jsonl'
    with store.writing():
        cases = read_jsonl(path)
        errors = _validate_cases(cases)
        if errors:
            raise ValueError(errors[0])
        prior = next((r for r in cases if r['id'] == case.get('id')), None)
        if prior is not None and (prior['title'], prior['date']) != (case.get('title'), case.get('date')):
            raise ValueError('Case ID conflict. Preserve the original title and date')
        if prior is None and any(r['title'] == case.get('title') for r in cases):
            raise ValueError('Duplicate case title. Check the existing case first')
        original = prior or {}
        refs = [*_references(original), *_references(case)]
        refs.extend(ref for ref in (confirmation, repair, verification, acceptance, counterevidence) if ref)
        history = objects(original.get('decisions'))
        if history and entry in history[:-1] and entry != history[-1]:
            return False
        if not history or entry != history[-1]:
            history.append(entry)
        # Only copy case fields. In particular, never accept incoming decision history or quoted text.
        fields = (*_CASE_FIELDS, 'level', 'risk', 'image', 'keywords', 'symptoms', 'checks', 'related')
        updated = {**original, **{k: case[k] for k in fields if k in case}, 'decisions': history,
                   'state': state, 'reason': reason, 'evidence': list(dict.fromkeys(refs))}
        if original and 'decisions' not in original:
            updated['prior_review'] = {k: original[k] for k in fields if k in original}
        errors = _validate_cases([updated])
        if errors:
            raise ValueError(errors[0])
        if prior == updated:
            return False
        if prior is None:
            cases.append(updated)
        else:
            prior.update(updated)
        write_jsonl(path, cases)
        return True


def _references(row: dict[str, object]) -> list[str]:
    refs = row.get('evidence', [])
    if not isinstance(refs, list):
        raise ValueError('Expected a list of evidence references')
    items = cast(list[object], refs)
    if any(not _nonempty(ref) for ref in items):
        raise ValueError('Invalid evidence reference')
    return cast(list[str], items)


def validate(store: KnowledgeStore) -> dict[str, object]:
    """Check basic schema, source references and index/excerpt consistency."""
    with store.writing():
        cases_path = store.root / 'cases.jsonl'
        candidates_path = store.root / 'candidates.jsonl'
        index_path = store.root / 'index.jsonl'
        errors = [
            f'Missing {path.name}' for path in (cases_path, candidates_path, index_path) if not path.is_file()
        ]
        cases = read_jsonl(cases_path)
        candidates = read_jsonl(candidates_path)
        index = read_jsonl(index_path)
        errors.extend(_validate_cases(cases))
        indexed: dict[str, dict[str, object]] = {}
        for number, row in enumerate(index, 1):
            key = row.get('id')
            valid_key = isinstance(key, str) and re.fullmatch(r'[0-9a-f]{16}', key) is not None
            if not valid_key or not isinstance(key, str):
                errors.append(f'index.jsonl line {number}: invalid round ID')
                continue
            if key in indexed:
                errors.append(f'index.jsonl line {number}: duplicate round ID')
            indexed[key] = row
            if set(row) != {'id', 'date', 'source', 'image', 'reason'}:
                errors.append(f'index.jsonl line {number}: unexpected index fields')
            if not _iso_date(row.get('date')) or not str(row.get('source', '')).startswith('codex:'):
                errors.append(f'index.jsonl line {number}: invalid date or local source reference')
        seen: set[str] = set()
        for number, row in enumerate(candidates, 1):
            loc = f'candidates.jsonl line {number}'
            key = str(row.get('id', ''))
            entry = indexed.get(key, {})
            if key in seen or entry.get('reason') != 'candidate':
                errors.append(f'{loc}: duplicate or missing candidate index entry')
            seen.add(key)
            if any(row.get(field) != entry.get(field) for field in ('source', 'date', 'image')):
                errors.append(f'{loc}: source metadata differs from index')
            if row.get('category') not in ('business', 'operations'):
                errors.append(f'{loc}: invalid category')
            if not isinstance(row.get('score'), int) or not isinstance(row.get('signal'), list):
                errors.append(f'{loc}: invalid screening signals')
            for field, limit in (('user', 480), ('answer', 480), ('first', 180)):
                value = row.get(field)
                if not isinstance(value, str) or len(value) > limit:
                    errors.append(f'{loc}: invalid {field} excerpt')
        if {key for key, row in indexed.items() if row.get('reason') == 'candidate'} != seen:
            errors.append('Candidate IDs differ from screened index')
        current = {str(r['id']): candidate_revision(r) for r in candidates}
        case_ids = {r.get('id') for r in cases}
        reviewed: set[str] = set()
        decisions: Counter[str] = Counter()
        for row in read_jsonl(store.root / 'triage.jsonl'):
            key = str(row.get('id'))
            if key not in current or row.get('revision') != current[key]:
                continue
            decision = str(row.get('decision'))
            if key in reviewed or decision not in ('matched', 'exclude', 'pending'):
                errors.append(f'Invalid or duplicate review for {key}')
            reviewed.add(key)
            decisions[decision] += 1
            if decision == 'matched':
                links = row.get('case_ids', [row.get('case_id')])
                if (not isinstance(links, list) or not links or links[0] != row.get('case_id')
                        or any(not isinstance(k, str) or k not in case_ids for k in links)):
                    errors.append(f'Invalid case link for {key}')
        return {
            'states': dict(Counter(decision_state(r) for r in cases)),
            'use': dict(Counter(reliance(r) for r in cases)),
            'follow_up': [r.get('id') for r in cases if decision_state(r) in ('pending', 'confirmed')],
            'cases': len(cases), 'candidates': len(candidates), 'rounds': len(index), 'errors': errors,
            'matched': decisions['matched'], 'excluded': decisions['exclude'], 'pending': decisions['pending'],
            'unreviewed': len(current.keys() - reviewed),
        }
