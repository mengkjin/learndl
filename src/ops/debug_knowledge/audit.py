"""Inspect a local trial packet without loading the proposed Python or running its tests."""
from __future__ import annotations

import json
from pathlib import Path
import re

from .gates import Assessment, Risk, Trial, decision
from .grading import reliance
from .pipeline import read_jsonl
from .scope import Scope, inspect_candidate

__all__ = ['audit']


def _load(path: Path) -> dict:
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError(f'Invalid {path.name}')
    return doc


def _snapshot(directory: Path) -> dict[str, bytes]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Missing local trial snapshot')
    files = {}
    for path in directory.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('Only ordinary files in a trial packet')
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path.read_bytes()
    if not files:
        raise ValueError('Empty trial snapshot')
    return files


def _risk(value: str) -> Risk:
    if value not in Risk.__members__:
        raise ValueError('Unknown risk')
    return Risk[value]


def audit(root: Path, name: str) -> dict[str, object]:
    """A packet is evidence for manual inspection. A matching ID is not a signature."""
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', name):
        raise ValueError('Invalid packet name')
    directory = root / 'phase2' / 'trials' / name
    if not directory.resolve().is_relative_to(root.resolve()) or directory.is_symlink():
        raise ValueError('Trial must be machine-local')
    plan = _load(directory / 'assessment.json')
    matches = [r for r in read_jsonl(root / 'cases.jsonl') if r['id'] == plan['case']]
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous precedent')
    precedent = matches[0]
    if reliance(precedent) != 'reference':
        return dict(packet=name, case=plan['case'], route='撤下候选', publication=False,
                    reasons=['缺少已确认、已验证且未失效的修复依据'])
    scope = Scope(plan['path'], plan['owner'], plan['method'], frozenset(plan['allowed_calls']), tuple(plan['outputs']))
    case = Assessment(_risk(plan['impact']), _risk(plan['proposal']), _risk(str(precedent['risk'])),
                      str(precedent['level']), plan['same_cause'] is True, plan['reproduced'] is True,
                      plan['reversible'] is True, plan['acceptance'] is True, f'{scope.owner}.{scope.method}',
                      plan['allowed_output'], tuple(plan['effects']))
    before = _snapshot(directory / 'before')
    after = _snapshot(directory / 'after')
    evidence = _snapshot(directory / 'evidence')
    # Include the exact frozen contract and raw receipts in both sides, outside the editable paths.
    frozen = {'/evidence/' + k: v for k, v in evidence.items()}
    frozen['/assessment'] = json.dumps(plan, sort_keys=True).encode()
    frozen['/precedent'] = json.dumps(precedent, sort_keys=True).encode()
    digest, effects = inspect_candidate(before | frozen, after | frozen, scope)
    initial = decision(case)
    result: dict[str, object] = dict(packet=name, case=plan['case'], digest=digest, initial=initial,
                                     scope_flags=effects, publication=False)
    review = directory / 'review.json'
    if not review.is_file():
        return dict(result, route='等待独立复核' if initial['route'] == '可隔离试修' and not effects else '撤下候选')
    verdict = _load(review)
    passed = frozenset(key for key, filename in verdict['passed'].items() if evidence.get(filename))
    trial = Trial(digest, verdict['digest'], verdict['reviewer'], plan['author'], _risk(verdict['risk']),
                  _risk(verdict['diff']), _risk(verdict['dependencies']), _risk(verdict['cumulative']),
                  passed, (*effects, *verdict['effects']), verdict['agreed'] is True)
    return result | decision(case, trial)
