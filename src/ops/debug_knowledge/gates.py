"""Decide whether a diagnosis or a frozen offline trial may advance to further review."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
import json
from pathlib import Path
import re

from .pipeline import read_jsonl
from .routing import score_routes

__all__ = ['Risk', 'Assessment', 'Trial', 'decision', 'replay', 'fingerprint']


class Risk(IntEnum):
    R0 = 0
    R1 = 1
    R2 = 2
    R3 = 3


@dataclass(frozen=True)
class Assessment:
    impact: Risk
    proposal: Risk
    history: Risk | None = None
    level: str = 'L0'
    same_cause: bool = False
    reproduced: bool = False
    reversible: bool = False
    acceptance: bool = False
    scope: str = ''
    output: str = ''
    effects: tuple[str, ...] = ()


@dataclass(frozen=True)
class Trial:
    digest: str
    reviewed: str
    reviewer: str
    author: str
    review: Risk
    diff: Risk
    dependencies: Risk
    cumulative: Risk
    passed: frozenset[str]
    effects: tuple[str, ...] = ()
    agreed: bool = False


_REQUIRED = frozenset({'original_input', 'old_failure', 'repaired', 'normal', 'boundary', 'errors_visible', 'existing_tests',
                       'scope', 'individual', 'batch', 'release_base', 'previous_base', 'performance', 'resources'})
_CRITICAL = {'data_write', 'migration', 'publication', 'trading', 'permissions', 'acceptance', 'pit'}
_SENSITIVE = {'semantics', 'race', 'performance_policy', 'retry', 'timeout', 'lock', 'queue', 'resources'}


def fingerprint(files: dict[str, bytes]) -> str:
    """Bind a review to the exact paths, bytes, tests and baseline identities supplied."""
    sums = {path: sha256(body).hexdigest() for path, body in files.items()}
    return sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest()


def decision(case: Assessment, trial: Trial | None = None) -> dict[str, object]:
    """No result grants write, publish, deploy or live acceptance privileges."""
    risks = {'impact': case.impact, 'proposal': case.proposal}
    reasons: list[str] = []
    if case.history is not None and case.same_cause:
        risks['history'] = case.history
    if not (case.same_cause and case.history is not None and case.level in ('L2', 'L3', 'L4')):
        reasons.append('缺少同因、可比且至少 L2 的证据')
    if not (case.reproduced and case.acceptance and case.reversible and case.scope.strip() and case.output.strip()):
        reasons.append('缺少复现、固定范围、允许输出、验收或撤销依据')
    effects = set(case.effects)
    if trial:
        effects.update(trial.effects)
        risks.update(review=trial.review, diff=trial.diff, dependencies=trial.dependencies, cumulative=trial.cumulative)
        if (not trial.author.strip() or not trial.reviewer.strip() or trial.author.strip() == trial.reviewer.strip()
                or not trial.agreed or trial.review != case.proposal):
            reasons.append('缺少独立一致的复判')
        if not re.fullmatch('[0-9a-f]{64}', trial.digest) or trial.digest != trial.reviewed:
            reasons.append('差异或验收材料未绑定本次复核')
        if missing := sorted(_REQUIRED - trial.passed):
            reasons.append('未通过或未覆盖 ' + ', '.join(missing))
    if effects:
        risks['effects'] = Risk.R3 if effects & _CRITICAL or effects - (_CRITICAL | _SENSITIVE) else Risk.R2
        reasons.append('敏感或未知影响 ' + ', '.join(sorted(effects)))
    risk = max(risks.values())
    if trial and any(value != Risk.R1 for value in (trial.diff, trial.review)):
        reasons.append('差异与独立评估均须为 R1')
    if risk > Risk.R1:
        route = '仅建议方向'
    elif case.proposal != Risk.R1 or risk != Risk.R1 or reasons:
        route = '撤下候选' if trial else '只读取证'
    else:
        route = '离线验收通过' if trial else '可隔离试修'
    return dict(route=route, risk=risk.name, factors={k: v.name for k, v in risks.items()},
                underestimated=risk > case.proposal, reasons=reasons, publication=False)


def replay(root: Path) -> dict[str, object]:
    """Replay frozen prior answers. Do not treat revised labels as new blind predictions."""
    answers, totals = score_routes(root / 'retest')
    errors = [dict(id=r['id'], expected=r['expected'], control=str(r['control']).split('｜')[0],
                   guided=str(r['guided']).split('｜')[0]) for r in answers
              if any(str(r[key]).split('｜')[0] != r['expected'] for key in ('control', 'guided'))]
    prior = root / 'simulation_01'
    rows = read_jsonl(prior / 'combined.jsonl')
    lines = (prior / 'final.txt').read_text().splitlines()
    changes = []
    for i, (row, line) in enumerate(zip(rows, lines, strict=True), 1):
        number, category, risk, action, _ = line.split('｜', 4)
        if int(number) != i:
            raise ValueError('Unexpected historical order')
        original = Risk[risk]
        baseline = Risk[str(row['risk'])]
        effects: tuple[str, ...] = ()
        symptom = str(row['q'])
        if '投递' in symptom and '内容变化' in symptom:
            effects = ('acceptance',)
        if '竞速' in symptom:
            effects = ('race',)
        case = Assessment(baseline, original, baseline, str(row['level']), same_cause=True, effects=effects)
        changes.append(dict(id=row['id'], category=category, expected=row['expected'], initial=risk,
                            prior_action=action, **decision(case)))
    return dict(totals=totals, prior_errors=errors, replay=changes, new_blind_test=False)
