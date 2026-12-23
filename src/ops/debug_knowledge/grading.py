"""Classify incident evidence independently of diagnostic maturity and change risk."""
from __future__ import annotations

from .pipeline import KnowledgeStore, objects

__all__ = ['STATES', 'check_decision', 'decision_state', 'make_decision', 'reliance']

STATES = ('pending', 'confirmed', 'accepted', 'rejected')
_Record = dict[str, object]


def decision_state(case: _Record) -> str:
    """Never infer a user decision from legacy maturity, status text or a Git commit."""
    return str(case.get('state', 'legacy'))


def check_decision(case: _Record) -> None:
    """Reject inconsistent summaries, missing evidence and stale positive decisions."""
    state = decision_state(case)
    if state == 'legacy' and 'decisions' not in case:
        return
    history = objects(case.get('decisions'))
    if not history or history != case.get('decisions') or state not in STATES:
        raise ValueError('Invalid decision history')
    rank = -1
    for entry in history:
        stage = str(entry.get('state'))
        if stage not in STATES or STATES.index(stage) < rank:
            raise ValueError('Invalid decision transition')
        rank = STATES.index(stage)
        _check_entry(entry, case.get('evidence'))
    if any(case.get(key) != history[-1].get(key) for key in _FIELDS):
        raise ValueError('Decision differs from current case')


_FIELDS = ('state', 'status', 'level', 'risk', 'cause', 'action', 'reason')
_REFS = ('confirmation', 'repair', 'verification', 'acceptance', 'counterevidence')


def _check_entry(entry: _Record, evidence: object) -> None:
    state, level = entry['state'], entry.get('level')
    if (level not in ('L0', 'L1', 'L2', 'L3', 'L4') or entry.get('risk') not in ('R0', 'R1', 'R2', 'R3')
            or not all(isinstance(entry.get(k), str) and str(entry[k]).strip() for k in _FIELDS[:-1])):
        raise ValueError('Missing decision details, maturity or risk')
    refs = [entry[k] for k in _REFS if k in entry]
    if (not isinstance(evidence, list)
            or any(not isinstance(v, str) or not v.strip() or v not in evidence for v in refs)
            or len(set(refs)) != len(refs)):
        raise ValueError('Expected distinct, indexed evidence references')
    if state == 'rejected':
        if not isinstance(entry.get('reason'), str) or not str(entry['reason']).strip() or 'counterevidence' not in entry:
            raise ValueError('A counterexample needs a reason and supporting evidence')
    elif entry.get('reason') or 'counterevidence' in entry:
        raise ValueError('Record a veto or regression as a counterexample')
    if state in ('confirmed', 'accepted'):
        if not str(entry.get('confirmation', '')).startswith('codex:'):
            raise ValueError('Missing project user confirmation')
        if level in ('L2', 'L3', 'L4') and not {'repair', 'verification'} <= entry.keys():
            raise ValueError('Separate fix and verification references required')
        if (state == 'accepted') != (level in ('L3', 'L4')):
            raise ValueError('Original task acceptance is required for L3 or above')
    elif 'confirmation' in entry:
        raise ValueError('Unconfirmed and rejected decisions cannot grant confirmation')
    if (state == 'accepted') != ('acceptance' in entry):
        raise ValueError('Record original task acceptance separately')


def make_decision(store: KnowledgeStore, case: _Record, *, state: str, confirmation: str,
                  excerpt: str, repair: str, verification: str, acceptance: str,
                  counterevidence: str, reason: str) -> _Record:
    """Check provenance only. The caller must first resolve user intent and scope."""
    if state not in STATES:
        raise ValueError('Unknown decision')
    if state in ('confirmed', 'accepted'):
        parts = confirmation.split(':', 2)
        if len(parts) != 3 or parts[0] != 'codex' or not excerpt.strip():
            raise ValueError('Missing user confirmation')
        threads, _ = store.history.discover()
        thread = next((t for t in threads if t.id == parts[1]), None)
        if thread is None or not any(
            excerpt in user for turn in store.history.turns(thread) if turn.id == parts[2] for user in turn.users
        ):
            raise ValueError('Confirmation not found in a project user message')
    elif excerpt:
        raise ValueError('Only verified confirmations take an excerpt')
    entry = {k: case.get(k) for k in _FIELDS}
    entry.update(state=state, reason=reason)
    for key, value in zip(_REFS, (confirmation, repair, verification, acceptance, counterevidence), strict=True):
        if value:
            entry[key] = value
    return entry


def reliance(case: _Record) -> str:
    """Return the permitted use, failing closed on malformed or old records."""
    if decision_state(case) == 'rejected':
        return 'avoid'
    try:
        check_decision(case)
    except ValueError:
        return 'diagnosis'
    if decision_state(case) in ('confirmed', 'accepted') and case.get('level') in ('L2', 'L3', 'L4'):
        return 'reference'
    return 'diagnosis'
