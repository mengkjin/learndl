"""Record replay evidence and classify PIT conflicts before warning deduplication."""
from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import sqlite3
from time import monotonic

import numpy as np
import pandas as pd

from src.proj import Logger

from .financial_journal import ConflictJournal, journal_path

__all__ = ['replay_conflict_archive', 'record_review', 'issuer_additions']

# These two snapshots differ only in the 33 dated indicator values of 920469.
# Keep the actual identity in every event. Never generalize this to other input changes.
_BEFORE_ISSUER = 'd49191ba72873ed737cb44e81b45c88fa12801879ce0e23cfb44acb0ee5e4d3a'
_AFTER_ISSUER = '5440da99bb4019392a5a6afc9514f945fedaa5867c828f6ca3f46beaebff7e77'


def issuer_additions(inputs: dict[str, str]) -> dict[str, int]:
    """Require exactly the reviewed extension of the active v3 supplement fingerprint."""
    fields = {'bps', 'diluted2_eps', 'invest_capital', 'roic', 'tangible_asset'}
    issuer = {key: int(parts[4]) for key in inputs if len(parts := key.split('/')) == 5
              and parts[0] == 'indicator' and parts[1] in fields and parts[2] == '920469'}
    before = {k: v for k, v in inputs.items() if k not in issuer}
    if (len(issuer) != 33 or sha256(json.dumps(before, sort_keys=True).encode()).hexdigest() != _BEFORE_ISSUER
            or sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest() != _AFTER_ISSUER):
        raise RuntimeError('Unexpected supplemental changes in the active financial replay')
    return issuer


@dataclass(frozen=True)
class _Reviewed:
    inputs: str
    candidates: frozenset[float | None]
    boundaries: dict[int, bool]
    expected: set[int]
    verified: bool

    @classmethod
    def from_event(cls, event: dict) -> _Reviewed:
        entry = event.get('entry', {})
        receipt = event['receipt']
        identity = event['identity']
        candidates = frozenset(None if v == 'null' else float(v)
                               for v in entry.get('candidates', '').split('|') if v)
        boundaries = {int(d): point.get('blocked') is True for d, point in receipt.get('pit', {}).items()}
        prior = {int(d) for d in entry.get('blocked_days', '').split('|') if d}
        expected = prior.intersection(receipt.get('blocked_days', []))
        verified = identity.get('dirty') is False and receipt.get('candidate_check') == 'same'
        return cls(identity.get('inputs', ''), candidates, boundaries, expected, verified)

    def classify(self, values: tuple[str, ...], asof: int, inputs: str) -> str:
        if not inputs or self.inputs != inputs or not self.candidates:
            return 'unverified'
        if self.candidates != {None if v == 'null' else float(v) for v in values}:
            return 'changed'
        boundary = max((d for d in self.boundaries if d <= asof), default=0)
        if not boundary or not self.verified:
            return 'unverified'
        if not self.boundaries[boundary] or boundary not in self.expected:
            return 'reopened'
        return 'known'


def _reviewed_before_listing(key: str, values: tuple[str, ...], day: int, asof: int, rows: pd.DataFrame) -> bool:
    """Keep an exact, reviewed income pair blocked before its issuer enters the universe."""
    from src.data.loader import DATAVENDOR
    from src.data.loader.financial_versions import active_financial_versions

    if not (0 < asof <= day and len(rows) == len(set(values)) == 2 and '_vendor_digest' in rows):
        return False
    versions = active_financial_versions()
    if versions is None or set(rows['_vendor_digest'].dropna()) != set(values):
        return False
    _, _, code, end, vendor = key.split('/')
    issuer = int(code)
    entries = versions.period('income', int(end))
    if entries.empty:
        return False
    approved = entries.loc[entries.secid.eq(issuer) & entries.vendor_date.eq(int(vendor))
                           & entries.operation.eq('select') & entries.status.eq('confirmed')]
    if len(approved) != 1:
        return False
    entry = approved.iloc[0]
    if (day >= entry.eligible_from or entry.selected not in values
            or not set(values) <= set(entry.candidates.split('|'))):
        return False
    stocks = DATAVENDOR.all_stocks
    listed = stocks.loc[stocks.secid.eq(issuer), 'list_dt']
    return (len(listed) == 1 and pd.notna(listed.iloc[0]) and int(listed.iloc[0]) == entry.eligible_from
            and issuer not in DATAVENDOR.secid(day))


class _Recorder:
    """Classify replay hits against the review prefix and retain every observation."""

    def __init__(self, journal: ConflictJournal, identity: dict):
        self.journal = journal
        self.identity = identity
        self.reviewed: dict[str, _Reviewed] | None = None
        self.known_keys: set[str] = set()
        self.known_hits = 0
        self.summary_at = monotonic() + 300

    def _classify(self, key: str, values: tuple[str, ...], asof: int) -> str:
        # The disclosure review finishes before factor work starts. Read only that prefix,
        # including on resume, never infer approval from previous factor failures.
        if self.reviewed is None:
            self.reviewed = {event['key']: _Reviewed.from_event(event) for event in self.journal.review_prefix()}
        reviewed = self.reviewed.get(key)
        if reviewed is None:
            return 'new'
        inputs = self.identity.get('inputs', '') if self.identity.get('dirty') is False else ''
        if (inputs == _AFTER_ISSUER and reviewed.inputs == _BEFORE_ISSUER
                and key.split('/')[2] not in ('832469', '920469')):
            inputs = reviewed.inputs
        return reviewed.classify(values, asof, inputs)

    def flush_summary(self) -> None:
        if self.known_hits:
            Logger.info(f'Known PIT observations | keys={len(self.known_keys)} hits={self.known_hits} '
                        '| unchanged blocks retained in conflicts.sqlite, pending review', vb_level=0)
            self.known_hits = 0
            self.known_keys.clear()
            self.summary_at = monotonic() + 300

    def conflict(self, key: str, values: tuple[str, ...], factor: str, day: int | np.integer,
                 asof: int | np.integer, rows: pd.DataFrame) -> str | None:
        prelisting = False
        try:
            reason = self._classify(key, values, int(asof)) if day and factor else None
            if factor and key.startswith('income/_whole_row/') and self.identity.get('dirty') is False:
                prelisting = _reviewed_before_listing(key, values, int(day), int(asof), rows)
            if reason == 'known' and key.startswith(('income/ebit/', 'income/ebitda/')):
                from src.data.loader import DATAVENDOR
                from src.data.loader.financial_earnings import earnings_review

                review = earnings_review()
                start = review.effective.get(key)
                if start is not None and asof >= start:
                    reason = 'reopened'
                elif start is not None and 0 < asof <= day < start and self.identity.get('earnings') == review.digest:
                    _, _, stock, period, available = key.split('/')
                    decision = review.decisions[int(stock), int(period), int(available)]
                    # Only suppress in an actual pre-IPO factor calculation. An earlier
                    # observation of a later rank, changed source or audit remains visible.
                    if (len(rows) != 2 or '_profit_row' not in rows
                            or set(rows['_profit_row']) != {decision.chosen, decision.alternate}):
                        reason = 'unverified'
                    elif int(stock) not in DATAVENDOR.secid(int(day)):
                        prelisting = True
        finally:
            self.journal.append('blocked', key, self.identity, dict(
                candidates=values, factor=factor, factor_day=int(day), asof=int(asof), prelisting=prelisting,
                rows=json.loads(rows.to_json(orient='records', double_precision=15)),
            ))
        from src.ops.financial_version_replay import check_pit_conflict

        if not (prelisting and key.startswith('income/_whole_row/')):
            check_pit_conflict(key, values, factor, int(asof))
        if prelisting:
            return 'known'
        if reason == 'known':
            self.known_keys.add(key)
            self.known_hits += 1
            if monotonic() >= self.summary_at:
                self.flush_summary()
        return reason


_ACTIVE: ContextVar[_Recorder | None] = ContextVar('financial_replay_archive', default=None)


def record_review(key: str, entry: dict, receipt: dict) -> None:
    """Mirror the frozen identity and every observed boundary, including later-only losses."""
    if (recorder := _ACTIVE.get()) is not None:
        recorder.journal.append('review', key, recorder.identity, dict(entry=entry, receipt=receipt))


@contextmanager
def replay_conflict_archive():
    """Keep the durable producer separate from the network and the ordinary PIT log."""
    from src.data.loader.financial_data import financial_conflict_recorder
    from src.ops.factor_replay_worker import replay_identity
    path = journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        recorder = _Recorder(ConflictJournal(db), asdict(replay_identity('financial')))
        token = _ACTIVE.set(recorder)
        try:
            with financial_conflict_recorder(recorder.conflict):
                yield
        finally:
            _ACTIVE.reset(token)
            recorder.flush_summary()
