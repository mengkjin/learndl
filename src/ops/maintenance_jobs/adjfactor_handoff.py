"""Opt-in handoff of reviewed quote deltas between v4 values and dependent stages."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.data.util.prices.supplement import AdjfactorBook
from src.data.util.residual_labels import ResidualPolicy
from src.ops.nightly_factor_repair import Repair

__all__ = ['AdjfactorStep', 'after_values']


@dataclass(frozen=True)
class AdjfactorStep:
    """Provided only by an explicitly admitted isolated run, never by daily updates."""

    supplement_digest: str
    plan_digest: str
    # The isolated consumer must finish (or resume) its own deduplicated
    # work and validate publications before acknowledging these deltas.
    consume: Callable[[Repair, int, dict[int, tuple[int, ...]]], bool]
    # Only an explicitly dated restatement may use evidence reviewed after the sample.
    review_asof: int | None = None
    original: Callable[[int], pd.DataFrame] | None = None
    reviewed_delta: dict[str, list[int]] | None = None
    residual_policy: ResidualPolicy = ResidualPolicy.LEGACY


def after_values(step: AdjfactorStep | None, through: int, ledger_for, run_stage) -> bool:
    """Do not retrofit an already advanced generation, or reuse a different input scope."""
    if step is None:
        return True
    if not step.plan_digest:
        raise ValueError('Missing frozen adjfactor plan')
    book = AdjfactorBook()
    if book.digest != step.supplement_digest:
        raise ValueError('Adjfactor supplement differs from the admitted snapshot')
    ledger = ledger_for('adjfactor')
    asof = through if step.review_asof is None else step.review_asof
    if asof < through:
        raise ValueError('Review cannot precede the last sample date')
    scope = dict(through=through, review_asof=asof, supplement=book.digest, plan=step.plan_digest)
    existing = ledger.read('scope', 'inputs')
    if existing is not None and existing != scope:
        raise ValueError('Changed adjfactor scope in a frozen replay')
    if not ledger_for('values').read('complete', 'values'):
        raise ValueError('Financial values have not completed')
    if ledger.read('complete', 'adjfactor'):
        if existing != scope:
            raise ValueError('Missing adjfactor scope')
        return True
    components = ledger_for('components')
    if (components.read('complete', 'components')
            or any(components.receipts(kind) for kind in ('writes', 'values', 'universe_errors'))):
        raise ValueError('Cannot insert adjfactor after downstream work has started')

    def prepare(progress: Repair) -> bool:
        if existing is None:
            progress.mark('scope', 'inputs', scope)
        changed: dict[int, tuple[int, ...]] = {}
        days = book.dates(asof=asof) if step.reviewed_delta is None else sorted(map(int, step.reviewed_delta))
        for day in days:
            if day > through:
                continue
            item = str(day)
            prior = progress.read('quote_delta', item)
            if step.reviewed_delta is not None:
                expected = step.reviewed_delta[item]
                if prior is None:
                    progress.guard(stage='adjfactor', item=item)
                    progress.mark('quote_delta', item, expected)
                elif prior != expected:
                    raise ValueError(f'Changed reviewed price delta: {item}')
                changed[day] = tuple(expected)
                continue
            if prior is None:
                progress.guard(stage='adjfactor', item=item)
                result = (book.read(day, asof=asof) if step.original is None
                          else book.read(day, asof=asof, reader=step.original))
                if result.issues:
                    raise ValueError(f'Unreviewed adjfactor source change on {day}: {result.issues}')
                prior = sorted(result.applied)
                progress.mark('quote_delta', item, prior)
            if prior:
                changed[day] = tuple(prior)
        return step.consume(progress, through, changed) is True

    return run_stage('adjfactor', prepare)
