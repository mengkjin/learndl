"""Inventory overlapping reviewed equity adjustments and downstream dates without applying them."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.data.util.prices.closed_listing import ClosedListingBook
from src.data.util.prices.supplement import AdjfactorBook
from src.ops.maintenance_jobs.financial_price_history import FOLLOWUP_ASOF, PriceHistory, published_followup
from src.proj import Logger, PATH

__all__ = ['audit', 'windows']


def windows(days: list[int], touched: set[int], length: int, floor: int) -> set[int]:
    """Include the changed session and the next N-1 endpoints on the exact source calendar."""
    if length < 1 or days != sorted(set(days)) or not touched <= set(days):
        raise ValueError('Invalid calendar or off-calendar adjustment')
    positions = {d: i for i, d in enumerate(days)}
    return {end for day in touched for end in days[positions[day]:positions[day]+length] if end >= floor}


def audit(scope: Path, calendar: Path, bars: Path, asof: int) -> Path:
    """Use the supplied publication ledger only to classify evidence. No approval or write plan."""
    with ZipFile(scope) as bundle, bundle.open('day.csv') as data:
        prior = pd.read_csv(data, float_precision='round_trip').set_index(['day', 'sid'])
    carry: set[int] = set()
    if asof >= FOLLOWUP_ASOF:
        followup = published_followup()
        carry.update(map(int, followup.loc[followup.carry, 'day']))
        prior = pd.concat([prior, followup.loc[~followup.carry].set_index(['day', 'sid'])])
    days = list(map(int, pd.read_csv(calendar)['date']))
    known = pd.read_csv(bars)
    if not prior.index.is_unique or not days or days[-1] > asof:
        raise ValueError('Duplicate publication keys or invalid review horizon')
    archived = asof < FOLLOWUP_ASOF
    folder = PATH.resource / ('default_data/audit/adjfactor/20270102' if archived else 'default_data/supplement/adjfactor')
    main = AdjfactorBook(folder / 'records.json')
    books = {'main': main}
    if archived:
        books['equity'] = AdjfactorBook(folder / 'equity_history.json')
    closed = ClosedListingBook(folder / 'closed_listing.json')
    closed_id = json.loads((folder / 'closed_listing.json').read_bytes())['secid']
    rows = []
    for source, book in books.items():
        for day in book.dates(asof=asof):
            for sid, entry in book.select(day, asof=asof).items():
                rows.append(dict(day=day, sid=sid, source=source, case=entry.case, raw_code=entry.raw,
                                 value=entry.value, recovery=entry.recovery, visible=entry.available))
    for day in closed.dates(asof=asof):
        rows.append(dict(day=day, sid=closed_id, source='closed'))
    if not rows:
        raise ValueError('No visible evidence at this review date')
    reviews = pd.DataFrame(rows).set_index(['day', 'sid'])
    if not reviews.index.is_unique or (reviews.recovery.dropna() > days[-1]).any():
        raise ValueError('Overlapping supplement keys or future control')
    cross = reviews.join(prior[['raw', 'fresh']], how='left')
    overlap = cross.index.isin(prior.index)
    if not cross.raw_code[overlap].eq(cross.raw[overlap]).all() or cross.fresh[overlap].isna().any():
        raise ValueError('Review physical identity and published factor')
    cross['status'] = 'verify_source'
    cross.loc[overlap, 'status'] = 'overlap_different'
    cross.loc[overlap & cross.value.eq(cross.fresh), 'status'] = 'overlap_equal'
    touched = set(map(int, prior.index.union(cross.index).get_level_values('day')))
    touched.update(closed.coverage(asof=asof))
    touched.update(carry)
    result = pd.DataFrame(index=pd.Index(days, name='date'))
    for source in ('main', 'equity', 'closed'):
        result[source] = result.index.isin(cross[cross.source == source].index.get_level_values('day'))
    result['published'] = result.index.isin(prior.index.get_level_values('day'))
    result['closed_coverage'] = result.index.isin(closed.coverage(asof=asof))
    # Full historical mode starts with an empty seed, regardless of the first surviving anchor.
    result['adjprice_chain'] = result.index >= (19970102 if closed.dates(asof=asof) else min(touched))
    for n in (5, 10, 20):
        extra = set(map(int, known.loc[known.window == n, 'date']))
        if not extra <= set(days):
            raise ValueError('K-line evidence beyond calendar')
        result[f'k{n}'] = result.index.isin(windows(days, touched, n, 20050101) | extra)
    result['alpha158'] = result.index.isin(windows(days, touched, 61, 20100101))
    out = PATH.rslt_custom / 'history_governance' / 'prices' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    cross.sort_index().to_csv(out / 'reconciliation.csv')
    result.to_csv(out / 'windows.csv')
    summary = dict(asof=asof, through=days[-1], touched=len(prior.index.union(cross.index)),
                   counts=result.sum().to_dict(), overlap=cross.status.value_counts().to_dict(),
                   books=[*(book.digest for book in books.values()), closed.digest],
                   evidence={p.name: sha256(p.read_bytes()).hexdigest() for p in (scope, calendar, bars)})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    if not archived:
        history = PriceHistory(main, scope, asof, days[-1])
        net = {(int(day), sid) for day, ids in history.delta.items() for sid in ids}
        if net != set(cross.index[~overlap]) or history.affected != touched:
            raise ValueError('Historical replay scope differs from independent date/ID reconciliation')
        (out / 'price_history.json').write_text(json.dumps(history.sources, indent=2))
        (out / 'price_delta_preview.json').write_text(json.dumps(history.delta))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scope', 'calendar', 'bars'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--asof', required=True, type=int)
    Logger.stdout(str(audit(**vars(parser.parse_args()))))
