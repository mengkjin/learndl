"""Link isolated prices to effective quotes and flag stale production dependencies before cutover."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from src.proj import DB, PATH
from src.shared.file_ops import file_sha256, real_tree

__all__ = ['source_chain', 'compare_sources']


class _PriceRecord(TypedDict):
    date: int
    frozen: str
    effective: str
    previous: str | None
    description: str
    listing: str
    output: str
    carry_anchor: NotRequired[int]
    valuation: NotRequired[str]
    effective_valuation: NotRequired[str]
    limits: NotRequired[str]
    risk_sources: NotRequired[dict[str, str]]


def _relative(src: str, key: str, day: int | None = None) -> Path:
    return DB.DBPath.PathExact(src, key, day).relative_to(PATH.data)


def _hash(base: Path, path: Path) -> str:
    file = real_tree(base / path)
    if not file.is_file() or not file.stat().st_size:
        raise ValueError(f'Missing price dependency: {file}')
    return file_sha256(file)


def source_chain(root: Path, baseline: Path, adjustment: dict) -> bytes:
    """Content receipts survive copying. Never reuse file stamps across roots."""
    original, candidate = baseline / 'data', root / 'data-upper'
    description = _hash(original, _relative('information', 'description'))
    listing = _hash(candidate, _relative('information', 'list_day_price'))
    days = adjustment['targets']['trade/adjprice']
    shadows = set(adjustment['targets']['trade/day'])
    anchors = adjustment.get('carry_anchors', {})
    if not days or days != sorted(set(days)) or not shadows <= set(days):
        raise ValueError('Invalid price chain dates')
    bse = adjustment.get('bse', {})
    revisions = bse.get('dates', [])
    # The BSE stage installs its own input shadows even when no supplement is active on those days.
    if not set(revisions) <= set(days):
        raise ValueError('BSE quotes missing from the effective chain')
    shadows.update(revisions)
    previous = None
    chain = bytearray()
    for day in days:
        quote = _relative('trade', 'day', day)
        frozen = _hash(original, quote)
        effective = _hash(candidate, quote) if day in shadows else frozen
        output = _hash(candidate, _relative('trade', 'adjprice', day))
        record = _PriceRecord(date=day, frozen=frozen, effective=effective, previous=previous, description=description,
                      listing=listing, output=output)
        if str(day) in anchors:
            anchor = anchors[str(day)]
            if anchor not in shadows or anchor >= day:
                raise ValueError(f'Invalid adjustment carry anchor: {day}')
            record['carry_anchor'] = anchor
        if day in revisions:
            valuation = _relative('trade', 'day_val', day)
            record['valuation'] = _hash(original, valuation)
            record['effective_valuation'] = _hash(candidate, valuation)
            record['limits'] = _hash(original, _relative('trade', 'day_limit', day))
            if day == revisions[0]:
                # The two derived risk tables have separate candidate comparisons.
                outputs = {_relative('market_daily', 'risk'),
                           *(_relative('exposure', 'daily_risk', d) for d in revisions)}
                record['risk_sources'] = {key: digest for key, digest in bse['risks'].items()
                                          if Path(key) not in outputs}
        chain.extend((json.dumps(record, sort_keys=True) + '\n').encode())
        previous = output
    return bytes(chain)


def compare_sources(chain: bytes, expected: str, production: Path) -> tuple[dict[str, int], bytes]:
    """Report the exact sessions whose current day reader would reverse a candidate adjustment."""
    if sha256(chain).hexdigest() != expected or not chain:
        raise ValueError('Invalid price source evidence')
    counts: Counter[str] = Counter()
    actions: dict[int, str] = {}
    rows = bytearray()
    desc = _hash(production, _relative('information', 'description'))
    previous = None
    last = 0
    for line in chain.splitlines():
        item = json.loads(line)
        day = item['date']
        if day <= last or item['previous'] != previous:
            raise ValueError('Broken historical price provenance')
        last, previous = day, item['output']
        live = _hash(production, _relative('trade', 'day', day))
        drift = desc != item['description'] or live not in (item['frozen'], item['effective'])
        matches = live == item['effective']
        extra = {}
        if 'carry_anchor' in item:
            anchor = item['carry_anchor']
            if anchor not in actions:
                raise ValueError(f'Missing prior adjustment anchor: {day}')
            extra['carry_anchor'] = anchor
            drift |= actions[anchor] == 'review_source_drift'
            matches &= actions[anchor] == 'same_input'
        if 'valuation' in item:
            val = _hash(production, _relative('trade', 'day_val', day))
            limits = _hash(production, _relative('trade', 'day_limit', day))
            changes = {}
            for key, digest in item.get('risk_sources', {}).items():
                path = Path(key)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe BSE source path')
                current = _hash(production, path)
                if current != digest:
                    changes[key] = current
            extra.update(valuation=val, limits=limits, risk_source_changes=changes)
            drift |= bool(changes) or limits != item['limits'] or val not in (item['valuation'], item['effective_valuation'])
            matches &= val == item['effective_valuation']
        if drift:
            action = 'review_source_drift'
        elif matches:
            action = 'same_input'
        else:
            action = 'requires_effective_reader'
        counts[action] += 1
        actions[day] = action
        rows.extend((json.dumps(dict(date=day, action=action, live=live, description=desc, **extra)) + '\n').encode())
    return dict(counts), bytes(rows)
