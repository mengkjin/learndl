"""Read explicit, reviewed equity entitlements for a closed listing with no vendor anchor."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from src.data.util.prices.supplement import ReviewResult, read_quotes, row_digest
from src.proj import DB, PATH

__all__ = ['ClosedListingBook']

# The entire reviewed inventory, including its last quote, is fixed. Changing even
# one date requires a new review. There is no extrapolation to a successor listing.
_REVIEW = 'd572a351bb105c4e797dc8731ea001b3704bff33a399ca6ff10affd48b12435b'


class ClosedListingBook:
    """Separate from the recovery-based book and its frozen replay scope."""

    def __init__(self, path: Path | None = None):
        path = path or PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'closed_listing.json'
        content = path.read_bytes()
        self.digest = sha256(content).hexdigest()
        if self.digest != _REVIEW:
            raise ValueError('Unreviewed closed listing supplement')
        data = json.loads(content)
        self._secid: int = data['secid']
        self._raw: int = data['raw_secid']
        self._available: int = data['decision']['approved_from']
        self._rows: dict[int, tuple[float, str]] = {
            r['trade_date']: (r['value'], r['digest']) for r in data['rows']}
        controls = [data['last']] + [e[k] for e in data['events'] for k in ('prior', 'quote')]
        self._controls: dict[int, str] = {c['date']: c['digest'] for c in controls}

    def dates(self, *, asof: int) -> tuple[int, ...]:
        """Only return explicit quotes visible at the review cutoff."""
        datetime.strptime(str(asof), '%Y%m%d')
        return tuple(self._rows) if asof >= self._available else ()

    def _match(self, raw: pd.DataFrame, date: int, digest: str) -> tuple[int, str]:
        matches = (DB.secid2secid(raw.secid) == self._secid).to_numpy().nonzero()[0]
        if len(matches) != 1:
            return -1, 'identity_changed'
        pos = int(matches[0])
        row = raw.iloc[pos]
        if int(row.secid) != self._raw:
            return -1, 'identity_changed'
        actual = row_digest(date, self._raw, self._secid, row.adjfactor, row.preclose, row.close, row.status)
        if pd.notna(row.adjfactor) or actual != digest:
            return -1, 'source_changed'
        return pos, ''

    def read(self, date: int, *, asof: int, reader: Callable[[int], pd.DataFrame] = read_quotes) -> ReviewResult:
        """Check the raw quote and all event controls against the same unmodified snapshot."""
        datetime.strptime(str(date), '%Y%m%d')
        if date > asof:
            raise ValueError('Quotes are not yet visible')
        visible = date in self.dates(asof=asof)
        raw = reader(date)
        result = raw.assign(secid=DB.secid2secid(raw.secid)).reset_index(drop=True)
        if result.secid.duplicated().any():
            raise ValueError(f'Duplicate mapped quote at {date}')
        if not visible:
            return ReviewResult(result, (), {})
        value, digest = self._rows[date]
        pos, issue = self._match(raw, date, digest)
        if issue:
            return ReviewResult(result, (), {self._secid: issue})
        for day, expected in self._controls.items():
            if day != date:
                _, issue = self._match(reader(day), day, expected)
                if issue:
                    return ReviewResult(result, (), {self._secid: f'control_{day}_{issue}'})
        result.at[pos, 'adjfactor'] = value
        return ReviewResult(result, (self._secid,), {})
