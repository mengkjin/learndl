"""Read explicit, reviewed equity entitlements for a closed listing with no vendor anchor."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from src.data.util.prices.supplement import ReviewResult, quote_proofs, read_quotes, row_digest
from src.proj import DB, PATH

__all__ = ['ClosedListingBook']

# The entire reviewed inventory, including its last quote, is fixed. Changing even
# one date requires a new review. There is no extrapolation to a successor listing.
_REVIEW = '6fd023066cc7fdcffd39459935e10dcf543504d0c611ceb06e5cd37221fcdbde'
_ARCHIVED = '5897cf74c0121579c4f17fdda0db15d0f8dedf29143feb2670893cb742ef1b21'


class ClosedListingBook:
    """Separate from the recovery-based book and its frozen replay scope."""

    def __init__(self, path: Path | None = None):
        explicit = path is not None
        path = path or PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'closed_listing.json'
        content = path.read_bytes()
        self.digest = sha256(content).hexdigest()
        if self.digest != _REVIEW and not (explicit and self.digest == _ARCHIVED):
            raise ValueError('Unreviewed closed listing supplement')
        data = json.loads(content)
        self._secid: int = data['secid']
        self._raw: int = data['raw_secid']
        self._available: int = max(data['decision']['approved_from'], data.get('effective_from', 0))
        self._listing: int = data['list_dt']
        self._delist: int = data['delist_dt']
        self._anchors: dict[int, float] = {e['day']: e['value'] for e in data['events']}
        self._withdrawn: dict[int, int] = {}
        for event in data.get('withdrawals', []):
            day, decision = event['day'], event['decision']
            approved = decision['approved_from']
            reviewed = datetime.fromisoformat(decision['reviewed_at'])
            datetime.strptime(str(approved), '%Y%m%d')
            if (day not in self._anchors or day == min(self._anchors) or day in self._withdrawn
                    or event['status'] != 'withdrawn' or event['revision'] != 2
                    or reviewed.tzinfo is None or approved <= max(self._available, int(reviewed.strftime('%Y%m%d')))):
                raise ValueError('Invalid closed listing withdrawal')
            self._withdrawn[day] = approved
        self.latest_review = max(self._withdrawn.values(), default=self._available)
        proofs = quote_proofs(data['proofs_sha256'], folder=path.parent / 'evidence')[data['ts_code']]
        if (any(value is not None for value, _ in proofs.values())
                or min(proofs) != min(self._anchors) or max(proofs) != data['last']['date']
                or any(proofs[e['day']][1] != e['quote']['digest'] for e in data['events'])):
            raise ValueError('Invalid closed listing coverage')
        self._proofs = {day: digest for day, (_, digest) in proofs.items()}
        controls = [data['last']] + [e[k] for e in data['events'] for k in ('prior', 'quote')]
        controls.extend(data.get('controls', []))
        self._controls: dict[int, str] = {c['date']: c['digest'] for c in controls}

    def dates(self, *, asof: int) -> tuple[int, ...]:
        """Write only active anchors. Carry through withdrawn events within this listing."""
        datetime.strptime(str(asof), '%Y%m%d')
        return tuple(day for day in self._anchors if asof >= self._available
                     and (day not in self._withdrawn or asof < self._withdrawn[day]))

    def coverage(self, *, asof: int) -> tuple[int, ...]:
        """Preserve validation and invalidation for every quote that depends on an anchor."""
        return tuple(self._proofs) if self.dates(asof=asof) else ()

    def check_listing(self, description: pd.DataFrame) -> None:
        """Require a real carry boundary before the successor reuses this security ID."""
        rows = description.loc[description.secid == self._secid]
        old = rows.loc[(rows.list_dt < self._delist) & (rows.delist_dt.fillna(0).eq(0)
                                                        | rows.delist_dt.gt(self._listing))]
        if (len(old) != 1 or old.list_dt.item() != self._listing or old.delist_dt.item() != self._delist
                or not rows.list_dt.eq(20061026).any()):
            raise ValueError('Changed listing boundary for closed listing carry')

    def in_window(self, day: int) -> bool:
        """Include suspensions and the gap between the last quote and delisting."""
        return min(self._anchors) <= day < self._delist

    def check_carry(self, day: int, raw: pd.DataFrame) -> None:
        """Fail closed on changed evidence or a newly reported quote anywhere in a carry gap."""
        if not self.in_window(day):
            return
        if day in self._proofs:
            _, issue = self._match(raw, day, self._proofs[day])
            if issue:
                raise ValueError(f'Changed closed listing quote {day}: {issue}')
        elif (DB.secid2secid(raw.secid) == self._secid).any():
            raise ValueError(f'New closed listing quote in carry gap: {day}')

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
        pos, issue = self._match(raw, date, self._proofs[date])
        if issue:
            return ReviewResult(result, (), {self._secid: issue})
        for day, expected in self._controls.items():
            if day != date:
                _, issue = self._match(reader(day), day, expected)
                if issue:
                    return ReviewResult(result, (), {self._secid: f'control_{day}_{issue}'})
        result.at[pos, 'adjfactor'] = self._anchors[date]
        return ReviewResult(result, (self._secid,), {})
