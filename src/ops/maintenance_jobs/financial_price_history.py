"""Reconcile previously published revisions with active supplements in a manual replay."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.data.util.prices.closed_listing import ClosedListingBook
from src.data.util.prices.supplement import AdjfactorBook
from src.proj import DB, PATH

__all__ = ['PriceHistory', 'FIRST_PUBLICATION', 'history_sources', 'published_followup', 'FOLLOWUP_ASOF']

# This particular archive has been matched to the server-side transaction and cold readback.
FIRST_PUBLICATION = 'df5f3b583344c75a2319e5a0728613d638fd9e392b13d2288931aa66b9e39463'
_FOLLOWUP = '481af7f1bc24aeff2ecdd1abc16d10b8a5c5889e32213d2947017c0f6ebb01cd'


FOLLOWUP_ASOF = 20270102


def _publication_path() -> Path:
    return PATH.resource / 'default_data/maintenance/adjfactor_published_20270102.csv'


def published_followup() -> pd.DataFrame:
    """Previously installed server keys. Carry-only rows invalidate prices without creating quotes."""
    source = _publication_path()
    raw = source.read_bytes()
    if source.is_symlink() or sha256(raw).hexdigest() != _FOLLOWUP:
        raise ValueError('Changed published price inventory')
    return pd.read_csv(BytesIO(raw), float_precision='round_trip')


def history_sources(archive: Path, *, asof: int = 0) -> dict[str, str]:
    folder = PATH.resource / 'default_data' / 'supplement' / 'adjfactor'
    paths = {'first240': archive,
             'closed': folder / 'closed_listing.json', 'mapping': folder.parents[1] / 'mapping/code/secid.json'}
    if asof >= FOLLOWUP_ASOF:
        paths['followup'] = _publication_path()
    if (folder / 'equity_history.json').exists():
        raise ValueError('Retired equity book in active supplement directory')
    if any(p.is_symlink() or not p.is_file() for p in paths.values()):
        raise ValueError('Missing or linked historical price evidence')
    sources = {key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    if sources['first240'] != FIRST_PUBLICATION:
        raise ValueError('Unexpected first publication archive')
    if 'followup' in sources and sources['followup'] != _FOLLOWUP:
        raise ValueError('Changed published price inventory')
    return sources


class PriceHistory:
    """Require disjoint supplements and retain the full downstream footprint of published quotes."""

    def __init__(self, main: AdjfactorBook, archive: Path, asof: int, through: int):
        self.sources = history_sources(archive, asof=asof)
        data = archive.read_bytes()
        if sha256(data).hexdigest() != FIRST_PUBLICATION:
            raise ValueError('Price evidence changed')
        with ZipFile(BytesIO(data)) as bundle:
            with bundle.open('day.csv') as stream:
                published = pd.read_csv(stream, float_precision='round_trip')
            self.affected = set(map(int, json.loads(bundle.read('meta.json'))['prices']))
        if 'followup' in self.sources:
            extra = published_followup()
            self.affected.update(map(int, extra.day))
            published = pd.concat([published, extra.loc[~extra.carry]], ignore_index=True)
        if published.duplicated(['day', 'sid']).any():
            raise ValueError('Duplicate published price key')
        self.published = {int(rows.day.iloc[0]): rows.set_index('sid') for _, rows in published.groupby('day')}
        self.affected.update(self.published)
        self.main = main
        self.asof = asof
        self.through = through
        self.closed = ClosedListingBook()
        if self.closed.digest != self.sources['closed']:
            raise ValueError('Historical supplements changed')
        if asof < self.closed.latest_review or main.effective_from is None or asof < main.effective_from:
            raise ValueError('Review predates active adjustment edition or uses archived evidence')
        self.closed_dates = set(self.closed.dates(asof=asof))
        self.closed_coverage = set(self.closed.coverage(asof=asof))
        if not self.closed_dates or max(self.closed_coverage | self.affected) > through:
            raise ValueError('Missing visible history or incomplete price cutoff')
        net: dict[int, set[int]] = defaultdict(set)
        for day in main.dates(asof=asof):
            for sid, entry in main.select(day, asof=asof).items():
                if entry.last_control > through:
                    raise ValueError(f'Control after price cutoff: {day}/{sid}')
                if day in self.published and sid in self.published[day].index:
                    raise ValueError(f'Cannot override published vendor revision at {day}/{sid}')
                net[day].add(sid)
        for day in self.closed_coverage:
            if 600018 in net.get(day, ()) or (day in self.published and 600018 in self.published[day].index):
                raise ValueError('Closed listing overlaps another correction')
        for day in self.closed_dates:
            net[day].add(600018)
        self.delta: dict[str, list[int]] = {str(day): sorted(net[day]) for day in sorted(net)}
        self.affected.update(net)
        self.affected.update(self.closed_coverage)

    def verify_published(self, reader: Callable[[int], pd.DataFrame], guard: Callable[..., object]) -> None:
        """Check the published values and physical codes against the independent vendor inventory."""
        for day in sorted(self.published):
            guard(item=f'published/{day}')
            raw = reader(day)
            mapped = raw.set_index(DB.secid2secid(raw.secid))
            if not mapped.index.is_unique or mapped.index.hasnans:
                raise ValueError(f'Invalid published quote grid at {day}')
            prior = self.published[day]
            current = mapped.reindex(prior.index)
            if (current[['secid', 'adjfactor']].isna().any().any() or not current.secid.eq(prior.raw).all()
                    or not current.adjfactor.eq(prior.fresh).all()):
                raise ValueError(f'Published price changed at {day}')

    def quotes(self, day: int, reader: Callable[[int], pd.DataFrame]) -> pd.DataFrame:
        """Combine disjoint corrections against the same physical originals, retaining raw codes."""
        raw = reader(day).reset_index(drop=True)
        self.closed.check_carry(day, raw)
        codes = pd.Index(DB.secid2secid(raw.secid))
        if codes.has_duplicates or codes.hasnans:
            raise ValueError(f'Invalid mapped quote grid at {day}')
        applied = set()
        for book in (self.main, self.closed):
            if ((book is self.closed and day not in self.closed_dates)
                    or (book is self.main and not self.main.select(day, asof=self.asof))):
                continue
            result = book.read(day, asof=self.asof, reader=reader)
            if result.issues or applied.intersection(result.applied):
                raise ValueError(f'Unresolved historical adjustment at {day}: {result.issues}')
            for sid in result.applied:
                pos = int(codes.get_indexer(pd.Index([sid]))[0])
                if pos < 0 or result.quotes.at[pos, 'secid'] != sid:
                    raise ValueError(f'Adjustment identity mismatch: {day}/{sid}')
                raw.at[pos, 'adjfactor'] = result.quotes.at[pos, 'adjfactor']
                applied.add(sid)
        if sorted(applied) != self.delta[str(day)]:
            raise ValueError(f'Unexpected price delta at {day}')
        return raw
