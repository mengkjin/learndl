"""Compare historical microcap exclusions and publish the index and market inputs only."""
from __future__ import annotations

__all__ = ['microcap', 'market']

from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data.containers.datacache import DataCache
from src.data.loader import DATAVENDOR
from src.ops.maintenance_jobs.repair_microcap import checked_return, market_cache_paths
from src.data.maintenance.transaction import digest
from src.data.preprocess.processors.market import PrePro_market
from src.res.derived.custom_index import MicroCap_400
from src.data.util import DataBlock
from src.data.util.prices.factors import effective_factors
from src.ops.maintenance_stages import namespace, progress, rebuild_data_block, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.scheduling.data_maintenance import checkpoint_item, show_progress
from src.proj import CALENDAR, DB, Load, PATH
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import fsync_dir

_INDEX = ('index_daily_custom', 'microcap_400')
_FEATURE = 'logret_microcap_400'


def _stamp(path: Path) -> list[int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _sources(day: int, previous: int, signal: int) -> list[Path]:
    return [
        DB.path('information', 'description'), DB.path('information', 'change_name'),
        DB.path('exposure', 'st', signal), DB.path('trade', 'day_val', signal),
        *(DB.path('trade', key, date) for date in (previous, day) for key in ('day', 'adjprice')),
    ]


def _endpoint(date: int, ids: pd.Index, carry: dict[str, list[int]]) -> tuple[pd.Series, list[int]]:
    """Verify held prices, including the opening session before adjusted storage starts."""
    def observe_day(day: int) -> None:
        path = DB.path('trade', 'day', day)
        version = _stamp(path)
        if carry.setdefault(str(path), version) != version:
            raise RuntimeError(f'Microcap input changed during replay: {path}')

    def raw(day: int) -> pd.Series:
        frame = DB.load('trade', 'day', day, missing_ok=False)
        if frame.empty or frame.secid.duplicated().any():
            raise ValueError(f'{day}: invalid daily quotes')
        frame = frame.loc[frame.secid.isin(ids)]
        prices = frame.close.astype(float) * effective_factors(frame, day, observe_day=observe_day)
        return prices.set_axis(pd.Index(frame.secid))

    prices = raw(date).reindex(ids)
    adjusted = DB.load('trade', 'adjprice', date, missing_ok=True, vb_level='never')
    fallback = ids.tolist()
    if not adjusted.empty:
        if adjusted.secid.duplicated().any():
            raise ValueError(f'{date}: duplicate adjusted quote keys')
        stored = adjusted.set_index('secid').close.reindex(ids)
        stale = prices.notna() & stored.notna() & ~np.isclose(stored, prices, rtol=1e-5, atol=1e-6)
        if stale.any():
            raise ValueError(f'{date}: stale adjusted close for {ids[stale].tolist()[:10]}')
        prices = stored.fillna(prices)
        fallback = ids[stored.isna()].tolist()
    # Match calc_adjprice's prior-close convention for pre-index warm-up only.
    # A missing quote is not evidence of suspension. Inside the index period
    # leave unresolved endpoints to the price owner instead of assuming zero.
    cursor = date
    while prices.isna().any():
        prior = CALENDAR.td(cursor, -1).as_int()
        missing = prices.index[prices.isna()]
        listings = DATAVENDOR.INFO.get_desc(date)
        if (date >= MicroCap_400.START_DATE or prior >= cursor or not missing.isin(listings.index).all()
                or not missing.isin(listings.index[listings.list_dt.le(prior)]).all()):
            raise ValueError(f'{date}: no verified opening price for {missing.tolist()[:10]}')
        observe_day(prior)
        prices = prices.fillna(raw(prior))
        cursor = prior
    if not np.isfinite(prices).all() or prices.le(0).any():
        raise ValueError(f'{date}: nonpositive or invalid held prices')
    return prices, fallback


def _comparison(day: int, previous: int, signal: int, carry: dict[str, list[int]]) -> dict:
    DATAVENDOR.TRADE.clear_all()
    quotes, count = MicroCap_400.selection_inputs(signal)
    if quotes.secid.duplicated().any() or quotes.secid.isna().any():
        raise ValueError(f'{signal}: invalid microcap valuation keys')
    legacy = DATAVENDOR.INFO.get_st(signal).secid
    current = DATAVENDOR.INFO.get_data_exclusions(signal).secid
    old = MicroCap_400.select_portfolio(quotes, count, legacy, previous)
    new = MicroCap_400.select_portfolio(quotes, count, current, previous)
    ids = pd.Index(old.secid).union(pd.Index(new.secid))
    start, opening_fallback = _endpoint(previous, ids, carry)
    end, closing_fallback = _endpoint(day, ids, carry)
    returns = (end / start - 1).rename('ret').to_frame()
    old_value = checked_return(old, returns, day, previous=previous)
    new_value = checked_return(new, returns, day, previous=previous)
    before = set(quotes.loc[~quotes.secid.isin(legacy), 'secid'].tolist())
    after = set(quotes.loc[~quotes.secid.isin(current), 'secid'].tolist())
    return dict(signal=signal, holdings_date=previous,
                candidate_in=sorted(after - before), candidate_out=sorted(before - after),
                entered=new.loc[~new.secid.isin(old.secid), 'secid'].tolist(),
                exited=old.loc[~old.secid.isin(new.secid), 'secid'].tolist(),
                old_count=len(old), new_count=len(new), old_weight=1 / len(old), new_weight=1 / len(new),
                old_return=old_value, pct_chg=new_value,
                opening_fallback=opening_fallback, closing_fallback=closing_fallback)


def _index_frame() -> pd.DataFrame:
    data = Load.df(DB.path(*_INDEX))
    if data.empty and not DB.path(*_INDEX).exists():
        return pd.DataFrame(columns=['trade_date', 'pct_chg'])
    if (list(data.columns) != ['trade_date', 'pct_chg'] or data.trade_date.duplicated().any()
            or data.trade_date.isna().any()):
        raise ValueError('Invalid stored microcap_400 index schema or dates')
    return data


def _return_digest(returns: pd.Series) -> str:
    """Bind the frozen dates and their values while allowing later daily appends."""
    return sha256(pd.util.hash_pandas_object(returns.astype(float), index=True).to_numpy().tobytes()).hexdigest()


def _replay(book: Repair) -> bool:
    dates = [d for d in (book.read('scope', 'dates') or []) if d >= MicroCap_400.START_DATE]
    if not dates or dates != sorted(set(dates)):
        raise ValueError('Missing or unordered microcap scope')
    path = DB.path(*_INDEX)
    baseline = digest(path)
    old = _index_frame()
    stored = old.set_index('trade_date').pct_chg.to_dict()
    values = []
    inputs: dict[Path, list[int]] = {}
    for done, day in enumerate(dates, 1):
        checkpoint_item(book.guard, f'microcap/{day}')
        previous = CALENDAR.td(day, -1).as_int()
        signal = CALENDAR.td(previous, -1).as_int()
        paths = _sources(day, previous, signal)
        stamps = [_stamp(p) for p in paths]
        record = book.read('microcap', str(day))
        if (not record or record['signal'] != signal or record['holdings_date'] != previous
                or record['sources'] != stamps or any(_stamp(Path(p)) != v for p, v in record['carry'].items())):
            carry: dict[str, list[int]] = {}
            record = _comparison(day, previous, signal, carry)
            actual = stored.get(day)
            record.update(stored=actual, baseline_differs=actual is None or not bool(np.isclose(
                actual, record['old_return'], rtol=1e-7, atol=1e-7)),
                sources=stamps, carry=carry)
            book.mark('microcap', str(day), record)
        versions = dict(zip(paths, stamps))
        versions.update({Path(p): version for p, version in record['carry'].items()})
        for p, version in versions.items():
            if inputs.setdefault(p, version) != version:
                raise RuntimeError(f'Microcap input changed during replay: {p}')
        values.append(record['pct_chg'])
        show_progress(book.guard, 'microcap', done, len(dates), 'dates', last_completed=str(day))
        if done % 20 == 0 or done == len(dates):
            progress(book.guard, done, f'Checked microcap through {day}')
    rebuilt = pd.DataFrame({'trade_date': dates, 'pct_chg': values})
    if not old.empty:
        kept = old.loc[~old.trade_date.isin(dates)]
        rebuilt = pd.concat([kept, rebuilt]).sort_values('trade_date', ignore_index=True)
    checkpoint_item(book.guard, 'microcap/publish')
    if any(_stamp(p) != version for p, version in inputs.items()):
        raise RuntimeError('Microcap inputs changed before publication')
    with output_lock(path):
        if digest(path) != baseline:
            raise RuntimeError('Microcap index changed during replay')
        if not old.equals(rebuilt):
            book.publish(rebuilt, *_INDEX, guard=False)
        pd.testing.assert_frame_equal(_index_frame(), rebuilt, check_exact=True)
        book.mark('complete', 'microcap', dict(dates=len(dates), output=digest(path),
                                               returns=_return_digest(pd.Series(values, index=dates))))
    return True


def microcap(book: Repair) -> bool:
    """Compute both histories from identical inputs and publish only the new return series."""
    return stage(book.guard, 'microcap', 'microcap', 'st_history_v1', lambda: False, partial(_replay, book))


def _market_candidate(frame: Literal['fit', 'predict'], returns: pd.Series) -> tuple[DataBlock, set[int] | None]:
    """Retain every live coordinate and non-microcap channel, including missing values."""
    path = DataBlock.path_preprocess('market', frame)
    processor = PrePro_market(frame=frame)
    fields = [*processor.RISK_FEATURES, *processor.INDEX_SOURCES]

    def validate(panel: DataBlock) -> None:
        if panel.empty:
            raise ValueError(f'{frame}: empty market block')
        # Yearly shards stack columns in first-seen order. Early shards may
        # contain the index series before any risk observations are available.
        if (sorted(panel.feature) != sorted(fields) or list(panel.secid) != [processor.MARKET_SECID]
                or tuple(panel.shape) != (1, len(panel.date), 1, len(fields))
                or not np.all(panel.date[1:] > panel.date[:-1])):
            raise ValueError(f'{frame}: invalid market block shape={tuple(panel.shape)} '
                             f'secid={panel.secid[:4].tolist()} features={panel.feature.tolist()} '
                             f'nonascending={np.count_nonzero(panel.date[1:] <= panel.date[:-1])}')

    expected = returns.index[returns.index >= processor.load_start].to_numpy()
    live = DataBlock.load_preprocess('market', frame) if path.exists() else None
    if live is not None:
        validate(live)
    missing = expected if live is None else np.setdiff1d(expected, live.date)
    if len(missing):
        fresh = processor.pre_process(int(missing[0]), int(missing[-1]))
        validate(fresh)
        if not np.isin(missing, fresh.date).all():
            raise ValueError(f'{frame}: required market sessions unavailable')
        block = fresh.align_date(missing)
        if live is not None:
            # For a partially built historical block take only the absent dates
            # from the processor. Keep the exact existing values on all others.
            combined = live.align_date(np.union1d(live.date, missing))
            combined.values[:, np.searchsorted(combined.date, missing)] = block.align_feature(live.feature).values
            block = combined
    elif live is not None:
        block = live.copy()
    else:
        raise ValueError(f'{frame}: no market sessions in repair scope')
    selected = np.isin(block.date, returns.index)
    column = block.values[0, :, 0, list(block.feature).index(_FEATURE)].numpy()
    logret = np.log1p(returns.reindex(block.date[selected]).to_numpy(float) / 100)
    if not np.isfinite(logret).all():
        raise ValueError(f'{frame}: invalid microcap log return')
    changes = column[selected] != logret.astype(column.dtype)
    column[selected] = logret
    return block, None if len(missing) else set(map(int, block.date[selected][changes]))


def _publish_market(book: Repair, frame: Literal['fit', 'predict'], returns: pd.Series, source: str) -> bool:
    checkpoint_item(book.guard, f'{frame}/market/validate')
    with DataBlock.preprocess_lock('market', frame):
        before = digest(DataBlock.path_preprocess('market', frame))
        sources = {DB.path(*key): _stamp(DB.path(*key))
                   for key in (PrePro_market.RISK_DB, *PrePro_market.INDEX_SOURCES.values())}
        candidate, changed = _market_candidate(frame, returns)

    def current() -> bool:
        return (digest(DataBlock.path_preprocess('market', frame)) == before
                and source == digest(DB.path(*_INDEX))
                and all(_stamp(path) == stamp for path, stamp in sources.items()))

    if changed is None or changed:
        # Give interrupted shards an identity tied to the exact prepared panel.
        version = sha256((source + str(before) + str(sources)).encode()).hexdigest()[:16]
        revision = f'{book.revision}_{version}'
        bounds = (int(candidate.date[0]), int(candidate.date[-1])) if changed is None else None
        with PrePro_market.repair_source(candidate, current):
            if not rebuild_data_block(book, revision, frame, 'market', repair_dates=changed, repair_bounds=bounds):
                return False
    with DataBlock.preprocess_lock('market', frame):
        result = DataBlock.load_preprocess('market', frame)
        for name in ('date', 'feature', 'secid'):
            np.testing.assert_array_equal(getattr(result, name), getattr(candidate, name))
        np.testing.assert_array_equal(result.values.numpy(), candidate.values.numpy())
        book.mark('market', frame, dict(source=source, output=digest(DataBlock.path_preprocess('market', frame)),
                                        changed=len(candidate.date) if changed is None else len(changed)))
    return True


def _invalidate_caches(book: Repair) -> None:
    caches = market_cache_paths(PATH.datacache)
    for done, path in enumerate(caches, 1):
        key = path.parent.name
        checkpoint_item(book.guard, f'market/cache/{key}')
        if path.parent.parent != PATH.datacache.resolve() or path.is_symlink():
            raise ValueError(f'Unexpected market cache path: {path}')
        with DataCache._get_lock(key), output_lock(path):
            # Retain the global key registry. Clear per-key validity before removing
            # data so a restart can never treat a missing cache as already complete.
            backup = path.parent.parent / f'.{book.revision}_backup' / key
            backup.mkdir(parents=True, exist_ok=True)
            for item in (path.with_name('metadata.json'), path):
                if not item.exists():
                    continue
                target = backup / item.name
                if target.exists():
                    raise RuntimeError(f'Market cache recreated after invalidation: {item}')
                item.rename(target)
                fsync_dir(backup)
                fsync_dir(item.parent)
            book.mark('market-cache', key, {'backup': str(backup)})
        show_progress(book.guard, 'market_cache', done, len(caches), 'caches', last_completed=key)
    if market_cache_paths(PATH.datacache):
        raise RuntimeError('Market cache changed during repair')


def _market(book: Repair) -> bool:
    dates = [d for d in (book.read('scope', 'dates') or []) if d >= MicroCap_400.START_DATE]
    source = digest(DB.path(*_INDEX))
    if not source or not dates:
        raise ValueError('Missing verified microcap series or date scope')
    returns = _index_frame().set_index('trade_date').pct_chg.reindex(dates)
    if not np.isfinite(returns).all() or returns.le(-100).any():
        raise ValueError('Missing or invalid historical microcap returns')
    previous = Repair(book.db, book.guard, book.reserve, scoped=bool(book.prefix),
                      revision=namespace(book.guard, 'microcap', 'st_history_v1'))
    receipt = previous.read('complete', 'microcap')
    if not receipt or receipt['returns'] != _return_digest(returns):
        raise ValueError('Historical microcap returns changed after verification')
    for frame in ('fit', 'predict'):
        if not _publish_market(book, frame, returns, source):
            return False
        if source != digest(DB.path(*_INDEX)):
            raise RuntimeError('Microcap changed during market publication')
    _invalidate_caches(book)
    book.mark('complete', 'market', {'source': source})
    progress(book.guard, 2, 'Verified fit and predict market panels and invalidated market caches')
    return True


def market(book: Repair) -> bool:
    """Publish verified market panels, then retire only caches consuming the market block."""
    return stage(book.guard, 'market', 'market', 'st_history_v1', lambda: False, partial(_market, book))
