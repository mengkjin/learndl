"""Repair ST exclusions in live daily universes and their active membership caches."""
from __future__ import annotations

import fcntl
import os
from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from src.data.util.stock_info import INFO
from src.ops.maintenance_stages import namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.scheduling.data_maintenance import MaintenanceYield, checkpoint_item, show_progress
from src.proj import DB, PATH, Load
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.dataframe import dfIOHandler
from src.proj.db.io.output_lock import output_lock
from src.res.universe.prepared_universe import PreparedUniverse
from src.res.universe.universe import UniverseMembers, UniverseExclusions
from src.res.portfolio.construction import annual_inputs as annual
from src.shared.file_ops import atomic_bytes, fsync_dir

__all__ = ['universe', 'caches']


def _stage(book: Repair, name: str, execute: Callable[[Repair, set[int]], None]) -> bool:
    def finish():
        dates = book.read('scope', 'dates')
        if not dates:
            raise ValueError('Missing verified ST scope')
        UniverseMembers._cache_universes.clear()
        UniverseExclusions._cache_exclusions.clear()
        UniverseExclusions._block_cache.clear()
        execute(book, set(dates))
        book.mark('complete', name)
        return True

    return stage(book.guard, name, name, 'st_history_v1', lambda: book.read('complete', name), finish)


def _inventory(scope: set[int]) -> dict[str, list[int]]:
    root = DBPath.Parent('universe')
    result = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if path.name.startswith('.') or path.is_symlink() or not path.is_dir():
                continue
            days = [int(d) for d in DB.dates('universe', path.name) if int(d) in scope]
            if days:
                result[path.name] = days
    return result


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _changes(frame: pd.DataFrame, flags: pd.Series, marked: pd.DataFrame) -> dict:
    """Explain equal-weight eligibility under the snapshot's available exclusions."""
    unknown = marked.loc[marked.st.isna(), 'secid']
    other = [key for key in UniverseExclusions.get_possible_exclusions() if key != 'st' and key in frame]
    eligible = ~frame[other].any(axis=1)
    new = eligible & ~flags
    differences = dict(unknown=frame.loc[frame.secid.isin(unknown), 'secid'].tolist(),
                       exclusions=other, count=int(new.sum()), weight=1 / int(new.sum()) if new.any() else None)
    if 'st' in frame and not frame.st.isna().any():
        old = eligible & ~frame.st.astype(bool)
        differences.update(prior_count=int(old.sum()), prior_weight=1 / int(old.sum()) if old.any() else None,
                           entered=frame.loc[new & ~old, 'secid'].tolist(),
                           exited=frame.loc[old & ~new, 'secid'].tolist())
    return differences


def _daily(book: Repair, scope: set[int]) -> None:
    inventory = _inventory(scope)
    frozen = book.read('scope', 'daily')
    if frozen is None:
        book.mark('scope', 'daily', inventory)
    elif frozen != inventory:
        raise ValueError('Historical Universe inventory changed after admission')
    items = sorted((date, name) for name, days in inventory.items() for date in days)
    show_progress(book.guard, 'universe', 0, len(items), 'files')
    for done, (date, name) in enumerate(items, 1):
        item = f'{name}/{date}'
        checkpoint_item(book.guard, item)
        path = DB.path('universe', name, date)
        marked = INFO.get_data_exclusions(date)
        source = sha256(pd.util.hash_pandas_object(marked, index=False).to_numpy().tobytes()).hexdigest()
        with output_lock(path):
            before = _digest(path)
            receipt = book.read('daily', item)
            if not receipt or receipt['output'] != before or receipt['source'] != source:
                frame = Load.df(path, missing_ok=False)
                if (frame.empty or frame.secid.isna().any()
                        or ('date' in frame and not frame.date.eq(date).fillna(False).all())):
                    raise ValueError(f'Invalid daily Universe keys: {item}')
                flags = frame.secid.isin(marked.secid)
                changed = int((flags != frame.st).fillna(True).sum()) if 'st' in frame else len(frame)
                changes = _changes(frame, flags, marked)
                if changed or not pd.api.types.is_bool_dtype(frame.st):
                    expected = frame.assign(st=flags)
                    if _digest(path) != before:
                        raise MaintenanceYield(f'Daily Universe changed during repair: {item}')
                    book.publish(expected, 'universe', name, date, guard=False)
                    pd.testing.assert_frame_equal(Load.df(path, missing_ok=False), expected, check_exact=True)
                book.mark('daily', item, dict(source=source, original=before, output=_digest(path),
                                              rows=len(frame), changed=changed, excluded=int(flags.sum()),
                                              membership=changes))
        show_progress(book.guard, 'universe', done, len(items), 'files', last_completed=item)
        if done % 25 == 0 or done == len(items):
            progress(book.guard, done, f'{done}/{len(items)} Universe partitions verified')
    if _inventory(scope) != inventory:
        raise MaintenanceYield('Historical Universe inventory changed during repair')


def universe(book: Repair) -> bool:
    """Preserve historical base membership, row order and every non-ST field."""
    return _stage(book, 'universe', _daily)


def _annual_year(book: Repair, year: str, scope: set[int]) -> None:
    root = annual._root()
    with (root / 'writer.lock').open('a') as writer, (root / 'publish.lock').open('a') as publication:
        fcntl.flock(writer, fcntl.LOCK_EX)
        prior, manifest = annual._current(root)
        dates = manifest['years'][year]
        filename = f'{year}-membership.feather'
        members = Load.df(prior / filename, missing_ok=False)
        annual._validate('membership', members, dates)
        selected = members.date.isin(scope)
        if not selected.any():
            book.mark('annual', year, dict(rows=0, generation=prior.name))
            return
        # Annual membership can include warnst when its daily source does not.
        # Preserve those flags and the market panel, including off-scope days.
        targets = sorted(map(int, members.loc[selected, 'date'].unique()))
        paths = [DB.path('universe', 'top-1000', day) for day in targets]
        sources = [_digest(path) for path in paths]
        daily = pd.concat([Load.df(path, missing_ok=False).assign(date=day)
                           for day, path in zip(targets, paths, strict=True)], ignore_index=True)
        daily = daily.sort_values(['date', 'secid'], ignore_index=True)
        if daily.st.isna().any() or not pd.api.types.is_bool_dtype(daily.st):
            raise ValueError(f'Unverified daily ST exclusions in annual cache {year}')
        shared = ['date', 'secid', *(key for key in ('bse', 'lowprice', 'loser', 'warnst')
                                     if key in members and key in daily and not daily[key].isna().any())]
        pd.testing.assert_frame_equal(members.loc[selected, shared].reset_index(drop=True), daily[shared],
                                      check_exact=True)
        expected = members.copy()
        expected.loc[selected, 'st'] = daily.st.to_numpy()
        installed = prior
        if not expected.equals(members):
            book.check_space(root, int(expected.memory_usage(deep=True).sum()) + 2**20, operation=filename)
            installed = Path(mkdtemp(prefix='generation-st-', dir=root))
            for key in manifest['years']:
                for kind in annual.KINDS:
                    part = f'{key}-{kind}.feather'
                    if part != filename:
                        os.link(prior / part, installed / part)
            os.link(prior / 'manifest.json', installed / 'manifest.json')
            dfIOHandler.save_df(expected, installed / filename, compression='lz4')
            actual = Load.df(installed / filename, missing_ok=False)
            annual._validate('membership', actual, dates)
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            fcntl.flock(publication, fcntl.LOCK_EX)
            if annual._current(root) != (prior, manifest) or sources != [_digest(path) for path in paths]:
                raise MaintenanceYield(f'Annual membership source changed for {year}')
            # Daily refresh eventually removes obsolete generation-* folders.
            backup = root / f'.{book.revision}_backup' / prior.name
            backup.mkdir(parents=True, exist_ok=True)
            if not (backup / filename).exists():
                os.link(prior / filename, backup / filename)
                fsync_dir(backup)
            atomic_bytes(root / 'current', installed.name.encode())
        book.mark('annual', year, dict(rows=len(daily), prior=prior.name, generation=installed.name,
                                       output=_digest(installed / filename)))


def _months(inventory: dict[str, list[int]], scope: set[int]) -> list[tuple[PreparedUniverse, list[int]]]:
    # Only live Interim roots. Never walk model snapshots, results or old generations.
    months = []
    for root in (PATH.interim, PATH.interim / 'prepared_universe', PATH.interim / 'PreparedUniverse'):
        for name in inventory:
            store = PreparedUniverse(root, name)
            if root.is_symlink() or store.root.is_symlink() or not (store.root / 'current').is_file():
                continue
            _, meta = store.current()
            if meta is None:
                raise FileNotFoundError(store.root)
            groups: dict[int, list[int]] = defaultdict(list)
            for day in sorted(scope.intersection(map(int, meta['sources']))):
                groups[day // 100].append(day)
            months.extend((store, dates) for dates in groups.values())
    return months


def _month(book: Repair, store: PreparedUniverse, dates: list[int], item: str) -> None:
    prior, _ = store.current()
    if prior is None:
        raise FileNotFoundError(store.root)
    before = Load.df(prior / f'{dates[0] // 100}.feather', missing_ok=False)
    selected = before.loc[before.date.isin(dates)].reset_index(drop=True)
    expected = pd.concat([Load.df(DB.path('universe', store.name, day), missing_ok=False).assign(date=day)
                          for day in dates], ignore_index=True)
    pd.testing.assert_frame_equal(selected.drop(columns='st', errors='ignore'),
                                  expected.drop(columns='st'), check_exact=True)
    # Changing ST does not establish that all 90 days of announcements exist.
    # Leave the upstream revision check in prepare enabled.
    book.check_space(store.root, int(before.memory_usage(deep=True).sum()) + 2**20, operation=item)
    report = store.prepare(dates)
    loaded = store.load(dates, 'st')
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), expected, check_exact=True)
    book.mark('monthly', item, dict(prior=prior.name, generation=report['generation'], dates=dates))


def _caches(book: Repair, scope: set[int]) -> None:
    inventory = _inventory(scope)
    daily = Repair(book.db, book.guard, book.reserve, scoped=True,
                   revision=namespace(book.guard, 'universe', 'st_history_v1'))
    if daily.read('scope', 'daily') != inventory:
        raise ValueError('Universe inventory no longer matches the verified daily stage')
    receipts = daily.receipts('daily')
    for name, days in inventory.items():
        for day in days:
            key = f'{name}/{day}'
            checkpoint_item(book.guard, f'verify/{key}')
            if _digest(DB.path('universe', name, day)) != receipts[key]['output']:
                raise ValueError(f'Daily Universe changed after verification: {key}')
    years = []
    root = annual._root()
    if (root / 'current').exists():
        _, manifest = annual._current(root)
        years = sorted(year for year, dates in manifest['years'].items() if scope.intersection(dates))
    months = _months(inventory, scope)
    total = len(years) + len(months)
    show_progress(book.guard, 'caches', 0, total, 'partitions')
    for done, year in enumerate(years, 1):
        item = f'annual/{year}'
        checkpoint_item(book.guard, item)
        _annual_year(book, year, scope)
        show_progress(book.guard, 'caches', done, total, 'partitions', last_completed=item)
        progress(book.guard, done, f'{done}/{total} Universe caches verified')
    for done, (store, dates) in enumerate(months, len(years) + 1):
        item = f'{store.root.relative_to(PATH.interim)}/{dates[0] // 100}'
        checkpoint_item(book.guard, item)
        _month(book, store, dates, item)
        show_progress(book.guard, 'caches', done, total, 'partitions', last_completed=item)
        progress(book.guard, done, f'{done}/{total} Universe caches verified')


def caches(book: Repair) -> bool:
    """Refresh live membership generations without replaying any portfolio."""
    return _stage(book, 'caches', _caches)
