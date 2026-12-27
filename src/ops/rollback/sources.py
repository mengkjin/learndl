"""Validate and replay a frozen batch of canonical source-table updates."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import pandas as pd

from src.ops.scheduling.rollback_control import RollbackWindow
from src.data.download.other_source.rcquant.bar_min import SEC_PERIODS, MinDataType, src_key
from src.data.download.tushare import TushareDataDownloader
from src.data.download.tushare.basic import TSBackUpDataTransform
from src.data.download.tushare.basic.financial_store import financial_issuer_aliases, record_snapshot
from src.data.download.tushare.task.t04_index import IndexDaily, ZXIndexDaily
from src.data.loader.financial_data import BalanceSheetAccess, CashFlowAccess, IncomeStatementAccess
from src.data.util.prices.adjusted import atomic_frame
from src.proj import CALENDAR, DB
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.vendor_versions import observed_rows
from src.shared.file_ops import fsync_dir, real_tree

from .transaction import RollbackStage

__all__ = ['FrozenSources', 'read_sources', 'tushare_backup_stage']

_ZX_DAILY = f'{ZXIndexDaily.DB_SRC}/{ZXIndexDaily.DB_KEY}'
_FINANCIAL_AXES = {access.SINGLE_TYPE: access.ANN_DATA_COL
                   for access in (BalanceSheetAccess, CashFlowAccess, IncomeStatementAccess)}
_DAILY = frozenset(('trade/day', 'trade/day_val', 'trade/day_moneyflow', 'trade/day_limit'))
_DAILY_FIELDS = {
    'trade/day_val': {'close', 'circ_mv', 'total_mv', 'float_share'},
    'trade/day_moneyflow': {
        'buy_elg_vol', 'buy_lg_vol',
        *(f'{side}_{size}_amount' for side in ('buy', 'sell') for size in ('sm', 'md', 'lg', 'elg')),
    },
    'trade/day_limit': {'up_limit', 'down_limit'},
}
_MINUTES = frozenset(
    f'trade/{src_key(asset, length)}'
    for asset in MinDataType
    for length in (SEC_PERIODS if asset == MinDataType.SEC else (1,))
)


@dataclass(frozen=True)
class _Table:
    partition: str
    observation: str | None = None


def _tables() -> dict[str, _Table]:
    result = {}
    for fetcher in TushareDataDownloader.iter_fetchers():
        if (fetcher.DB_SRC, fetcher.DB_KEY) == (IndexDaily.DB_SRC, IndexDaily.DB_KEY):
            result.update({f'index_daily/{key}': _Table('series', 'trade_date') for key in IndexDaily.TARGET_INDEX})
        else:
            source = fetcher.DB_SRC
            kind = fetcher.DB_TYPE
            observation = None
            if kind in ('fina', 'fundport'):
                observation = _FINANCIAL_AXES.get(fetcher.DB_KEY, 'ann_date')
                if fetcher.DB_KEY == 'disclosure':
                    observation = 'actual_date'
            result[f'{source}/{fetcher.DB_KEY}'] = _Table(kind, observation)
    result.update({table: _Table('date') for table in _MINUTES})
    return result


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _report_period(frame: pd.DataFrame, date: int) -> pd.DataFrame:
    period = frame.get('end_date', pd.Series(str(date), index=frame.index, dtype='string'))
    return frame.assign(end_date=period.astype('string').str.removesuffix('.0'))


@dataclass(frozen=True)
class _SourceFile:
    table: str
    date: int | None
    source: Path
    digest: str
    target: Path
    policy: _Table

    def load(self) -> pd.DataFrame:
        if not self.source.is_file() or _digest(self.source) != self.digest:
            raise ValueError(f'Frozen source file changed: {self.source}')
        frame = pd.read_feather(self.source)
        if frame.empty or not frame.columns.is_unique:
            raise ValueError(f'Frozen source has no usable rows: {self.source}')
        if self.table in _DAILY:
            fields = _DAILY_FIELDS.get(self.table, set()) | {'secid'}
            if not fields.issubset(frame) or frame['secid'].isna().any() or not frame['secid'].is_unique:
                raise ValueError(f'Invalid daily source schema for {self.table} at {self.date}')
        if _digest(self.source) != self.digest:
            raise ValueError(f'Frozen source changed while being read: {self.source}')
        return frame

    def replacement(self, window: RollbackWindow) -> pd.DataFrame:
        frame = self.load()
        financial = self.table.startswith('financial/')
        if financial:
            frame = observed_rows(frame)
        column = self.policy.observation
        if self.policy.partition in ('date', 'rolling'):
            date = self.date
            if date is None:
                raise ValueError(f'{self.table} requires a dated partition')
            for date_column in ('date', 'trade_date', 'report_date'):
                if date_column in frame and not pd.to_numeric(frame[date_column], errors='raise').eq(date).all():
                    raise ValueError(f'{self.table} has rows outside partition {date}')
        if column is None:
            if self.table == 'information/description':
                self._check_listing_dates(frame, window)
            return frame
        if column not in frame:
            raise ValueError(f'{self.table} requires its {column} observation axis for rollback')
        first = window.source_start if self.policy.partition == 'series' else int(CALENDAR.cd(window.trusted, 1))
        observations = pd.to_numeric(frame[column], errors='raise')
        if not observations.between(first, window.cutoff).all():
            raise ValueError(f'{self.table} replacement includes observations outside the correction window')
        stored = pd.read_feather(self.target) if self.target.is_file() else frame.iloc[:0]
        if financial and self.date is not None and ('end_date' in stored or 'end_date' in frame):
            stored, frame = _report_period(stored, self.date), _report_period(frame, self.date)
        old = observed_rows(stored) if financial else stored
        if column not in old:
            raise ValueError(f'{self.table} is missing its historical {column} observation axis')
        in_scope = pd.to_numeric(old[column], errors='raise').between(first, window.cutoff)
        result = pd.concat([old.loc[~in_scope], frame], ignore_index=True)
        if financial:
            saved = record_snapshot(self.table.split('/')[1], stored, result, pd.Timestamp.now(tz='UTC'),
                                    financial_issuer_aliases(),
                                    confirmed_scope=(column, first, window.cutoff), report_period=self.date)
            return stored if saved is None else saved.rows
        if self.policy.partition == 'series':
            result = result.sort_values(column, ignore_index=True)
        return result


    def _check_listing_dates(self, frame: pd.DataFrame, window: RollbackWindow) -> None:
        """Reject changes that need a wider historical rebuild before publishing any source."""
        keys = ['secid', 'list_dt', 'delist_dt']
        if not self.target.is_file():
            raise ValueError('Listing metadata needs an existing description baseline for rollback')
        old = pd.read_feather(self.target)
        if any(not set(keys).issubset(table.columns) or table['secid'].isna().any()
               or not table['secid'].is_unique for table in (old, frame)):
            raise ValueError('Invalid description identity or listing dates for rollback')
        before, after = (table.set_index('secid').sort_index() for table in (old, frame))
        if not before.index.equals(after.index):
            raise ValueError('Description adds or removes securities; use a separate historical rebuild')
        for field in keys[1:]:
            original, corrected = (pd.to_numeric(table[field], errors='raise') for table in (before, after))
            changed = original.ne(corrected).fillna(True)
            if not (original[changed].between(window.source_start, window.cutoff).fillna(False).all()
                    and corrected[changed].between(window.source_start, window.cutoff).fillna(False).all()):
                raise ValueError(f'Description changes {field} outside the rollback window')


@dataclass(frozen=True)
class FrozenSources:
    """One source revision, shared by preflight, publication and crash recovery."""

    window: RollbackWindow
    fingerprint: str
    files: tuple[_SourceFile, ...]

    def quotes(self) -> Mapping[int, pd.DataFrame]:
        return {item.date: item.load() for item in self.files
                if item.table == 'trade/day' and item.date is not None}

    def verify_listing_scope(self) -> None:
        """Recheck the current baseline after acquiring the rollback writer lease."""
        for item in self.files:
            if item.table == 'information/description':
                item.replacement(self.window)

    def stage(self) -> RollbackStage:
        files = tuple(item for item in self.files if item.table != 'trade/day')
        window = self.window
        zx_files = tuple(item for item in files if item.table == _ZX_DAILY)
        zx_dates = {item.date for item in zx_files}
        industries = {}
        if zx_files:
            rows = pd.concat([item.load() for item in zx_files], ignore_index=True)
            if (not {'ts_code', 'trade_date'}.issubset(rows) or rows['ts_code'].isna().any()
                    or rows.duplicated(['ts_code', 'trade_date']).any()):
                raise ValueError('Invalid CITIC industry quote partitions')
            codes = set(rows['ts_code']) | {path.stem for path in DBPath.Parent('index_daily').glob('*.CI.feather')}
            for code in sorted(codes):
                if not code.endswith('.CI') or not code.removesuffix('.CI').removeprefix('CI').isdigit():
                    raise ValueError(f'Invalid CITIC industry index code: {code}')
                frame = rows.loc[rows['ts_code'].eq(code)]
                industries[DB.path('index_daily', code)] = frame.sort_values('trade_date', ignore_index=True)

        def industry_result(path: Path, fresh: pd.DataFrame) -> pd.DataFrame:
            if not path.is_file():
                return fresh
            old = pd.read_feather(path)
            kept = old.loc[~pd.to_numeric(old['trade_date'], errors='raise').isin(zx_dates)]
            return pd.concat([kept, fresh], ignore_index=True).sort_values('trade_date', ignore_index=True)

        def write() -> None:
            for item in files:
                source, key = item.table.split('/')
                replacement = item.replacement(window)
                atomic_frame(replacement, item.target)
                DBPath(source, key).clear_date_cache()
            for path, fresh in industries.items():
                atomic_frame(industry_result(path, fresh), path)

        def verify() -> None:
            for item in files:
                pd.testing.assert_frame_equal(
                    pd.read_feather(item.target), item.replacement(window), check_dtype=False,
                )

            for path, fresh in industries.items():
                actual = pd.read_feather(path)
                pd.testing.assert_frame_equal(actual, industry_result(path, fresh), check_dtype=False)

        outputs = tuple(item.target for item in files) + tuple(industries)
        return RollbackStage('source-tables', outputs, write, verify, input_fingerprint=self.fingerprint)


def tushare_backup_stage(window: RollbackWindow) -> RollbackStage:
    """Retire fallbacks for repaired sessions so daily ingestion keeps their new source."""
    fallback = TSBackUpDataTransform()
    paths = tuple(
        path
        for day in CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)
        for path in (
            fallback.path_record(int(day)),
            *(fallback.db_path_backed(int(day), key) for key in fallback.DB_KEYS),
            *(fallback.db_path_backed_old(int(day), key) for key in fallback.DB_KEYS),
        )
    )

    def write() -> None:
        for path in paths:
            if path.is_file():
                path.unlink()
                fsync_dir(path.parent)

    def verify() -> None:
        if any(path.exists() for path in paths):
            raise ValueError('A superseded Tushare fallback is still active')

    return RollbackStage('source-backup-invalidation', paths, write, verify, removals=paths)


def read_sources(directory: Path, window: RollbackWindow) -> FrozenSources:
    """Check registered coverage and content before replacing any source table."""
    if not directory.is_absolute() or '..' in directory.parts or real_tree(directory) != directory:
        raise ValueError('The rollback source directory must be an absolute real path')
    manifest_path = directory / 'manifest.json'
    if real_tree(manifest_path) != manifest_path:
        raise ValueError('The frozen source manifest must be a real file')
    manifest = manifest_path.read_bytes()
    doc = json.loads(manifest)
    if (doc.get('version'), doc.get('trusted'), doc.get('cutoff')) != (1, window.trusted, window.cutoff):
        raise ValueError('Frozen sources do not match the trusted day and cutoff')
    tables = _tables()
    retained = set(doc['retained'])
    files = {}
    trading = set(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    for entry in doc['files']:
        table, date = entry['table'], entry['date']
        if table not in tables or table in retained or (table, date) in files:
            raise ValueError(f'Unknown or repeated frozen source: {table} {date}')
        src, key = table.split('/')
        if (date is None) != DBPath.ByName(src):
            raise ValueError(f'Incorrect partition identity for {table}')
        if date is not None:
            if type(date) is not int or not 19000101 <= date <= 99991231:
                raise ValueError(f'Invalid source partition date for {table}')
            if tables[table].partition in ('date', 'rolling') and date not in trading:
                calendar_table = table in ('analyst/report', 'membership/concept')
                if not calendar_table or not window.trusted < date <= window.cutoff:
                    raise ValueError(f'Source partition is outside the rollback sessions: {table} {date}')
        if table == 'information/calendar':
            raise ValueError('A frozen rollback cannot replace its own trading calendar')
        relative = Path(entry['file'])
        path = directory / relative
        if (relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(directory / 'files')
                or path.suffix != '.feather' or real_tree(path) != path):
            raise ValueError(f'Invalid frozen source file: {relative}')
        target = DB.path(src, key, date)
        if path == target:
            raise ValueError('Frozen source files must be separate from their live tables')
        item = _SourceFile(table, date, path, entry['sha256'], target, tables[table])
        if table == 'trade/day':
            item.load()
        else:
            replacement = item.replacement(window)
            if table == 'information/zx_industry' and target.is_file():
                current = pd.read_feather(target, columns=['l1_code'])
                if set(current['l1_code'].dropna()) != set(replacement['l1_code'].dropna()):
                    raise ValueError('CITIC level-one index coverage changes require an industry history rebuild')
        files[table, date] = item
    covered = {table for table, _ in files}
    if unknown := retained - tables.keys():
        raise ValueError(f'Unknown retained source tables: {sorted(unknown)}')
    if missing := tables.keys() - (covered | retained):
        raise ValueError(f'Incomplete frozen source inventory: {sorted(missing)}')
    if {item.source for item in files.values()} & {item.target for item in files.values()}:
        raise ValueError('A frozen source file overlaps a live table')
    for table in _DAILY:
        if {date for name, date in files if name == table} != trading:
            raise ValueError(f'{table} must cover every corrected trading session')
    return FrozenSources(window, sha256(manifest).hexdigest(),
                         tuple(files[key] for key in sorted(files, key=lambda key: (key[0], key[1] or 0))))
