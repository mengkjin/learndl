"""Inventory, publish and recover the v0.8.20 host-local physical migration."""
from __future__ import annotations

import csv
import io
import os
import shutil
import sqlite3
import stat
import tarfile
from collections.abc import Iterator
from contextlib import closing
from copy import copy
from hashlib import file_digest
from pathlib import Path
from time import monotonic
from typing import Literal

import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pyarrow.parquet as parquet

from src.ops.version_patch import Context
from src.proj.db.basic.const import DB_BY_DATE, DB_BY_NAME, LEGACY_DB_SOURCES, RETIRED_DB_SOURCES, TAR_SUFFIXES
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.table_schema import TableSchemaError, table_plan
from src.proj.log import Logger
from src.shared.file_ops import atomic_json, fsync_dir, real_tree

__all__ = ['apply', 'recover', 'restore_one', 'scan', 'verify']

TABLE_SUFFIXES = {'.feather', '.arrow', '.ipc', '.parquet'}
ArchiveMode = Literal['w', 'w:gz', 'w:bz2', 'w:xz']
ARCHIVE_MODES: dict[str, ArchiveMode] = {'.tar': 'w', '.tar.gz': 'w:gz', '.tar.bz2': 'w:bz2', '.tar.xz': 'w:xz'}
STATE = 'flat-tables-0.8.20'
BATCH = 64
BATCH_BYTES = 512 * 1024**2
RESERVE = 128 * 1024**2
MINUTE_KEYS = {
    'min', '5min', '10min', '15min', '30min', '60min', 'cb_min', 'etf_min', 'fut_min',
}
DB_SOURCES = {*DB_BY_DATE, *DB_BY_NAME, *LEGACY_DB_SOURCES, *RETIRED_DB_SOURCES}
EXPORTS = {
    'factor_model_port', 'factor_stats_daily', 'factor_stats_weekly', 'hidden_feature',
    'market_factor', 'model_prediction', 'pooling_weight', 'stock_factor', 'trading_portfolio', 'universe',
}
SCHEMA = """
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY, identity TEXT NOT NULL, size INTEGER NOT NULL,
        status TEXT NOT NULL, reason TEXT NOT NULL,
        backup TEXT, original TEXT, result TEXT, rows INTEGER, fields TEXT, scanned INTEGER NOT NULL
    );
    CREATE INDEX IF NOT EXISTS files_status ON files(status, path);
"""


def _log(message: str) -> None:
    Logger.stdout(f'Storage 0.8.20: {message}', vb_level=0, flush=True)


class Progress:
    def __init__(self, stage: str, total: int | None = None):
        self.stage = stage
        self.total = total
        self.last = monotonic() - 15

    def update(self, count: int, path: str) -> None:
        if monotonic() - self.last >= 15:
            total = f'/{self.total:,}' if self.total is not None else ''
            _log(f'{self.stage} {count:,}{total} {path}')
            self.last = monotonic()


def _state(ctx: Context) -> Path:
    # Keep resume state beside the runner ledger, whose attempts have separate backup paths.
    return ctx.backup_dir.parent.parent.parent / STATE


def _prepare_state(root: Path, state: Path) -> sqlite3.Connection:
    if state.is_relative_to(root):
        raise ValueError('Migration state must be outside the scanned data root')
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    db = sqlite3.connect(state / 'inventory.sqlite3')
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES ('root', ?)", (str(root),))
    if db.execute("SELECT value FROM meta WHERE key='root'").fetchone()[0] != str(root):
        db.close()
        raise ValueError('Storage migration journal belongs to a different data root')
    return db


def _identity(path: Path) -> tuple[str, int]:
    info = path.lstat()
    token = ':'.join(map(str, (
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
    )))
    return token, info.st_size


def _sha(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _assert_identity(path: Path, expected: str) -> None:
    if _identity(path)[0] != expected:
        raise RuntimeError(f'Source changed since preflight: {path}')


def _archive_mode(path: Path) -> ArchiveMode | None:
    return next((mode for suffix, mode in ARCHIVE_MODES.items() if path.name.endswith(suffix)), None)


def _relative_tables(root: Path) -> Iterator[tuple[Path, str | None]]:
    def fail(error: OSError) -> None:
        raise error

    if not root.exists():
        return
    for directory, dirs, names in os.walk(root, followlinks=False, onerror=fail):
        folder = Path(directory)
        dirs.sort()
        for name in dirs.copy():
            if (folder / name).is_symlink():
                dirs.remove(name)
                yield (folder / name).relative_to(root), 'symbolic link subtree'
        for name in sorted(names):
            path = folder / name
            if path.suffix.lower() in TABLE_SUFFIXES or path.name.endswith(TAR_SUFFIXES):
                yield path.relative_to(root), 'symbolic link' if path.is_symlink() else None


def _protected(path: Path, archive: bool) -> str | None:
    parts = path.parts
    if any(part.startswith('.') for part in parts):
        return 'hidden snapshot, receipt or working directory'
    if parts[:2] == ('Export', 'factor_model_account'):
        return None if archive else 'unrecognized account artifact'
    if archive:
        return 'archive outside the DB table archive protocol'
    if len(parts) >= 3 and parts[0] == 'DataBase' and parts[1].removeprefix('DB_') in DB_SOURCES:
        if parts[1] in ('DB_financial', 'DB_financial_ts'):
            return 'financial history, frozen source identities and patch receipts'
        if parts[1] in ('DB_trade', 'DB_trade_ts') and parts[2] in MINUTE_KEYS:
            return 'active minute storage and digest-bound RCQuant recovery'
        return None
    if len(parts) >= 3 and parts[0] == 'Export' and parts[1] in EXPORTS:
        if parts[1] == 'hidden_feature' and parts[2] != 'gru_day_V0':
            return 'unrecognized historical hidden feature snapshot'
        return None
    if parts[:3] == ('Miscellaneous', 'Rcquant', 'seclist'):
        return None
    if parts[:2] == ('Interim', 'DataBlock') and len(parts) == 3:
        return None
    return 'cache, snapshot or unclassified data location'


def _read_table(path: Path) -> pa.Table:
    if path.suffix.lower() == '.parquet':
        return parquet.ParquetFile(path).read()
    if path.suffix.lower() in {'.ipc', '.arrow'}:
        with pa.memory_map(str(path)) as stream:
            return ipc.open_file(stream).read_all()
    return feather.read_table(path, memory_map=True)


def _read_schema(path: Path) -> pa.Schema:
    if path.suffix.lower() == '.parquet':
        return parquet.read_schema(path)
    with pa.memory_map(str(path)) as stream:
        try:
            return ipc.open_file(stream).schema
        except pa.ArrowInvalid:
            if path.suffix.lower() != '.feather':
                raise
    # Feather v1 has no IPC file footer or stored pandas index metadata.
    return feather.read_table(path, memory_map=True).schema


def _tar_table(stream, member: tarfile.TarInfo) -> pa.Table:
    reader = stream.extractfile(member)
    if reader is None:
        raise TableSchemaError(f'Table member is not a regular file: {member.name}')
    with reader:
        return feather.read_table(io.BytesIO(reader.read()))


def _tar_members(stream) -> Iterator[tarfile.TarInfo]:
    seen: set[str] = set()
    for member in stream:
        if member.name in seen or not member.isfile():
            raise TableSchemaError(f'Unexpected TAR member: {member.name}')
        seen.add(member.name)
        yield member


def _archive_changed(path: Path, relative: Path) -> bool:
    if _archive_mode(path) is None:
        raise TableSchemaError('Archive compression is unsupported by this host interpreter')
    changed = False
    with tarfile.open(path, 'r:*') as stream:
        for member in _tar_members(stream):
            if member.name != 'meta.json':
                table = _tar_table(stream, member)
                plan = table_plan(table.schema, path=relative / member.name)
                changed |= plan.changed
    return changed


def _classify(path: Path, relative: Path, excluded: str | None) -> tuple[str, int, str, str]:
    identity, size = _identity(path)
    archive = path.name.endswith(TAR_SUFFIXES)
    protected = excluded or _protected(relative, archive)
    if excluded or not stat.S_ISREG(path.lstat().st_mode):
        return identity, size, 'protected', protected or 'non-regular file'
    if archive and protected:
        return identity, size, 'protected', protected
    try:
        if archive:
            changed = _archive_changed(path, relative)
        else:
            schema = _read_schema(path)
            plan = table_plan(schema, path=relative)
            changed = plan.changed
            if not protected:
                if (plan.covariance or plan.portfolio_rowid or plan.ranges or plan.duplicates
                        or (plan.rowids and plan.partition_date is not None)):
                    plan.apply(_read_table(path))
                elif plan.partition_date is not None:
                    # Most dated sellside files need only one projected array to
                    # confirm that their original date matches the file partition.
                    field = plan.source_fields[plan.schema.get_field_index('date')]
                    suffix = path.suffix.lower()
                    if suffix == '.parquet':
                        date = parquet.ParquetFile(path).read(columns=[field])[field]
                    else:
                        date = feather.read_table(path, columns=[field], memory_map=True)[field]
                    if date.null_count or any(value != plan.partition_date for value in date.unique().to_pylist()):
                        raise TableSchemaError(f'Explicit date disagrees with partition {plan.partition_date}')
    except (TableSchemaError, pa.ArrowException, tarfile.TarError) as exc:
        return identity, size, 'protected' if protected else 'unresolved', f'{protected}: {exc}' if protected else str(exc)
    except OSError as exc:
        if exc.errno is not None:
            raise
        return identity, size, 'protected' if protected else 'unresolved', str(exc)
    _assert_identity(path, identity)
    if not changed:
        return identity, size, 'clean', ''
    if protected or path.stat().st_nlink != 1:
        return identity, size, 'protected', protected or 'hard-linked evidence'
    return identity, size, 'planned', 'legacy physical layout'


def _inventory(root: Path, db: sqlite3.Connection, attempt: str | None = None) -> None:
    frozen = db.execute("SELECT value FROM meta WHERE key='inventory_complete'").fetchone()
    if attempt is not None and frozen is not None and frozen[0] == attempt:
        _log('preflight resumed from frozen inventory')
        return
    _log(f'preflight scanning Feather, IPC, Parquet and table archives under {root}')
    progress = Progress('preflight')
    with db:
        db.execute("""INSERT INTO meta VALUES ('scan', '1')
                      ON CONFLICT(key) DO UPDATE SET value=cast(value AS INTEGER)+1""")
    generation = int(db.execute("SELECT value FROM meta WHERE key='scan'").fetchone()[0])
    for count, (relative, excluded) in enumerate(_relative_tables(root), 1):
        key = relative.as_posix()
        path = root / relative
        progress.update(count, key)
        known = db.execute('SELECT identity,status FROM files WHERE path=?', (key,)).fetchone()
        identity = _identity(path)[0]
        if known is not None and (known['identity'] == identity or known['status'] in ('prepared','migrated','restoring')):
            db.execute('UPDATE files SET scanned=? WHERE path=?', (generation, key))
        else:
            facts = _classify(path, relative, excluded)
            db.execute('INSERT OR REPLACE INTO files(path,identity,size,status,reason,scanned) VALUES(?,?,?,?,?,?)',
                       (key, *facts, generation))
        if count % 2048 == 0:
            db.commit()
    with db:
        missing = db.execute("""SELECT path FROM files WHERE scanned!=?
                                AND status IN ('prepared','migrated','restoring') LIMIT 1""",
                             (generation,)).fetchone()
        if missing is not None:
            raise RuntimeError(f'Migration journal path disappeared: {missing["path"]}')
        db.execute('DELETE FROM files WHERE scanned!=?', (generation,))
        db.execute("""INSERT INTO meta VALUES ('inventory_complete', ?)
                      ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (attempt or 'readonly',))


def _space(path: Path, needed: int) -> None:
    free = shutil.disk_usage(path).free
    if free < needed + RESERVE:
        raise OSError(f'Insufficient filesystem space at {path}: {free:,} bytes free, '
                      f'{needed + RESERVE:,} bytes required including reserve')


def _check_space(root: Path, backup: Path, db: sqlite3.Connection) -> None:
    count, size = db.execute(
        "SELECT count(*), coalesce(sum(size),0) FROM files WHERE status='planned'",
    ).fetchone()
    if count:
        backup_need = size + 4096 * count
        backup_device = str(backup.stat().st_dev)
        checked_backup = False
        devices = db.execute("""SELECT substr(identity,1,instr(identity,':')-1), min(path), max(size)
                                FROM files WHERE status='planned' GROUP BY 1""")
        for device, relative, largest in devices:
            staged = 2 * max(BATCH_BYTES, largest) + BATCH * 1024**2
            if device == backup_device:
                _space(backup, staged + backup_need)
                checked_backup = True
            else:
                _space((root / relative).parent, staged)
        if not checked_backup:
            _space(backup, backup_need)
    _log(f'preflight found {count:,} new candidates, {size:,} original bytes to back up')


def _pending(path: Path) -> Path:
    return path.with_name(f'.{path.name}.{STATE}.pending')


def _atomic_copy(source: Path, target: Path, expected: str) -> None:
    missing_parents = []
    parent = target.parent
    while not parent.exists():
        missing_parents.append(parent)
        parent = parent.parent
    for parent in reversed(missing_parents):
        parent.mkdir(exist_ok=True)
        fsync_dir(parent.parent)
    temporary = _pending(target)
    temporary.unlink(missing_ok=True)
    try:
        shutil.copy2(source, temporary)
        _sync(temporary)
        if _sha(temporary) != expected:
            raise RuntimeError(f'Backup copy differs from its source: {source}')
        os.replace(temporary, target)
        fsync_dir(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _sync(path: Path) -> None:
    with path.open('rb') as stream:
        os.fsync(stream.fileno())


def _equal(expected: pa.Table, actual: pa.Table, path: Path) -> None:
    if not expected.schema.equals(actual.schema, check_metadata=True) or len(expected) != len(actual):
        raise RuntimeError(f'Readback schema or row count differs: {path}')
    for field, before, after in zip(expected.schema, expected.columns, actual.columns, strict=True):
        if pa.types.is_floating(field.type):
            # Compare float bits, preserving signed zero, NaN payloads and null masks.
            bit_type = {16: pa.uint16, 32: pa.uint32, 64: pa.uint64}[field.type.bit_width]()
            before = pa.chunked_array([chunk.view(bit_type) for chunk in before.chunks], type=bit_type)
            after = pa.chunked_array([chunk.view(bit_type) for chunk in after.chunks], type=bit_type)
        if not before.equals(after):
            raise RuntimeError(f'Readback values or nulls differ in {field.name}: {path}')


def _write_archive(source: Path, target: Path, relative: Path) -> tuple[int, str]:
    rows = 0
    columns = []
    mode = _archive_mode(source)
    if mode is None:
        raise TableSchemaError(f'Unsupported archive compression: {source}')
    with (
        tarfile.open(source, 'r:*') as before,
        tarfile.open(target, mode, pax_headers=dict(before.pax_headers)) as after,
    ):
        for member in _tar_members(before):
            if member.name == 'meta.json':
                reader = before.extractfile(member)
                if reader is None:
                    raise TableSchemaError('Missing account archive metadata content')
                with reader:
                    after.addfile(member, reader)
                continue
            table = _tar_table(before, member)
            plan = table_plan(table.schema, path=relative / member.name)
            expected = plan.apply(table)
            rows += len(expected)
            columns.extend(expected.column_names)
            if not plan.changed:
                reader = before.extractfile(member)
                if reader is None:
                    raise TableSchemaError(f'Missing account archive member: {member.name}')
                with reader:
                    after.addfile(member, reader)
                continue
            payload = io.BytesIO()
            feather.write_feather(expected, payload, compression='lz4')
            info = copy(member)
            info.size = payload.tell()
            info.pax_headers = {key: value for key, value in member.pax_headers.items() if key != 'size'}
            payload.seek(0)
            after.addfile(info, payload)
    with tarfile.open(source, 'r:*') as before, tarfile.open(target, 'r:*') as after:
        pairs = zip(_tar_members(before), _tar_members(after), strict=True)
        for old, new in pairs:
            mapping = (old.name, old.uid, old.gid, old.mode, old.mtime, old.type, old.uname, old.gname)
            if mapping != (new.name, new.uid, new.gid, new.mode, new.mtime, new.type, new.uname, new.gname):
                raise RuntimeError(f'TAR member metadata changed: {source}/{old.name}')
            if ({key: value for key, value in old.pax_headers.items() if key != 'size'}
                    != {key: value for key, value in new.pax_headers.items() if key != 'size'}):
                raise RuntimeError(f'TAR extended member metadata changed: {source}/{old.name}')
            if old.name == 'meta.json':
                old_meta = before.extractfile(old)
                new_meta = after.extractfile(new)
                if old_meta is None or new_meta is None:
                    raise RuntimeError(f'TAR archive metadata missing: {source}')
                with old_meta, new_meta:
                    if old_meta.read() != new_meta.read():
                        raise RuntimeError(f'TAR archive metadata changed: {source}')
            else:
                table = _tar_table(before, old)
                expected = table_plan(table.schema, path=relative / old.name).apply(table)
                _equal(expected, _tar_table(after, new), source / old.name)
    return rows, ','.join(columns)


def _write_table(source: Path, target: Path, relative: Path) -> tuple[int, str]:
    table = _read_table(source)
    plan = table_plan(table.schema, path=relative)
    if not plan.changed:
        raise RuntimeError(f'Planned table already changed: {source}')
    expected = plan.apply(table)
    _space(source.parent, max(source.stat().st_size, expected.nbytes * 2) + 1024**2)
    if source.suffix.lower() == '.parquet':
        parquet.write_table(expected, target, compression='zstd')
        actual = parquet.ParquetFile(target).read()
    else:
        feather.write_feather(expected, target, compression='lz4')
        actual = feather.read_table(target, memory_map=True)
    _equal(expected, actual, source)
    return len(expected), ','.join(f'{field.name}:{field.type}' for field in expected.schema)


def _prepare(root: Path, backups: Path, row: sqlite3.Row) -> tuple[str, str, str, int, str]:
    relative = Path(row['path'])
    path = real_tree(root / relative)
    backup = real_tree(backups / 'originals' / relative)
    temporary = _pending(path)
    with output_lock(path):
        _assert_identity(path, row['identity'])
        if path.stat().st_nlink != 1:
            raise RuntimeError(f'Source acquired a hard link since preflight: {path}')
        temporary.unlink(missing_ok=True)
        try:
            original = _sha(path)
            _space(backups, row['size'] + 4096)
            is_archive = _archive_mode(path) is not None
            if is_archive:
                _space(path.parent, 2 * row['size'] + 1024**2)
            writer = _write_archive if is_archive else _write_table
            rows, fields = writer(path, temporary, relative)
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
            _sync(temporary)
            fsync_dir(temporary.parent)
            if backup.exists():
                if _sha(backup) != original:
                    raise RuntimeError(f'Existing attempt backup has different content: {backup}')
            else:
                _atomic_copy(path, backup, original)
            result = _sha(temporary)
            _assert_identity(path, row['identity'])
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return str(backup), original, result, rows, fields


def _publish(path: Path, row: sqlite3.Row) -> str:
    backup = real_tree(row['backup'])
    pending = _pending(path)
    with output_lock(path):
        token = _identity(path)[0]
        digest = _sha(path)
        if digest == row['result']:
            if _sha(backup) != row['original']:
                raise RuntimeError(f'Interrupted publication lacks its original backup: {path}')
            pending.unlink(missing_ok=True)
            fsync_dir(path.parent)
            return token
        if token != row['identity'] or digest != row['original']:
            raise RuntimeError(f'Concurrent modification refused: {path}')
        if _sha(backup) != row['original'] or _sha(pending) != row['result']:
            raise RuntimeError(f'Backup or validated staged table differs: {path}')
        _assert_identity(path, token)
        os.replace(pending, path)
        fsync_dir(path.parent)
        if _sha(path) != row['result']:
            raise RuntimeError(f'Published data differs from validated staged data: {path}')
        return _identity(path)[0]


def _execute(root: Path, db: sqlite3.Connection, backups: Path) -> None:
    count = db.execute("SELECT count(*) FROM files WHERE status IN ('planned','prepared','migrated')").fetchone()[0]
    done = db.execute("SELECT count(*) FROM files WHERE status='migrated'").fetchone()[0]
    _log(f'publication starting or resuming at {done:,}/{count:,}')
    progress = Progress('publication', count)
    while True:
        prepared = db.execute(
            "SELECT * FROM files WHERE status='prepared' ORDER BY path LIMIT ?", (BATCH,),
        ).fetchall()
        if not prepared:
            candidates = db.execute(
                "SELECT * FROM files WHERE status='planned' ORDER BY path LIMIT ?", (BATCH,),
            )
            plan = []
            source_bytes = 0
            for candidate in candidates:
                source_bytes += candidate['size']
                if plan and source_bytes > BATCH_BYTES:
                    break
                plan.append(candidate)
            if not plan:
                return
            # Publish the durable hash and backup receipt before replacing any original.
            with db:
                for index, row in enumerate(plan, 1):
                    progress.update(done, f'preparing batch {index}/{len(plan)}: {row["path"]}')
                    try:
                        receipt = _prepare(root, backups, row)
                    except TableSchemaError as exc:
                        db.execute("UPDATE files SET status='unresolved',reason=? WHERE path=?",
                                   (str(exc), row['path']))
                        continue
                    db.execute("""UPDATE files SET status='prepared',backup=?,original=?,result=?,rows=?,fields=?
                                  WHERE path=?""", (*receipt, row['path']))
            continue
        with db:
            for row in prepared:
                progress.update(done, f'replacing {row["path"]}')
                identity = _publish(real_tree(root / row['path']), row)
                db.execute("UPDATE files SET status='migrated',identity=? WHERE path=?", (identity, row['path']))
                done += 1


def _report(root: Path, db: sqlite3.Connection, directory: Path, inventory: Path) -> dict[str, int]:
    counts = dict(db.execute('SELECT status, count(*) FROM files GROUP BY status').fetchall())
    retired = dict(db.execute("""SELECT status, count(*) FROM files WHERE
        path GLOB 'DataBase/DB_trade_js/*' OR path GLOB 'DataBase/DB_labels_js/*'
        OR path GLOB 'DataBase/DB_benchmark_js/*' OR path GLOB 'DataBase/DB_information_js/*'
        GROUP BY status""").fetchall())
    original_bytes = db.execute(
        "SELECT coalesce(sum(size),0) FROM files WHERE status IN ('planned','prepared','migrated')",
    ).fetchone()[0]
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / 'storage-exceptions.csv'
    with _pending(report).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('path', 'status', 'reason'))
        writer.writerows(db.execute(
            "SELECT path,status,reason FROM files WHERE status IN ('protected','unresolved') ORDER BY path",
        ))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(_pending(report), report)
    atomic_json(directory / 'storage-summary.json', dict(root=str(root), inventory=str(inventory), counts=counts,
                                                        retired=retired, original_bytes=original_bytes))
    return counts


def scan(root: Path, state: Path) -> dict[str, int]:
    """Inspect live physical schemas read-only and put the independent report outside the data root."""
    root = real_tree(root)
    state = real_tree(state)
    if state.is_relative_to(root):
        raise ValueError('Storage preflight report must be outside the data root')
    with output_lock(state / 'inventory.sqlite3'), closing(_prepare_state(root, state)) as db:
        _inventory(root, db)
        return _report(root, db, state, state / 'inventory.sqlite3')


def apply(root: Path, ctx: Context) -> None:
    """Resume the host's frozen plan and publish only verified, backed-up files."""
    root = real_tree(root)
    state = real_tree(_state(ctx))
    with output_lock(state / 'inventory.sqlite3'), closing(_prepare_state(root, state)) as db:
        try:
            _inventory(root, db, ctx.log_path.parent.name)
            _check_space(root, ctx.backup_dir, db)
            _execute(root, db, ctx.backup_dir)
        finally:
            counts = _report(root, db, ctx.backup_dir, state / 'inventory.sqlite3')
            _log(f'publication report {counts}: {ctx.backup_dir / "storage-exceptions.csv"}')


def verify(root: Path, ctx: Context) -> bool:
    """Reconcile every inventory item and check both digests for each publication."""
    root = real_tree(root)
    state = real_tree(_state(ctx))
    with output_lock(state / 'inventory.sqlite3'), closing(_prepare_state(root, state)) as db:
        if not db.execute("SELECT 1 FROM meta WHERE key='inventory_complete'").fetchone():
            raise RuntimeError('Storage preflight did not finish')
        total = db.execute('SELECT count(*) FROM files').fetchone()[0]
        _log(f'verifying {total:,} inventoried paths and recorded backups')
        progress = Progress('verify', total)
        seen = 0
        for relative, _ in _relative_tables(root):
            row = db.execute('SELECT * FROM files WHERE path=?', (relative.as_posix(),)).fetchone()
            if row is None:
                raise RuntimeError(f'Path appeared after storage preflight: {relative}')
            seen += 1
            progress.update(seen, row['path'])
            path = root / relative
            _assert_identity(path, row['identity'])
            if row['status'] == 'migrated':
                if _sha(path) != row['result'] or _sha(Path(row['backup'])) != row['original']:
                    raise RuntimeError(f'Migrated file or backup changed: {path}')
                _assert_identity(path, row['identity'])
            elif row['status'] not in ('clean', 'protected', 'unresolved'):
                raise RuntimeError(f'Incomplete storage migration: {path}, {row["status"]}')
        if seen != total:
            raise RuntimeError(f'Path disappeared since storage preflight: found {seen:,}/{total:,}')
        counts = _report(root, db, ctx.backup_dir, state / 'inventory.sqlite3')
        _log(f'verified {counts}; see preserved exceptions in {ctx.backup_dir / "storage-exceptions.csv"}')
    return True


def restore_one(root: Path, state: Path, relative: Path) -> None:
    """Restore a single recorded original under exclusive maintenance and code leases."""
    root = real_tree(root)
    state = real_tree(state)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Recovery requires a data-root relative path')
    path = real_tree(root / relative)
    with output_lock(state / 'inventory.sqlite3'), closing(_prepare_state(root, state)) as db, output_lock(path):
        row = db.execute('SELECT * FROM files WHERE path=?', (relative.as_posix(),)).fetchone()
        if row is None or row['status'] not in ('prepared', 'migrated', 'restoring'):
            raise ValueError(f'No migration receipt to restore: {path}')
        backup = real_tree(row['backup'])
        if _sha(backup) != row['original']:
            raise RuntimeError(f'Original backup has changed: {backup}')
        token = _identity(path)[0]
        actual = _sha(path)
        if row['status'] == 'migrated' and token != row['identity']:
            raise RuntimeError(f'Live data changed after migration, refusing restore: {path}')
        if actual != row['result'] and not (actual == row['original'] and row['status'] in ('prepared', 'restoring')):
            raise RuntimeError(f'Live data changed after migration, refusing restore: {path}')
        with db:
            db.execute("UPDATE files SET status='restoring' WHERE path=?", (row['path'],))
        if actual == row['result']:
            _space(path.parent, backup.stat().st_size)
            _assert_identity(path, token)
            _atomic_copy(backup, path, row['original'])
        _pending(path).unlink(missing_ok=True)
        with db:
            db.execute("""UPDATE files SET status='planned',identity=?,backup=NULL,original=NULL,result=NULL
                          WHERE path=?""", (_identity(path)[0], row['path']))
        _log(f'restored original bytes: {path}')


def recover(relative: str) -> None:
    """Operator entry point for one explicitly selected original under both runner leases."""
    from src.ops.scheduling.config import runtime_dir
    from src.ops.scheduling.git_update import training_blocker
    from src.ops.scheduling.maintenance_gate import permit
    from src.ops.version_patch import code_lease, ledger_path
    from src.proj.env import PATH

    runtime = runtime_dir()
    state = ledger_path(runtime.parent).parent / STATE
    if not (state / 'inventory.sqlite3').is_file():
        raise ValueError(f'No storage migration journal at {state}')
    with permit(exclusive=True, blocking=False, task_class='git'), code_lease(runtime):
        if reason := training_blocker():
            raise RuntimeError(reason)
        restore_one(PATH.data, state, Path(relative))
