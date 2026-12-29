"""Reclaim staged duplicates and transcode published stock minutes without repairing them again."""
from __future__ import annotations

__all__ = [
    'TRANSCODE',
    'RECOVERY_RESERVE',
    'published_matches',
    'publication_target',
    'clean_staged',
    'transcode_raw',
    'recover_storage',
    'transcode_periods',
]

from itertools import groupby
import json
import os
from pathlib import Path
from time import perf_counter

import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal
from pyarrow import feather

from src.proj import Logger, PATH
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.output_lock import output_lock

from . import bar_min
from .sec_native_revision import FLAGGED_REVISION, REVISION
from .sec_none_migration import (
    REPAIR, SEC, file_matches, fingerprint, publication_outputs, publication_target, sync_directory, write_frame,
)
from .storage import BAR_IPC, GIB, MIB, RAW_IPC, check_space, date_lock, frame_bytes, require_flat_ipc

TRANSCODE = 'secmin_zstd_v1'
PERIOD_TRANSCODE = 'trade_ts_minute_feather_lz4_v1'
RECOVERY_RESERVE = 2 * GIB


def _period_receipts(job, target, expected):
    keys = [target]
    current = PATH.db / 'DB_trade'
    if target.is_relative_to(current):
        keys.append(PATH.db / 'DB_trade_ts' / target.relative_to(current))
    for key in keys:
        receipt = job.read(PERIOD_TRANSCODE, str(key))
        if receipt and (expected is None or receipt['before'] == expected):
            yield receipt


def published_matches(job, date, output):
    target = publication_target(date, output)
    if target == job.minute_path(date):
        conversion = job.read(TRANSCODE, date)
        if conversion and conversion['before'] == output['digest']:
            if file_matches(target, conversion['after']):
                return True
    else:
        for conversion in _period_receipts(job, target, output['digest']):
            if file_matches(target, conversion['after']):
                return True
    return file_matches(target, output['digest'])


def _transcode_period(job, target, output):
    """Called under the stock-date lock. The staged inode survives the atomic rename."""
    identity = bar_min.minute_identity(target)
    expected = output['digest'] if output else None
    receipts = _period_receipts(job, target, expected)
    receipt = next(receipts, None)
    if receipt and identity == receipt.get('identity'):
        return 0
    before = fingerprint(target)
    if receipt and before not in (receipt['before'], receipt['after']):
        receipt = next((old for old in receipts if before in (old['before'], old['after'])), None)
    if expected and before != expected and not (
        receipt and expected == receipt['before'] and before == receipt['after']
    ):
        raise RuntimeError(f'Published minute checksum differs, cannot transcode {target}')
    pending = target.with_name(f'.{target.name}.{PERIOD_TRANSCODE}.pending')
    if receipt and before == receipt['after']:
        pending.unlink(missing_ok=True)
        job.mark(PERIOD_TRANSCODE, str(target), {**receipt, 'identity': identity})
        return 0
    if output and output.get('ipc_compression') == BAR_IPC:
        job.mark(PERIOD_TRANSCODE, str(target), {'before': before, 'after': before, 'identity': identity})
        return 0

    require_flat_ipc(target)
    reclaimable = _allocated(target)
    if not (receipt and receipt['before'] == before and file_matches(pending, receipt['after'])):
        # A hard stop can leave one unfinished temporary file. Reclaim it before the space check.
        pending.unlink(missing_ok=True)
        table = feather.read_table(target, memory_map=True)
        reserve = RECOVERY_RESERVE if reclaimable else job.reserve_bytes
        check_space(target.parent, table.nbytes + MIB, reserve, operation=f'transcode {target.name}')
        try:
            feather.write_feather(table, pending, compression=BAR_IPC, version=2)
            with pending.open('rb') as stream:
                os.fsync(stream.fileno())
            restored = feather.read_table(pending)
            if not table.schema.equals(restored.schema, check_metadata=True):
                raise ValueError(f'Feather schema changed for {target}')
            assert_frame_equal(pl.DataFrame(table), pl.DataFrame(restored), check_exact=True)
            receipt = {'before': before, 'after': fingerprint(pending), 'identity': bar_min.minute_identity(pending)}
            job.mark(PERIOD_TRANSCODE, str(target), receipt)
        except Exception:
            pending.unlink(missing_ok=True)
            raise
    saved = reclaimable - _allocated(pending)
    if before == receipt['after']:
        pending.unlink()
        job.mark(PERIOD_TRANSCODE, str(target), {**receipt, 'identity': identity})
        return 0
    if saved <= 0:
        job.check_space(target.parent, 0, operation=f'replace {target.name} without net savings')
    require_flat_ipc(pending)
    os.replace(pending, target)
    sync_directory(target.parent)
    return saved


def transcode_periods(job, history_dates):
    """Convert the six live stock bar tables, including daily files outside migrated history."""
    if job.read(PERIOD_TRANSCODE, 'complete') == list(history_dates):
        Logger.info('Nightly trade minute Feather LZ4 conversion already complete', vb_level=0)
        return
    history = set(history_dates)
    files = {}
    for period in bar_min.SEC_PERIODS:
        key = bar_min.src_key(SEC, period)
        descriptor = DBPath('trade', key)
        pattern = f'[0-9][0-9][0-9][0-9]/{key}.????????.feather'
        live_dates = {int(path.stem[-8:]) for path in descriptor.parent.glob(pattern)
                      if path.stem[-8:].isdigit()}
        for date in history | live_dates:
            files.setdefault(date, []).append(descriptor.path_exact(date))
    Logger.info(f'Nightly trade minute Feather LZ4: checking {len(files)} dates', vb_level=0)
    for month, days in groupby(sorted(files), key=lambda date: date // 100):
        saved = 0
        for date in days:
            job.guard()
            with date_lock(job.root, SEC, date):
                flagged_stage = f'{FLAGGED_REVISION}_done'
                flagged = job.read(flagged_stage, date)
                publication = (flagged or job.read(f'{REVISION}_done', date)
                               or job.read(job.repair_stage('prepared'), date) or {})
                outputs = {publication_target(date, item): item for item in publication.get('outputs', [])}
                changed_identity = False
                for target in files[date]:
                    job.guard()
                    if date in history and target not in outputs:
                        raise RuntimeError(f'{date}: missing historical publication receipt for {target}')
                    with output_lock(target):
                        saved += _transcode_period(job, target, outputs.get(target))
                    if flagged:
                        item = outputs[target]
                        identity = bar_min.minute_identity(target)
                        if item.get('file_identity') != identity:
                            item['file_identity'] = identity
                            changed_identity = True
                if changed_identity:
                    # Keep the source digests that identify the downstream calculation.
                    job.mark(flagged_stage, date, flagged)
        Logger.stdout(f'Nightly trade minute Feather LZ4 {month}: verified, {saved / GIB:.2f} GiB reclaimed')
    job.mark(PERIOD_TRANSCODE, 'complete', list(history_dates))
    Logger.info(f'Nightly trade minute Feather LZ4 complete: {len(files)} dates', vb_level=0)


def _allocated(path):
    stat = path.stat()
    return stat.st_blocks * 512 if stat.st_nlink == 1 else 0


def clean_staged(job, revisions):
    files = retained = reclaimed = 0
    for revision, date, prepared in revisions:
        job.guard()
        for output in publication_outputs(date, revision, prepared):
            target, pending = Path(output['target']), Path(output['staged'])
            if not pending.is_file() or pending.parent != target.parent / f'.{revision}_stage':
                continue
            with date_lock(job.root, SEC, date):
                digest = output['digest']
                published = job.read(f'{revision}_published', f'{date}/{target.name}')
                # A completed date is also proof of publication for older ledgers.
                if published != digest and job.read(f'{revision}_done', date) is None:
                    retained += 1
                    continue
                if file_matches(target, digest) and file_matches(pending, digest):
                    reclaimed += _allocated(pending)
                    pending.unlink()
                    sync_directory(pending.parent)
                    files += 1
                else:
                    retained += 1
    Logger.stdout(f'Nightly RCQuant staging cleanup: {files} duplicates removed, '
                  f'{reclaimed / GIB:.2f} GiB reclaimed, {retained} retained')


def transcode_raw(job, date, prepared):
    """Return the bytes reclaimed, or None when no conversion was needed."""
    if prepared.get('preserve_raw'):
        return None
    target = job.minute_path(date)
    output = next((x for x in prepared['outputs'] if Path(x['target']) == target), None)
    if output is None or output.get('ipc_compression') == RAW_IPC:
        return None
    stage = target.with_name(f'.{target.name}.{TRANSCODE}.pending')
    with date_lock(job.root, SEC, date), output_lock(target):
        receipt = job.read(TRANSCODE, date)
        if receipt and receipt['before'] != output['digest']:
            receipt = None
        if receipt and receipt.get('complete'):
            return None
        current = fingerprint(target) if target.is_file() else None
        if receipt and current == receipt['after']:
            _finish(job, date, target, receipt)
            return receipt['saved']
        if current != output['digest']:
            raise RuntimeError(f'{date}: published secmin checksum differs, cannot transcode {target}')
        require_flat_ipc(target)
        reclaimable = _allocated(target)
        if not receipt or not file_matches(stage, receipt['after']):
            frame = pl.read_ipc(target, memory_map=False)
            reserve = RECOVERY_RESERVE if reclaimable > 0 else job.reserve_bytes
            check_space(target.parent, frame_bytes(frame), reserve, operation=f'{date} transcode secmin')
            write_frame(frame, stage, ipc_compression=RAW_IPC)
            assert_frame_equal(frame, pl.read_ipc(stage, memory_map=False), check_exact=True)
            receipt = {'before': current, 'after': fingerprint(stage),
                       'saved': reclaimable - _allocated(stage)}
            # An existing daily receipt is keyed to the physical file identity.
            daily_receipt = target.parent / '.none_published' / target.name
            if daily_receipt.is_file():
                previous = bar_min.minute_identity(target)
                if pd.read_feather(daily_receipt).to_dict('records') == [previous]:
                    receipt['daily_identity_before'] = previous
            job.mark(TRANSCODE, date, receipt)
        if receipt['saved'] <= 0:
            job.check_space(target.parent, 0, operation=f'{date} replace secmin without net savings')
        require_flat_ipc(stage)
        os.replace(stage, target)
        sync_directory(target.parent)
        _finish(job, date, target, receipt)
        return receipt['saved']


def _finish(job, date, target, receipt):
    if 'daily_identity_before' in receipt:
        daily_receipt = target.parent / '.none_published' / target.name
        current = pd.read_feather(daily_receipt).to_dict('records') if daily_receipt.is_file() else []
        if current == [receipt['daily_identity_before']]:
            write_frame(pd.DataFrame([bar_min.minute_identity(target)]), daily_receipt)
    job.mark(TRANSCODE, date, {**receipt, 'complete': True})


def recover_storage(job):
    records = []
    for revision in (REPAIR, REVISION, FLAGGED_REVISION):
        rows = job.db.execute('SELECT item, value FROM checkpoints WHERE stage=?',
                              (f'{revision}_prepared',)).fetchall()
        records.extend((revision, int(date), json.loads(value)) for date, value in rows)
    clean_staged(job, records)

    # Later publications can supersede historical bytes before their final receipt.
    # Never transcode an earlier revision's digest once a replacement was staged.
    candidates = {}
    for revision, date, prepared in records:
        candidates.pop(date, None)
        if job.read(f'{revision}_done', date) is not None:
            candidates[date] = prepared
    # Size is used only to prioritize reclaiming bytes before more output is written.
    months = {}
    for month, dates in groupby(sorted(candidates), key=lambda day: day // 100):
        months[month] = list(dates)

    def size(month):
        total = 0
        for day in months[month]:
            receipt = job.read(TRANSCODE, day)
            target = job.minute_path(day)
            if not (receipt and receipt.get('complete')) and target.is_file():
                total += target.stat().st_size
        return total

    Logger.stdout(f'Nightly RCQuant secmin Zstd: checking {len(candidates)} published dates')
    completed = 0
    for month in sorted(months, key=size, reverse=True):
        converted = reused = reclaimed = 0
        start = perf_counter()
        try:
            for date in months[month]:
                job.guard()
                saved = transcode_raw(job, date, candidates[date])
                if saved is None:
                    reused += 1
                else:
                    converted += 1
                    reclaimed += saved
                completed += 1
        finally:
            if converted:
                Logger.stdout(f'Nightly RCQuant secmin Zstd {month}: {converted} converted, '
                              f'{reused} reused, {reclaimed / GIB:.2f} GiB reclaimed, '
                              f'{completed}/{len(candidates)} checked, {perf_counter()-start:.1f}s')
    Logger.stdout(f'Nightly RCQuant secmin Zstd: {completed} dates checked')
