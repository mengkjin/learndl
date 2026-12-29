"""Checkpointed DataBlock rebuilds using the normal production preprocessors."""
from __future__ import annotations

__all__ = [
    'RebuildHooks',
    'rebuild_block',
    'retire_60m',
]

from collections.abc import Callable
from dataclasses import dataclass
import os
from hashlib import sha256
from itertools import batched
from pathlib import Path
import shutil
from typing import Protocol

import numpy as np

from src.data.preprocess.core import FactorLoaderFactory, FactorPreProcessor
from src.data.preprocess.processors import PrePros, PrePro_market
from src.data.util import DataBlock
from src.proj import Base, Dates, Logger, Save
from src.proj.db.io.mmap import ArrayMemoryMap, ArrayMeta
from src.proj.db.io.torch import torch_load, torch_save
from src.shared.file_ops import fsync_dir
from src.shared.numeric.basic import index_merge


class _DisplayProgress(Protocol):
    def __call__(
        self, step: str, done: int, total: int, unit: str, *, last_completed: str = '',
    ) -> None: ...


@dataclass(frozen=True)
class RebuildHooks:
    """Maintenance callbacks for work performed between DataBlock writer locks."""

    checkpoint: Callable[[str], None]
    display: _DisplayProgress
    progress: Callable[[int, str], None]
    record_publication: Callable[[Path, Path | None], None] | None = None


def _identity(path):
    if not path.exists():
        return None
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_mtime_ns]


def _live_block(live, key, frame):
    if live.suffix == '.mmap':
        return DataBlock(ArrayMemoryMap(live).view(),
                         **ArrayMemoryMap.load(live, values=False, index=True)['index'])
    return DataBlock.load_preprocess(key, frame=frame)


def _verified_empty_dates(live, identity, frame, processor, groups, candidates, hooks, evidence):
    """Keep only published all-NaN holding dates independently reproduced in a wider slice."""
    with DataBlock.preprocess_lock('holding', frame):
        if _identity(live) != identity:
            return []
        block = _live_block(live, 'holding', frame)
    verified = []
    for (month, _), days in groups.items():
        selected = sorted(candidates.intersection(days))
        if not selected:
            continue
        positions = np.flatnonzero(np.isin(block.date, selected))
        if not len(positions) or not block.values[:, positions].isnan().all():
            continue
        hooks.checkpoint(f'{frame}/holding/verify_empty/{month}')
        wider = processor.pre_process(days[0], days[-1])
        if (wider.empty or not np.array_equal(wider.date, days)
                or not np.array_equal(wider.feature, block.feature) or wider.shape[2] != block.shape[2]):
            continue
        dates = block.date[positions]
        if wider.values[:, np.isin(wider.date, selected)].isnan().all():
            evidence[month] = wider
            verified.extend(map(int, dates))
    return verified


def _matches_month(values, coords, wider: DataBlock) -> bool:
    """Compare the staged slice, including resumed copies, with the independent monthly result."""
    if (not np.array_equal(coords['feature'], wider.feature) or values.shape[2] != wider.shape[2]
            or not np.isin(wider.secid, coords['secid']).all()
            or len(np.unique(wider.secid)) != len(wider.secid)):
        return False
    present = np.isin(wider.date, coords['date'])
    if not present.all() and not np.isnan(wider.values.numpy()[:, ~present]).all():
        return False
    positions = np.searchsorted(coords['date'], wider.date[present])
    aligned = wider.align_secid(coords['secid'])
    return np.array_equal(values[:, positions], aligned.values.numpy()[:, present], equal_nan=True)


def _preserve_live(job, frame, key, base, bounds, live, repair_dates=None):
    """Snapshot published dates outside the repair selection in bounded slices."""
    if not live.exists():
        return [], None
    with DataBlock.preprocess_lock(key, frame):
        identity = _identity(live)
        if identity is None:
            return [], None
        block = _live_block(live, key, frame)
    path_base = base / ('live-' + '-'.join(map(str, identity)))
    if identity != job.read(f'live/{frame}/{key}', 'identity'):
        for path in base.glob('live-*'):
            if path != path_base:
                shutil.rmtree(path)
        job.mark(f'live/{frame}/{key}', 'identity', identity)
    shards = []
    selected = ((block.date >= bounds[0]) & (block.date <= bounds[1]) if repair_dates is None
                else np.isin(block.date, list(repair_dates)))
    positions = np.flatnonzero(~selected)
    sections = np.diff(positions) != 1
    split_dates = sorted(repair_dates) if repair_dates is not None else [bounds[0]]
    intervals = np.searchsorted(split_dates, block.date[positions])
    sections |= np.diff(intervals) != 0
    runs = np.split(positions, np.flatnonzero(sections) + 1)
    bytes_per_day = max(1, block.values.element_size() * block.shape[0] * block.shape[2] * block.shape[3])
    for run in runs:
        # Limit each copy independently of intraday frequency and universe size.
        dates = block.date[run]
        for days in batched(dates, max(1, (128 << 20) // bytes_per_day)):
            job.guard()
            path = path_base / f'{days[0]}-{days[-1]}.mmap'
            if not path.is_dir():
                start = int(np.searchsorted(block.date, days[0]))
                stop = start + len(days)
                values = block.values[:, start:stop]
                job.check_space(path.parent, values.numel() * values.element_size(),
                                operation=f'preserve live DataBlock {key}')
                Save.mmap(values, path, index={'date': block.date[start:stop], 'secid': block.secid,
                                              'feature': block.feature})
            shards.append(path)
    return shards, identity


def _finish_norm(path, key):
    from src.data.preprocess.hist_norm import PreProHistNorm

    norm = torch_load(path, weights_only=True)
    PreProHistNorm(norm['avg'], norm['std']).save(key)


def rebuild_block(job, revision: str, frame: Base.lit.DataBlockTimeFrame, key: str,
                  *, repair_bounds: tuple[int, int] | None = None, repair_dates: set[int] | None = None,
                  source_stamps: dict[str, int] | None = None, hooks: RebuildHooks | None = None,
                  factor_loader: FactorLoaderFactory | None = None) -> bool:
    """Return False when publication must wait for shards covering live dates."""
    if hooks is None:
        hooks = RebuildHooks(
            lambda item: job.guard(),
            lambda step, done, total, unit, *, last_completed='': None,
            lambda count, detail: None,
        )
    if repair_dates is not None:
        if repair_bounds is not None:
            raise ValueError('Specify repair_bounds or repair_dates')
        if not repair_dates:
            return True
        repair_bounds = min(repair_dates), max(repair_dates)
    processor = PrePros.get_processor(key, frame, vb_level=1, factor_loader=factor_loader)
    stage = f'{revision}_block'
    ledger_stage = job.prefix + stage
    item = f'{frame}/{key}'
    fill = getattr(processor, 'ChunkFillNan', None)
    # Older minchars publications skipped the final fill and listing mask.
    completion = item if fill is None else f'{item}/masked'
    if repair_bounds is not None:
        hooks.checkpoint(f'{item}/check_existing')
    with DataBlock.preprocess_lock(key, frame):
        canonical = DataBlock.path_preprocess(key, frame, find_if_not_exists=False)
        base = canonical.parent / f'.{revision}.{key}'
        pending_norm = base / 'publish-norm.pt'
        old = canonical.with_name(canonical.name + '.old')
        if repair_bounds is not None and not canonical.exists() and old.is_dir():
            old.rename(canonical)
            fsync_dir(canonical.parent)
        if job.read(stage, completion) and canonical.is_dir():
            return True
        receipt = job.read(stage, f'{item}/publish_ready')
        if (repair_bounds is not None and receipt and receipt.get('fixed')
                and canonical.is_dir() and receipt['inode'] == canonical.stat().st_ino):
            if receipt.get('norm'):
                _finish_norm(pending_norm, key)
            index = ArrayMemoryMap.load(canonical, values=False, index=True)['index']
            if hooks.record_publication is not None:
                hooks.record_publication(canonical, None)
            job.mark(stage, completion, {'path': str(canonical), 'dates': len(index['date'])})
            shutil.rmtree(base, ignore_errors=True)
            return True
        if source_stamps is not None and job.read(stage, f'{item}/source_stamps') != source_stamps:
            # Unpublished shards may predate a targeted financial replay.
            # The catalog and preparation directory are private to this revision.
            prefix = f'{item}/'
            with job.db:
                job.db.execute('DELETE FROM checkpoints WHERE stage=? AND substr(item,1,?)=?',
                               (ledger_stage, len(prefix), prefix))
            job.mark(stage, f'{item}/source_stamps', source_stamps)
        if repair_dates is not None:
            repair_dates = repair_dates.intersection(map(int, DataBlock.preprocess_dates(key, frame)))
            if not repair_dates:
                return True
    bounds = job.read(stage, f'{item}/bounds')
    if repair_bounds is not None:
        end = min(repair_bounds[1], int(processor.load_end))
        slot = f'{item}/fixed_bounds'
        bounds = job.read(stage, slot)
        if bounds is None:
            bounds = (list(repair_bounds) if repair_dates is not None
                      else [max(repair_bounds[0], int(processor.load_start)), end])
            job.mark(stage, slot, bounds)
        if bounds[0] > bounds[1]:
            return True
    elif bounds is None:
        bounds = [int(processor.load_start), int(processor.load_end)]
        job.mark(stage, f'{item}/bounds', bounds)
    elif processor.load_end > bounds[1]:
        bounds[1] = int(processor.load_end)
        job.mark(stage, f'{item}/bounds', bounds)
    dates = list(map(int, Dates(*bounds)))
    groups: dict[tuple[int, int], list[int]] = {}
    run = 0
    for day in dates:
        if repair_dates is not None and day not in repair_dates:
            run += 1
            continue
        groups.setdefault((day // 100, run), []).append(day)

    plan = []
    for (month, _), days in groups.items():
        if repair_bounds is not None:
            hooks.checkpoint(f'{item}/plan/{month}')
        month_path = base / f'{month}-{days[-1]}.mmap'
        old = job.read(stage, f'{item}/{month_path.stem}')
        if repair_bounds is None or (old is not None and bounds[0] <= month * 100 + 1):
            plan.append((month_path, days))
        else:
            for piece in batched(days, 5):
                plan.append((base / f'{month}-{piece[0]}-{piece[-1]}.mmap', piece))

    shards = []
    fixed_targets = {}
    empty_candidates: set[int] = set()
    shard_versions: list[str] = []
    hooks.display('prepare_shards', 0, len(plan), 'shards')
    for done, (path, dates_part) in enumerate(plan, 1):
        unit = f'{item}/{path.stem}'
        hooks.checkpoint(unit)
        fixed_targets[unit] = (dates_part[0], dates_part[-1])
        record = job.read(stage, unit)
        if key in ('factorseq', 'factorperf'):
            from .factor_sequence.daily import shard_version
            previous = shard_versions[-1] if shard_versions else ''
            version = shard_version(key, list(dates_part), previous)
            shard_versions.append(version)
            if job.read(stage, f'{unit}/inputs') != version:
                record = None
        if record is None or (record and not path.is_dir()):
            # Seed causal observation ages from the last durable shard, including after restart.
            options = {'previous_shard': shards[-1]} if key == 'factorseq' and shards else {}
            block = processor.pre_process(dates_part[0], dates_part[-1], **options)
            record = not block.empty
            if record:
                job.check_space(path.parent, block.values.numel() * block.values.element_size() + (1 << 20),
                                operation=f'DataBlock {item} {dates_part[0]}–{dates_part[-1]}')
                Save.mmap(block.values, path, index={'date': block.date, 'secid': block.secid,
                                                    'feature': block.feature})
            if shard_versions:
                job.mark(stage, f'{unit}/inputs', shard_versions[-1])
            job.mark(stage, unit, record)
            Logger.stdout(f'Maintenance DataBlock {item}: prepared through {dates_part[-1]}')
            hooks.progress(done, f'{done} DataBlock shards verified or prepared')
        hooks.display('prepare_shards', done, len(plan), 'shards', last_completed=unit)
        if record:
            shards.append(path)
        elif key == 'holding' and repair_bounds is not None and repair_dates is None:
            empty_candidates.update(dates_part)
    if not shards:
        raise RuntimeError(f'Maintenance DataBlock {item}: no output')
    live_path = DataBlock.path_preprocess(key, frame)
    preserved, live_identity = (_preserve_live(job, frame, key, base, bounds, live_path, repair_dates)
                                if repair_bounds else ([], None))
    preserved_paths = set(preserved)
    shards = sorted([*shards, *preserved], key=lambda path: int(path.stem.split('-')[-1]))

    indexes = [ArrayMemoryMap.load(path, values=False, index=True)['index'] for path in shards]
    coords = {
        'secid': np.unique(np.concatenate([index['secid'] for index in indexes])),
        'date': np.concatenate([index['date'] for index in indexes]),
        # FactorCategory1Loader pivots the full range in factor-name order.
        'feature': index_merge([index['feature'] for index in indexes],
                               method='union' if isinstance(processor, FactorPreProcessor) else 'stack'),
    }
    if len(coords['date']) == 0 or not np.all(np.diff(coords['date']) > 0):
        raise ValueError(f'Nightly DataBlock {item}: missing or overlapping date shards')
    evidence: dict[int, DataBlock] = {}
    empty_dates = []
    if empty_candidates and live_identity is not None:
        empty_dates = _verified_empty_dates(live_path, live_identity, frame, processor, groups,
                                            empty_candidates, hooks, evidence)
        if empty_dates:
            coords['date'] = np.union1d(coords['date'], empty_dates)
    meta = ArrayMeta.from_json(ArrayMemoryMap(shards[0]).meta_path)
    shape = (len(coords['secid']), len(coords['date']), meta.shape[2], len(coords['feature']))
    bundle = ArrayMemoryMap(base / 'publish.mmap')
    finished_bundle = ArrayMemoryMap(canonical)
    # Older scoped layouts could retain copy receipts across a truncated bundle.
    layout = {'version': 3 if job.prefix else 2, 'bounds': bounds, 'shape': list(shape)}
    if empty_dates:
        layout.update(verified_empty_dates=empty_dates)
    if shard_versions:
        layout.update(inputs=sha256(''.join(shard_versions).encode()).hexdigest())
    if repair_bounds is not None:
        layout.update(live=live_identity, fixed=True,
                      coordinates={axis: sha256(np.ascontiguousarray(index.astype(str)).tobytes()).hexdigest()
                                   for axis, index in coords.items()})
    same_layout = job.read(stage, f'{item}/layout') == layout
    with DataBlock.preprocess_lock(key, frame):
        receipt = job.read(stage, f'{item}/publish_ready')
        # Directory identity distinguishes our interrupted publish from a later daily build.
        published = (same_layout and not bundle.path.exists() and canonical.is_dir()
                     and receipt == {'inode': canonical.stat().st_ino})
    if not published:
        size = int(np.prod(shape)) * np.dtype(meta.dtype).itemsize
        rebuild_layout = not same_layout or not bundle.data_path.exists() or not bundle.meta_path.exists()
        allocated = bundle.data_path.stat().st_blocks * 512 if bundle.data_path.exists() else 0
        job.check_space(base, max(0, size - allocated) + (1 << 20),
                        operation=f'DataBlock {item} allocate merged bundle')
        bundle.prepare()
        if rebuild_layout:
            # Offsets change if daily_update appended dates between nights. Reuse
            # the calculated month shards, but copy them into the new layout.
            prefix = f'{item}/copy/'
            with job.db:
                job.db.execute('DELETE FROM checkpoints WHERE stage=? AND '
                               '(substr(item,1,?)=? OR item IN (?,?))',
                               (ledger_stage, len(prefix), prefix, f'{item}/layout', f'{item}/publish_ready'))
            with bundle.data_path.open('wb') as data:
                data.truncate(size)
            torch_save(coords, bundle.path / 'index.pt')
            ArrayMeta('Tensor', meta.dtype, shape).to_json(bundle.meta_path)
            job.mark(stage, f'{item}/layout', layout)
        # Reserve real blocks before mmap copying on the Linux server. A sparse
        # file can otherwise raise SIGBUS instead of a recoverable ENOSPC.
        allocate = getattr(os, 'posix_fallocate', None)
        if allocate is not None:
            with bundle.data_path.open('r+b') as data:
                step = 512 << 20 if repair_bounds is not None else size
                for offset in range(0, size, step):
                    if repair_bounds is not None:
                        hooks.checkpoint(f'{item}/allocate/{offset >> 20} MiB')
                    allocate(data.fileno(), offset, min(step, size - offset))
        values = np.memmap(bundle.data_path, mode='r+', dtype=meta.dtype, shape=shape)
        if empty_dates:
            # A newly allocated mmap reads as zeros. Repeat on resume even if all copies are done.
            values[:, np.searchsorted(coords['date'], empty_dates)] = np.nan
            values.flush()
        hooks.display('merge_shards', 0, len(shards), 'shards')
        for copied, (path, index) in enumerate(zip(shards, indexes), 1):
            unit = f'{item}/copy/{path.stem}'
            hooks.checkpoint(unit)
            if job.read(stage, unit):
                hooks.display('merge_shards', copied, len(shards), 'shards', last_completed=unit)
                continue
            start = np.searchsorted(coords['date'], index['date'][0])
            end = start + len(index['date'])
            if empty_dates and not np.array_equal(coords['date'][start:end], index['date']):
                raise ValueError(f'Nightly DataBlock {item}: overlapping empty dates at {path.stem}')
            block = DataBlock(ArrayMemoryMap(path).view(), **index)
            if block.shape[2] != shape[2]:
                raise ValueError(f'Nightly DataBlock {item}: inconsistent intraday axis at {path.stem}')
            block = block.align_feature(coords['feature'], inplace=True)
            if fill is None or path in preserved_paths:
                rows = np.searchsorted(coords['secid'], block.secid)
                values[:, start:end] = np.nan
                values[rows, start:end] = block.values
            else:
                block = block.align_secid(coords['secid'], inplace=True).fillna(fill)
                values[:, start:end] = block.mask_values(processor.mask).values
            values.flush()
            with bundle.data_path.open('rb') as handle:
                os.fsync(handle.fileno())
            job.mark(stage, unit)
            hooks.display('merge_shards', copied, len(shards), 'shards', last_completed=unit)
        for month, wider in evidence.items():
            hooks.checkpoint(f'{item}/compare_month/{month}')
            if _matches_month(values, coords, wider):
                continue
            # Only this month can have stale prepared or copied slices. A coordinate
            # change on retry will separately invalidate offsets via the layout.
            units = [unit for unit, (first, _) in fixed_targets.items() if first // 100 == month]
            with job.db:
                for unit in units:
                    job.db.execute('DELETE FROM checkpoints WHERE stage=? AND item IN (?,?)',
                                   (ledger_stage, unit, f'{item}/copy/{unit.rsplit("/", 1)[1]}'))
            job.block_wait_reason = f'{item} staged holding values or axes differ from month {month}'
            Logger.warning(job.block_wait_reason)
            return False
        del values
    norm = None
    norm_key = frame == 'fit' and key in ('15m', '30m', '30mcont', '15mt', '30mt')
    if repair_bounds is not None and norm_key:
        from src.data.preprocess.hist_norm import PreProHistNorm
        hooks.checkpoint(f'{item}/normalization')
        historical = DataBlock(bundle.view(), **coords).slice_date(processor.hist_start, processor.hist_end)
        norm = PreProHistNorm.calculate(historical, key, processor.hist_start, processor.hist_end,
                                       persist=False, checkpoint=job.guard)
        if norm is not None:
            job.check_space(pending_norm.parent, 1 << 20, operation=f'DataBlock {item} stage norm')
            torch_save({'avg': norm.avg, 'std': norm.std}, pending_norm)
    hooks.checkpoint(f'{item}/publish')
    with DataBlock.preprocess_lock(key, frame):
        original = DataBlock.path_preprocess(key, frame)
        if isinstance(processor, PrePro_market) and not processor.repair_source_current():
            job.block_wait_reason = f'{item} source or published panel changed while preparing repair'
            return False
        if published and (not canonical.is_dir() or receipt != {'inode': canonical.stat().st_ino}):
            return False
        if repair_bounds is not None and _identity(original) != live_identity:
            return False
        live_dates = DataBlock.preprocess_dates(key, frame)
        if repair_dates is not None and len(np.setdiff1d(coords['date'], live_dates)):
            return False
        required = live_dates if repair_bounds is not None else live_dates[live_dates >= bounds[0]]
        missing = np.setdiff1d(required, coords['date'])
        if repair_bounds is not None and len(missing):
            if key == 'holding':
                job.block_wait_reason = f'{item} missing live dates {missing[:12].tolist()} ({len(missing)} total)'
                Logger.stdout(job.block_wait_reason)
            with job.db:
                for unit, (first, last) in fixed_targets.items():
                    recheck_month = key == 'holding' and repair_dates is None and first // 100 in missing // 100
                    if recheck_month or ((missing >= first) & (missing <= last)).any():
                        job.db.execute('DELETE FROM checkpoints WHERE stage=? AND item IN (?,?)',
                                       (ledger_stage, unit, f'{item}/copy/{unit.rsplit("/", 1)[1]}'))
            return False
        if len(missing):
            # A daily writer can extend the block while private shards are being built.
            # Keep the live file and reuse every unaffected month on the next pass.
            job.mark(stage, f'{item}/bounds', [bounds[0], max(bounds[1], int(missing[-1]))])
            months = set(missing // 100)
            with job.db:
                for (month, _), days in groups.items():
                    if month in months:
                        job.db.execute('DELETE FROM checkpoints WHERE stage=? AND item=?',
                                       (ledger_stage, f'{item}/{month}-{days[-1]}'))
            job.mark(stage, f'{item}/layout', False)
            Logger.stdout(f'Nightly DataBlock {item}: keeping live dates {missing.tolist()}, will retry')
            return False
        if not published:
            backup = canonical.parent / f'.{revision}_backup' / original.name
            if original.exists() and not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                if original.is_dir():
                    staged = backup.with_name(f'{backup.name}.partial')
                    if staged.exists():
                        shutil.rmtree(staged)
                    shutil.copytree(original, staged, copy_function=os.link)
                    staged.rename(backup)
                else:
                    os.link(original, backup)
            receipt = {'inode': bundle.path.stat().st_ino}
            if repair_bounds is not None:
                receipt.update(fixed=True, norm=norm is not None)
            job.mark(stage, f'{item}/publish_ready', receipt)
            if hooks.record_publication is not None:
                hooks.record_publication(canonical, bundle.path)
            ArrayMemoryMap._publish(canonical, bundle.path, preserved=backup)
            if repair_bounds is not None:
                fsync_dir(canonical.parent)
            if norm is not None:
                _finish_norm(pending_norm, key)
        index = ArrayMemoryMap.load(canonical, values=False, index=True)['index']
        if not all(np.array_equal(coords[axis], index[axis]) for axis in coords):
            raise ValueError(f'Nightly DataBlock {item}: published coordinates differ from shards')
        if norm_key and repair_bounds is None:
            job.guard()
            values = finished_bundle.view()
            historical = DataBlock(values, **index).slice_date(processor.hist_start, processor.hist_end)
            from src.data.preprocess.hist_norm import PreProHistNorm
            norm_path = PreProHistNorm.norm_path(key, frame)
            job.check_space(norm_path.parent, 1 << 20, operation=f'DataBlock {item} save norm')
            processor.save_norm(historical)
        if hooks.record_publication is not None:
            hooks.record_publication(canonical, None)
        job.mark(stage, completion, {'path': str(canonical), 'dates': len(coords['date'])})
    shutil.rmtree(base)
    Logger.stdout(f'Nightly DataBlock {item}: published {len(coords["date"])} dates')
    return True


def retire_60m(job, revision):
    from src.data.preprocess.hist_norm import PreProHistNorm
    from src.proj import PATH
    candidates = [PreProHistNorm.norm_path('60m')]
    for frame in ('fit', 'predict'):
        for alias in DataBlock.data_type_alias('60m'):
            candidates.extend(PATH.datablock / frame / f'X_{alias}{suffix}'
                              for suffix in ('.mmap', '.pt', '.feather', '.mmap.old', '.mmap.staging'))
    candidates.extend(PATH.histnorm / 'fit' / f'X_{alias}.pt' for alias in DataBlock.data_type_alias('60m'))
    for path in dict.fromkeys(candidates):
        job.guard()
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        job.mark(f'{revision}_retired', str(path))
        Logger.stdout(f'Nightly retired DataBlock output {path}')
