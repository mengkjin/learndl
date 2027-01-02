"""Rebuild quote-sensitive exclusion rows and historical normalization in the manual overlay."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import os
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.data.containers.data_block import DataBlock
from src.data.loader import DATAVENDOR
from src.data.loader.financial_versions import active_financial_versions
from src.data.preprocess.core import PreProcessor
from src.data.preprocess.hist_norm import PreProHistNorm
from src.ops.nightly_factor_repair import Repair
from src.proj import DB, PATH, Load
from src.proj.db.io.torch import torch_load, torch_save
from src.res.derived.week_rank_loser import WeekRankLoserUpdater, calc_week_rank_loser
from src.shared.file_ops import fsync_dir

from .financial_pit import _publish

__all__ = ['rank_targets', 'rebuild_ranks', 'rebuild_norms', 'verify_norms']

_RANK = 'exposure/week_rank_loser'


def _isolated(book: Repair):
    from src.ops.financial_version_replay import _ADJUSTED_BASE, _IsolatedCheckpoint, _frozen_admission

    guard = book.guard
    if (not isinstance(guard, _IsolatedCheckpoint) or not _ADJUSTED_BASE.is_dir()
            or active_financial_versions() is None
            or _frozen_admission(guard.admission)['returns'].get('adjfactor_mode') != 'reviewed'):
        raise RuntimeError('Price dependents require an admitted manual adjusted replay')
    return guard


def _source(baseline: Path, src: str, key: str, day: int) -> Path:
    return baseline / 'data' / DB.DBPath.PathExact(src, key, day).relative_to(PATH.data)


def rank_targets(baseline: Path, dates: list[int], changed: set[int]) -> dict[str, list[int]]:
    """Cover every affected stored partition through the cutoff, allowing for indefinite halts."""
    start = max(WeekRankLoserUpdater.START_DATE, min(changed))
    sessions = {day for day in dates if day >= start}
    root = _source(baseline, 'universe', 'all', dates[-1]).parents[2]
    if root.is_symlink():
        raise ValueError('Linked universe folder')
    keys = ['exposure/week_rank_loser']
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if folder.is_symlink():
                raise ValueError('Linked universe input')
            if folder.is_dir() and not folder.name.startswith('.'):
                keys.append(f'universe/{folder.name}')
    result = {}
    for name in keys:
        src, key = name.split('/')
        folder = _source(baseline, src, key, dates[-1]).parents[1]
        if folder.is_symlink():
            raise ValueError(f'Linked input {name}')
        days = []
        for path in folder.glob('????/*.feather'):
            if not path.name.startswith(key + '.'):
                continue
            day = int(path.stem.split('.')[-1])
            if (path.is_symlink() or path.parent.is_symlink() or not path.is_file()
                    or path != _source(baseline, src, key, day)):
                raise ValueError(f'Unexpected frozen input {path}')
            if start <= day <= dates[-1]:
                if day not in sessions:
                    raise ValueError(f'Non-trading date in {path}')
                days.append(day)
        if days:
            result[name] = sorted(days)
    if result:
        # A persisted universe may have silently treated an absent rank file as no exclusions.
        result[_RANK] = sorted(set().union(*result.values()))
    return result


def _with_losers(rows: pd.DataFrame, ranked: pd.DataFrame, day: int) -> pd.DataFrame:
    """Keep original physical identifiers, membership and every non-price exclusion unchanged."""
    if (rows.empty or not {'date', 'secid'} <= set(rows.columns) or rows.date.isna().any()
            or not rows.date.eq(day).all() or rows.secid.isna().any()):
        raise ValueError(f'Invalid universe rows at {day}')
    ids = pd.Index(DB.secid2secid(rows.secid))
    if ids.has_duplicates or ids.hasnans:
        raise ValueError(f'Ambiguous mapped universe at {day}')
    excluded = ranked.loc[ranked.loser, 'secid']
    return rows.assign(loser=ids.isin(excluded))


def rebuild_ranks(baseline: Path, targets: dict[str, list[int]], book: Repair) -> None:
    """Use the ordinary ranking kernel, then refresh each frozen daily universe's loser column."""
    if not targets.get(_RANK):
        return
    from src.ops.financial_version_replay import _ADJUSTED_BASE

    guard = _isolated(book)
    if baseline != _ADJUSTED_BASE:
        raise ValueError('Unexpected frozen rank source')
    universes: dict[int, list[str]] = defaultdict(list)
    for name, days in targets.items():
        if name.startswith('universe/'):
            for day in days:
                universes[day].append(name.split('/')[1])
    done = book.receipts('rebuilt')
    DATAVENDOR.clear_all()
    try:
        for day in targets[_RANK]:
            item = f'{_RANK}/{day}'
            keys = [key for key in universes[day] if f'universe/{key}/{day}' not in done]
            if item in done and not keys:
                continue
            guard(item=item)
            if item in done:
                ranked = DB.load('exposure', 'week_rank_loser', day, missing_ok=False)
            else:
                ranked = calc_week_rank_loser(day, bounded_ranks=True)
            if (ranked.empty or ranked.secid.isna().any() or ranked.secid.duplicated().any()
                    or not ranked[['top_ratio', 'bottom_ratio']].apply(lambda x: x.between(0, 1)).all().all()
                    or not ranked.loser.equals(ranked.top_ratio.eq(0) & ranked.bottom_ratio.gt(.02) & ranked.valid_weeks)):
                raise ValueError(f'Invalid rank output at {day}')
            if item not in done:
                _publish(book, ranked, 'exposure', 'week_rank_loser', day)
                book.mark('rebuilt', item)
            for key in keys:
                guard(item=f'universe/{key}/{day}')
                rows = Load.pandas(_source(baseline, 'universe', key, day), key_column=None, missing_ok=False)
                _publish(book, _with_losers(rows, ranked, day), 'universe', key, day)
                book.mark('rebuilt', f'universe/{key}/{day}')
    finally:
        DATAVENDOR.clear_all()


def _norm_keys(blocks: dict[str, list[int]]) -> list[str]:
    return [key for key in ('day', 'week') if blocks.get(f'fit/{key}')]


def rebuild_norms(book: Repair, blocks: dict[str, list[int]]) -> None:
    """Journal the normalization files after both fixed-date blocks have been published."""
    from src.ops.financial_version_replay import _upper_path

    guard = _isolated(book)
    receipts = {}
    for key in _norm_keys(blocks):
        target = PreProHistNorm.norm_path(key)
        if target.is_symlink() or not target.resolve().is_relative_to(PATH.interim.resolve()):
            raise ValueError(f'Unsafe normalization target {target}')
        receipts[key] = _upper_path(target)
        if book.read('price_norm_done', key):
            continue
        guard(item=f'fit/{key}/histnorm')
        block = DataBlock.load_preprocess(key, 'fit')
        if not np.array_equal(block.date, blocks[f'fit/{key}']):
            raise ValueError(f'Unexpected fit dates for {key} normalization')
        norm = PreProHistNorm.calculate(block, key, PreProcessor.hist_start, PreProcessor.hist_end,
                                        persist=False, checkpoint=guard)
        if norm is None:
            raise ValueError(f'No normalization for {key}')
        payload = {'avg': norm.avg, 'std': norm.std}
        staged = target.with_name(f'.{target.name}.{uuid4().hex}.pt')
        book.check_space(target.parent, 1 << 20, operation=f'price normalization {key}')
        try:
            torch_save(payload, staged)
            loaded = torch_load(staged, weights_only=True, migrate_stale=False)
            if any(not torch.equal(value, loaded[name]) for name, value in payload.items()):
                raise ValueError(f'Normalization readback failed: {key}')
            guard.record_publication(target, staged)
            os.replace(staged, target)
            fsync_dir(target.parent)
            guard.record_publication(target)
            book.mark('price_norm_done', key)
        finally:
            staged.unlink(missing_ok=True)
    book.mark('scope', 'price_norms', receipts)


def verify_norms(blocks: dict[str, list[int]], receipts: dict[str, str], publications: set[str]) -> None:
    """Require every affected fit block's normalization in the authenticated upper-layer inventory."""
    from src.ops.financial_version_replay import ReplayDifference, _upper_path

    if sorted(receipts) != _norm_keys(blocks):
        raise ReplayDifference('Incomplete historical normalization receipts')
    for key, path in receipts.items():
        allowed = {_upper_path(PATH.histnorm / 'fit' / f'X_{alias}.pt') for alias in DataBlock.data_type_alias(key)}
        if path not in allowed or path not in publications:
            raise ReplayDifference(f'Missing historical normalization publication: {key}')
