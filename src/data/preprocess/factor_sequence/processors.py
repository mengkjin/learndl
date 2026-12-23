"""Standard FactorSeq DataBlocks and read-only access to historical experiments."""
from __future__ import annotations

__all__ = [
    'load_block',
    'PrePro_factorseq',
    'PrePro_factorperf',
    'PrePro_factormarket',
]
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.proj import Base, CALENDAR, DB
from src.data.util import DataBlock
from ..core import MicellaneousPreProcessor
from .schema import EVENTS, KEYS, SHARED_KEYS, STOCK_CHANNELS
from .bundle import load as load_manifest
from .context_audit import MARKET_NAMES, RISK_NAMES, candidate_market
from .numeric import pack
from . import daily


def load_block(dataset, key, dates=None, secid=None, view="full"):
    if not dataset:
        raise ValueError('input.factor_sequence.dataset must identify an immutable bundle')
    manifest = load_manifest(dataset)
    repaired = manifest.get('format') == 'factor-sequence-repair-2'
    if key not in KEYS:
        raise KeyError(key)
    if repaired:
        b = dict(values=np.load(Path(dataset)/f'{key}.npy', mmap_mode='r'),
                 dates=np.load(Path(dataset)/'dates.npy'),
                 secids=np.load(Path(dataset)/'secids.npy') if key == 'factorseq' else np.array([0]),
                 features=np.array(manifest['blocks'][key]['features']))
    else:
        b = np.load(Path(dataset)/f'{key}.npz',allow_pickle=False)
    if list(b['features']) != manifest['blocks'][key]['features']:
        raise ValueError('Feature order does not match manifest')
    names=list(b['features'])
    selected=names
    if view == 'compact' or (repaired and view == 'slim'):
        factors=manifest['config']['factors']
        if key == 'factorseq':
            selected=[f'{c}__{f}' for c in ('value','valid','gap','never') for f in factors]
        elif key == 'factorperf' and not repaired:
            selected=[f'{f}__{m}{suffix}' for f in factors for m in ('ic','spread','ic_mean20','ic_mean60','spread_mean20','spread_mean60') for suffix in ('','__valid')]
    elif view != 'full':
        raise ValueError('Unknown factor input view')
    indices=[names.index(n) for n in selected]  # missing features fail, never silently fill
    values=b['values']
    if repaired:
        day_indices = np.arange(len(b['dates'])) if dates is None else np.flatnonzero(np.isin(b['dates'], dates))
        stock_indices = np.arange(len(b['secids']))
        if key not in SHARED_KEYS and secid is not None:
            stock_indices = np.flatnonzero(np.isin(b['secids'], secid))
        # Select all axes together: do not materialize 332 channels before
        # reducing to 132, or copy the full historical memory map first.
        values = values[np.ix_(stock_indices, day_indices, np.arange(values.shape[2]), np.asarray(indices, dtype=np.intp))]
        b['dates'], b['secids'] = b['dates'][day_indices], b['secids'][stock_indices]
    elif selected != names:
        values=values[...,indices].copy()
    block = DataBlock(values=torch.from_numpy(values),date=b['dates'],
                      secid=b['secids'],feature=np.asarray(selected))
    if not isinstance(b, dict):
        b.close()
    if dates is not None:
        block = block.align_date(np.asarray(dates))
    if key not in SHARED_KEYS and secid is not None:
        block = block.align_secid(secid)
    holes = ~torch.isfinite(block.values).any(dim=-1)
    block.values.nan_to_num_(nan=0.,posinf=0.,neginf=0.)
    if key == 'factorseq':
        k = len(manifest['config']['factors'])
        never = 3 if view in ('compact','slim') else STOCK_CHANNELS.index('never')
        block.values[...,never*k:(never+1)*k] = torch.where(
            holes[...,None],1.,block.values[...,never*k:(never+1)*k])
    return block


class _DailyProcessor(MicellaneousPreProcessor):
    """Keep missing source partitions local to the affected block."""

    fit_start = daily.START

    def _build_locked(self, force_build, reconstruct, rollback_date):
        if self.key != 'factormarket' and not self.dump_exists():
            self.logger.skipping(f'{self.key}/{self.frame} awaiting factorseq_stock_blocks')
            return Base.UpdateFlag.SKIPPED
        try:
            return super()._build_locked(force_build, reconstruct, rollback_date)
        except FileNotFoundError as exc:
            self.logger.warning(f'{self.key}/{self.frame} deferred until source arrives: {exc}')
            return Base.UpdateFlag.SKIPPED

    def load(self, dates=None, *, secid=None, dataset=None, view='full', **kwargs):
        if dataset is not None:
            return load_block(dataset, self.key, dates, secid, view=view)
        if not self.dump_exists():
            task = 'factorseq_market_block' if self.key == 'factormarket' else 'factorseq_stock_blocks'
            raise FileNotFoundError(f'{self.key}/{self.frame} awaiting {task}')
        block = super().load(dates, secid=secid if self.key == 'factorseq' else None)
        if list(block.feature) != daily.features(self.key):
            raise ValueError(f'Incompatible {self.key} feature order')
        return block

    def save_norm(self, block: DataBlock) -> None:
        """Already scaled before publication."""


class PrePro_factorseq(_DailyProcessor):
    predict_start = -119

    def pre_process(self, start=None, end=None, *, previous_shard=None, **kwargs):
        paths = [previous_shard] if previous_shard else []
        paths.append(DataBlock.path_preprocess(self.key, self.frame))
        if self.frame == 'predict':
            paths.append(DataBlock.path_preprocess(self.key, 'fit'))
        return daily.stocks(start or self.load_start, end or self.load_end, paths)


class PrePro_factorperf(_DailyProcessor):
    predict_start = -119

    def pre_process(self, start=None, end=None, **kwargs):
        return daily.performance(start or self.load_start, end or self.load_end)


def _dated_source(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(index=pd.Index([], dtype=int))
    dates = pd.to_numeric(frame[key], errors='raise')
    if dates.isna().any() or not dates.mod(1).eq(0).all() or dates.duplicated().any():
        raise ValueError(f'Invalid or duplicate market source dates in {key}')
    return frame.set_index(dates.astype(int)).sort_index()


class PrePro_factormarket(_DailyProcessor):
    """Store causal market context once per trade date with per-channel validity."""

    fit_start = 20110101
    ExtentionOverlay = 10

    def pre_process(
        self, start: int | None = None, end: int | None = None, **kwargs,
    ) -> DataBlock:
        start = self.load_start if start is None else start
        end = self.load_end if end is None else end
        if start > end:
            return DataBlock()
        risk = _dated_source(DB.load('market_daily', 'risk', missing_ok=True), 'date')
        quote = _dated_source(DB.load('index_daily', '000985.CSI', missing_ok=True), 'trade_date')
        events = {
            name: _dated_source(DB.load('market_factor', name, missing_ok=True), 'date')
            for name in EVENTS
        }
        if end == self.load_end:
            for label, frame in {'market_daily.risk': risk, '000985.CSI': quote, **events}.items():
                if end not in frame.index:
                    raise FileNotFoundError(f'Missing market partition {label}@{end}')
        # Keep event history for ages and reindex to trading sessions before
        # computing rolling risk statistics. Missing source dates stay unknown.
        early = min([start, *(int(x.index.min()) for x in (risk, quote, *events.values()) if not x.empty)])
        dates = np.asarray(CALENDAR.range(early, end, 'td'), dtype=int)
        raw = pd.DataFrame(index=dates)
        for name, frame in events.items():
            flag = frame.reindex(dates).get(name, pd.Series(np.nan, index=dates))
            if 'source_valid' in frame:
                flag = flag.where(frame['source_valid'].reindex(dates).eq(1))
            raw[name] = flag
        raw['market_return'] = pd.to_numeric(quote.reindex(dates).get(
            'pct_chg', pd.Series(np.nan, index=dates)), errors='coerce') / 100
        raw[list(RISK_NAMES)] = risk.reindex(index=dates, columns=RISK_NAMES)
        channels = candidate_market(raw).loc[start:end]
        if channels.empty:
            return DataBlock()
        values, features = pack({name: channels[name].to_numpy() for name in MARKET_NAMES})
        return DataBlock(torch.from_numpy(values[None, :, None, :]), date=channels.index.to_numpy(),
                         secid=np.array([0]), feature=np.asarray(features))
