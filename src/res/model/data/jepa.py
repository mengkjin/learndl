"""Point-in-time panel, expanding calibration and lazy daily windows for Stock JEPA."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from src.data.preprocess.core import TRADE_FEAT
from src.data.preprocess.jepa_full import (
    CONTEXT_DAYS, FEATURE_NAMES, FUTURE_DAYS, HISTORY_DAYS, build_features, load_benchmark,
)
from src.data.preprocess.jepa_ridge import ExpandingRidge, RidgeSnapshot
from src.proj import CALENDAR
from src.res.model.core.batch import BatchInput
from src.res.model.storage.torch_file import StoredTorchFileLoader

if TYPE_CHECKING:
    from .data_module import DataModule
    from .module_data import ModuleData

__all__ = ['JEPAPanel', 'setup_jepa_loaders']

_STATE_FIELDS = tuple(FEATURE_NAMES.index(k) for k in ('ret_1', 'range', 'log_turnover'))


def _complete_windows(mask: Tensor, length: int, minimum: int) -> Tensor:
    """Count observations in trailing trading sessions without unfolding a stock panel."""
    counts = mask.cumsum(1, dtype=torch.int32)
    counts[:, length:] = counts[:, length:] - counts[:, :-length]
    valid = counts >= minimum
    valid[:, :length - 1] = False
    return valid


class JEPAPanel:
    """Store each asset-day once. Positions in this class refer to the entire loaded grid."""

    def __init__(self, data: ModuleData):
        block = data.x['day']
        if tuple(block.feature) != TRADE_FEAT or block.values.shape[2:] != (1, len(TRADE_FEAT)):
            raise ValueError(f'Stock JEPA panel requires ordered daily fields {TRADE_FEAT}')
        self.dates = np.asarray(data.date, dtype=int)
        if len(self.dates) < HISTORY_DAYS:
            raise ValueError(f'Full JEPA requires at least {HISTORY_DAYS} sessions of daily history')
        if not np.array_equal(self.dates, CALENDAR.range(self.dates[0], self.dates[-1], 'td')):
            raise ValueError('JEPA requires a continuous trading calendar including missing sessions')
        bars = block.values[:, :, 0]
        benchmark = load_benchmark(self.dates)
        # Missing security observations never remove other names from the market series.
        self.asset, self.market, self.ew_log = build_features(bars, benchmark)
        self.close = bars[..., 1]
        observed = torch.isfinite(bars).all(-1) & (bars[..., :5] > 0).all(-1) & (bars[..., 5] >= 0)
        market_ok = torch.isfinite(self.market).all(-1)
        self.history_ok = _complete_windows(market_ok[None], CONTEXT_DAYS, CONTEXT_DAYS)[0]
        self.eligible = _complete_windows(observed, HISTORY_DAYS, 180)
        self.eligible[:, HISTORY_DAYS - 1:] &= observed[:, :len(self.dates) - HISTORY_DAYS + 1]
        self.eligible &= observed & (bars[..., 5] > 0) & self.history_ok[None]
        self.observed = observed & market_ok[None]
        self.target_ok = _complete_windows(self.observed, FUTURE_DAYS, FUTURE_DAYS)
        self._prefixes: dict[int, ExpandingRidge] = {FUTURE_DAYS: ExpandingRidge()}

    def calibration(self, stop: int) -> RidgeSnapshot:
        """Use outcomes ending strictly before stop, including the last 21 origins of prior blocks once mature."""
        if stop <= FUTURE_DAYS or stop > len(self.dates):
            raise ValueError('Insufficient pre-block history for the 21-day JEPA prior')
        if stop not in self._prefixes:
            previous = max(k for k in self._prefixes if k < stop)
            ridge = deepcopy(self._prefixes[previous])
            span = slice(previous - FUTURE_DAYS, stop)
            ridge.update(self.asset[:, span], self.market[span], self.close[:, span],
                         self.ew_log[span], self.eligible[:, span])
            self._prefixes[stop] = ridge
        if not self._prefixes[stop].count:
            raise ValueError('No mature JEPA calibration samples. Include earlier years of day and CSI 300 data.')
        return self._prefixes[stop].snapshot()

    def sequence(self, rows: Tensor, start: int, stop: int) -> Tensor:
        assets = self.asset[rows, start:stop]
        common = self.market[start:stop].expand(len(rows), -1, -1)
        return torch.cat((assets, common), dim=-1)


class _JEPALoader(StoredTorchFileLoader):
    """Keep the project's shuffle and storage policies but expand each history only at retrieval."""

    def __init__(self, data: DataModule, keys: list[str], split: str, panel: JEPAPanel,
                 snapshots: dict[int, RidgeSnapshot], reference: Tensor | None):
        super().__init__(data.storage, keys, data.config.shuffle_option if split == 'train' else 'static')
        self.panel = panel
        self.multi_horizon = data.config.model_module == 'stock_jepa_v3'
        self.offset = data.d0
        self.snapshots = snapshots
        self.reference = reference

    def _expand(self, batch: BatchInput) -> BatchInput:
        rows = batch.i[:, 0]
        t = int(batch.i[0, 1]) + self.offset
        history = self.panel.sequence(rows, t + 1 - CONTEXT_DAYS, t + 1)
        if self.reference is None:
            # At inference the trained model carries the scaler and prior coefficients.
            return replace(batch, x=history)
        snapshot = self.snapshots[t]
        end = t + FUTURE_DAYS
        future = self.panel.sequence(rows, t + 1, end + 1)
        kwargs: dict[str, Tensor] = {
            'jepa_prior': snapshot.prior(history[:, -1]),
            'jepa_reference': self.reference,
        }
        if self.multi_horizon:
            # Entry at T+1 close. Preserve the raw units of subsequent daily
            # moves for the economic targets and keep shorter paths independent.
            kwargs['jepa_path'] = future[:, 1:, _STATE_FIELDS]
            kwargs['jepa_valid'] = self.panel.observed[rows, t + 1:end + 1]
        else:
            kwargs['jepa_valid'] = self.panel.target_ok[rows, end]
        kwargs['jepa_future'] = snapshot.standardize(future)
        return replace(batch, x=snapshot.standardize(history), kwargs=kwargs)

    def __getitem__(self, i):
        return self._expand(super().__getitem__(i))

    def __iter__(self):
        for batch in super().__iter__():
            yield self._expand(batch)


def setup_jepa_loaders(data: DataModule, panel: JEPAPanel) -> None:
    """Choose price-eligible stocks first, then apply label and teacher masks independently."""
    if data.seq_lens != {'day': HISTORY_DAYS} or data.seq_steps != {'day': 1}:
        raise ValueError('Full JEPA requires 189 consecutive day rows including warm-up')
    times = data.step_idx + data.d0
    if not panel.history_ok[times].all():
        bad = times[~panel.history_ok[times]][0]
        raise ValueError(f'Incomplete market or CSI 300 history at {panel.dates[int(bad)]}')
    effective = panel.eligible[:, times]
    data.y_std = data.labels[:, data.d0:data.d1].clone()
    if data.is_fitting:
        effective = data.filter_st_samples(effective)
        # The readout needs a usable label cross section. Retain unlabeled stocks for JEPA.
        observed = torch.isfinite(data.y_std[:, data.step_idx, 0]) & effective
        effective &= observed.sum(0) > 50
    data.display_loader_static_stats({'day': data.datas.x['day'].values[:, data.d0:data.d1]}, effective)
    y, w = data.data_operator.standardize_y(data.y_std, effective, data.step_idx)
    data.y_std[:, data.step_idx] = y
    splits = data.data_operator.split_sample(effective, torch.arange(len(effective)), data.step_idx)
    snapshots: dict[int, RidgeSnapshot] = {}
    reference = None
    if data.is_fitting:
        boundary = int(times[len(splits['train'])])
        model_cut = int(np.searchsorted(panel.dates, data.model_date))
        yearly: dict[int, RidgeSnapshot] = {}
        for split, limit in (('train', boundary), ('valid', model_cut)):
            for indices in splits[split]:
                if len(indices) <= 50:
                    continue
                t = int(indices[0, 1]) + data.d0
                end = t + FUTURE_DAYS
                if end >= limit:
                    raise ValueError(f'JEPA {split} target crosses its split boundary')
                if data.config.model_module == 'stock_jepa_v3':
                    # A five-day path only needs the entry and five subsequent closes.
                    enough = panel.observed[indices[:, 0], t + 1:t + 7].all(1).sum() >= 4
                else:
                    enough = panel.target_ok[indices[:, 0], end].sum() >= 2
                if not enough:
                    raise ValueError(f'Insufficient observed JEPA targets for {panel.dates[t]}')
                year = int(panel.dates[t]) // 10000
                stop = int(np.searchsorted(panel.dates, year * 10000 + 101)) if split == 'train' else boundary
                if stop not in yearly:
                    yearly[stop] = panel.calibration(stop)
                    data.logger.note(f'JEPA ridge before {panel.dates[stop]}: {yearly[stop].count} observations', vb=1)
                snapshots[t] = yearly[stop]
        if boundary in yearly:
            reference = yearly[boundary].pack().float()

    data.storage.del_group(data.stage)
    data.loader_dates[data.stage] = []
    for split, samples in splits.items():
        keys = []
        offset = len(splits['train']) if split == 'valid' else 0
        for index, indices in enumerate(samples):
            if len(indices) <= 50:
                continue
            rows = indices[:, 0]
            slot = index + offset
            t = int(times[slot])
            # Only the current row and metadata are stored, independent of sequence length.
            batch = BatchInput(panel.asset[rows, t], y[rows, slot], None if w is None else w[rows, slot],
                               indices, effective[rows, slot], data.y_date, data.y_secid)
            key = f'{split}.{index}'
            data.storage.save(batch, key, group=data.stage)
            keys.append(key)
            if not data.is_fitting:
                data.loader_dates[split].append(int(panel.dates[t]))
        data.loader_dict[split] = _JEPALoader(data, keys, split, panel, snapshots, reference)
