"""Align scalar input frames on the training grid and apply daily preprocessing."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from src.res.model.config.final_source import final_weights
from src.res.model.lifecycle.final_source import FinalSource
from src.shared.numeric.linear import weighted_components

if TYPE_CHECKING:
    from src.res.model.prediction.predictor import ArchivedPredictorModel

__all__ = ['FinalInputLoader', 'prepare_final_values']


def prepare_final_values(values: torch.Tensor, precursor: str, weights) -> torch.Tensor:
    """Ignore wholly absent daily components, then use their common finite stocks."""
    if values.ndim != 3:
        raise ValueError('Expected final values with stock, date, source axes')
    if precursor not in ('none', 'normal', 'percentile'):
        raise ValueError(f'Unknown final precursor: {precursor}')
    w = final_weights(weights, values.shape[-1])
    raw = values.detach().cpu().numpy().astype(float, copy=True)
    result = np.full_like(raw, np.nan)
    for date in range(raw.shape[1]):
        active = (w != 0) & np.isfinite(raw[:, date, :]).any(axis=0)
        if not active.any():
            continue
        # Indexing active columns separately keeps the [stock, component] axes.
        mask = np.isfinite(raw[:, date, :][:, active]).all(axis=1)
        if not mask.any():
            continue
        x = raw[mask, date, :].copy()
        x[:, ~active] = 0
        if precursor == 'normal':
            mean = x.mean(axis=0)
            std = x.std(axis=0, ddof=0)
            x = np.divide(x - mean, std, out=np.zeros_like(x), where=std > 0)
            x = x.clip(-3.5, 3.5)
        elif precursor == 'percentile':
            x = pd.DataFrame(x).rank(method='average', pct=True).to_numpy()
        daily_weights = w.copy()
        daily_weights[~active] = 0
        if isinstance(weights, str) and weights == 'equal':
            daily_weights[active] = 1.0 / active.sum()
        result[mask, date, :] = weighted_components(x, daily_weights)
    return torch.as_tensor(result, dtype=values.dtype, device=values.device)


class FinalInputLoader:
    """Per-DataModule raw cache; preprocessing never mutates source caches."""
    def __init__(self, config, *, predictor_type: type[ArchivedPredictorModel] | None = None):
        self.config = config
        self.predictor_type = predictor_type
        self.sources = {key: FinalSource.parse(key) for key in config.input_final_types}
        self.frames: dict[str, pd.DataFrame] = {}
        self.loaded_dates: dict[str, set[int]] = {key: set() for key in self.sources}
        self.refreshed_dates: dict[str, set[int]] = {}
        self.coverage_by_date: dict[int, int] = {}
        self.source_dates: dict[str, set[int]] = {key: set() for key in self.sources}

    def validate_coverage(self, dates):
        """Check the whole attempted test period, never an individual empty batch."""
        attempted = sorted(set(map(int, dates)) & self.coverage_by_date.keys())
        if not attempted:
            return 'Final inputs: no new dates to evaluate'
        period = f'{attempted[0]}..{attempted[-1]}'
        weights = final_weights(self.config.input_final_weights, len(self.sources))
        absent = [key for key, weight in zip(self.sources, weights)
                  if weight and not self.source_dates[key].intersection(attempted)]
        skipped = [date for date in attempted if not self.coverage_by_date[date]]
        if len(skipped) == len(attempted):
            reason = 'no finite values' if len(absent) == np.count_nonzero(weights) else 'no common finite stocks'
            raise ValueError(f'Final sources {list(self.sources)}: {reason} during {period}')
        skipped_note = str(skipped) if len(skipped) <= 10 else f'{len(skipped)} dates ({skipped[:3]} ... {skipped[-3:]})'
        return (f'Final coverage {period}: {len(attempted) - len(skipped)}/{len(attempted)} usable dates; '
                f'skipped dates: {skipped_note}; ignored empty components: {absent}')

    def blocks(self, dates, secid, align_date):
        from src.data.util import DataBlock
        dates = np.unique(dates)
        weights = final_weights(self.config.input_final_weights, len(self.sources))
        blocks = {}
        for i, (key, source) in enumerate(self.sources.items()):
            pending = np.array(sorted(set(dates) - self.loaded_dates[key]), dtype=int)
            if len(pending) and weights[i] != 0:
                if source.kind == 'model_pred' and self.config.input_final_refresh:
                    refreshed = self.refreshed_dates.setdefault(source.reference, set())
                    fresh = np.array([d for d in pending if d not in refreshed], dtype=int)
                    cached = np.array([d for d in pending if d in refreshed], dtype=int)
                    pieces = []
                    if len(fresh):
                        pieces.append(source.frame(fresh, refresh=True, predictor_type=self.predictor_type))
                        refreshed.update(fresh)
                    if len(cached):
                        pieces.append(source.frame(cached, refresh=False, predictor_type=self.predictor_type))
                    frame = pd.concat(pieces, ignore_index=True)
                else:
                    frame = source.frame(pending, predictor_type=self.predictor_type)
                old = self.frames.get(key)
                self.frames[key] = (frame if old is None or old.empty else old if frame.empty
                                    else pd.concat([old, frame], ignore_index=True))
            self.loaded_dates[key].update(pending)
            frame = self.frames.get(key, pd.DataFrame(columns=['secid', 'date', 'value']))
            frame = frame.loc[frame.date.isin(dates)]
            # Explicit grids preserve missing days/stocks even for wholly empty sources.
            index = pd.MultiIndex.from_product([list(secid), dates.tolist()], names=['secid', 'date'])
            panel = frame.set_index(['secid', 'date'])[['value']].reindex(index).astype(float)
            blocks[key] = DataBlock.from_pandas(panel)
        values = torch.stack([b.values[:, :, 0, 0] for b in blocks.values()], dim=-1)
        for i, key in enumerate(self.sources):
            finite_dates = torch.isfinite(values[..., i]).any(dim=0).cpu().numpy()
            self.source_dates[key].update(map(int, dates[finite_dates]))
        values = prepare_final_values(values, self.config.input_final_precursor, self.config.input_final_weights)
        self.coverage = torch.isfinite(values).all(dim=-1).sum(dim=0).tolist()
        self.coverage_by_date.update(zip(map(int, dates), self.coverage))
        for i, (key, block) in enumerate(blocks.items()):
            block.update(values=values[..., i, None, None], feature=[key], inplace=True)
            blocks[key] = block.align_secid_date(secid, align_date)
        return blocks
