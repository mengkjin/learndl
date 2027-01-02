"""
Special operations for data module datas.
Includes:
- PrenormOperator: prenorm operator for data module datas
  - prenorm data according to the prenorm method : divlast, histnorm, channelnorm
- DataOperator: operations for data module datas
  - standardize y and weight
  - rolling rotation
  - finite position
  - split sample
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Any
from numpy.random import permutation
from torch.utils.data import BatchSampler

from src.proj import Base , CALENDAR
from src.shared.numeric.tensor import nanmedian , standardize , rank_pct
from src.data.util import residual_labels
from src.data.preprocess import PrePros , PreProHistNorm
from src.res.model.config.config import ModelConfig
from src.res.model.config.label_spec import LabelSpec

from .batch_input_loader import DataloaderParam
from .module_data import SHARED_INPUT_KEYS

__all__ = ['DataOperator']


class DataOperator:
    """operations for data module datas"""
    FeatureSuffixes : tuple[str,...] = ('_is_available' , '_is_missing')

    def __init__(self, config: ModelConfig , loader_param: DataloaderParam | None = None):
        self.config = config
        self.loader_param = loader_param or DataloaderParam()

    def __repr__(self):
        return f'{self.__class__.__name__}(config={self.config})'

    def update_loader_param(self , loader_param: DataloaderParam):
        self.loader_param = loader_param

    @property
    def stage(self) -> Base.lit.StageAll:
        return self.loader_param.stage

    @property
    def seq_lens(self) -> dict[str,int]:
        return self.loader_param.seqlens

    @property
    def seq_steps(self) -> dict[str,int]:
        return self.config.seq_steps

    def get_seqlen_step(self , key : str | None) -> tuple[int,int]:
        """get seqlen and step for a given key"""
        if not key or key.endswith(self.FeatureSuffixes):
            return 1 , 1
        else:
            assert key in self.seq_lens and key in self.seq_steps , (key , self.seq_lens , self.seq_steps)
            return self.seq_lens[key] , self.seq_steps[key]

    @staticmethod
    def _index1_date_window(
        index1 : torch.Tensor , window : int , date_len : int
    ) -> tuple[int , int , torch.Tensor]:
        """Return ``[start, end)`` slice bounds and ``index1`` relative to ``start`` for rolling checks."""
        idx_min = int(index1.min().item())
        idx_max = int(index1.max().item())
        start = max(0 , idx_min - window + 1)
        end = min(date_len , idx_max + 1)
        return start , end , index1 - start

    @staticmethod
    def parse_label_horizon(label : str) -> tuple[int , int] | None:
        """Parse classic or fixed-next-day open/VWAP label horizons."""
        return LabelSpec.parse(label).horizon

    def standardize_y(
        self , y : torch.Tensor , effective : torch.Tensor | None = None , index1 : torch.Tensor | None = None , no_weight = False) -> tuple[torch.Tensor , torch.Tensor | None]:
        """Prepare labels at both loading stages, preserving raw returns when requested."""
        y = y[:,index1].clone() if index1 is not None else y.clone()
        normalization = getattr(self.config, 'label_normalization', 'standardize')
        if effective is not None:
            if normalization == 'standardize':
                y.nan_to_num_(0)
            y[~effective] = torch.nan
        if normalization == 'standardize':
            y = standardize(y , dim=0)
        elif normalization == 'standardize_first':
            # Stocks are axis 0. Preserve missing observations and the joint-return target.
            first = y[..., 0]
            first.masked_fill_(~torch.isfinite(first), torch.nan)
            if first.numel():
                # Subtract an observed value so a constant date centers to exactly zero.
                origin = first.nan_to_num(nan=torch.inf).amin(dim=0)
                y[..., 0] = standardize(first - origin, dim=0)
        elif normalization != 'raw':
            raise ValueError(f'Invalid label normalization: {normalization}')
        weight_scheme = self.config.weight_scheme(self.stage , no_weight)
        w = self.label_weighting(weight_scheme , y)
        return y, w

    def label_weighting(self , weight_scheme : Base.lit.ConfigWeightScheme , y : torch.Tensor) -> torch.Tensor | None:
        """weighting for label"""
        if weight_scheme == 'equal' or y.isnan().all().item():
            return None
        if weight_scheme == 'top':
            w = torch.ones_like(y)
            try:
                w[y > nanmedian(y , dim=0 , keepdim=True)] = 2
            except Exception:
                w[y > nanmedian(y)] = 2
        elif weight_scheme == 'polar':
            y_rank = rank_pct(y , dim = 0)
            w = torch.abs(2 * y_rank - 1).square().clamp(0.25 , 1)
        else:
            raise ValueError(f'Invalid weight scheme: {weight_scheme}')
        return w

    def rolling_rotation(
        self , key : str | None , x : torch.Tensor ,
        index0 : torch.Tensor | Any , index1 : torch.Tensor | Any , * ,
        dim = 1 , squeeze_out = True
    ) -> torch.Tensor:
        """rotate [stock , date , inday , feature] to [sample , rolling sequence (by step) , inday , feature]"""

        seqlen , step = self.get_seqlen_step(key)
        assert x.ndim == 4 , x.ndim
        assert len(index0) == len(index1) , (index0 , index1)
        assert index1.max() < x.shape[dim] , (index1.max() , x.shape)
        assert index1.min() >= seqlen * step - 1 , (index1.min() , seqlen , step)

        try:
            start = max(0 , index1.min().item() - seqlen * step + 1)
            end = min(x.shape[dim] , index1.max().item() + 1)
            new_index1 = index1 - start + 1 - seqlen * step
            new_x = x[:,start:end].unfold(dim , seqlen * step , 1)[index0 , new_index1].\
                permute(0,3,1,2)[:,step-1::step] # [stock , seqlen (by step) , inday , feature]
        except MemoryError:
            new_x = torch.stack([x[index0 , index1 + (i + 1 - seqlen) * step] for i in range(seqlen)],dim=dim)

        assert new_x.shape[1] == seqlen , (new_x.shape[1] , seqlen)
        if squeeze_out:
            new_x = new_x.squeeze(-2)
        return new_x

    def model_x_input(self , x : dict[str,torch.Tensor]) -> dict[str,torch.Tensor]:
        """
        return model x input, the raw x for nn / factor, and add is_missing flag for each x for boost
        """
        if self.config.module_type == 'nn':
            return x
        elif self.config.module_type == 'boost':
            available_tensors : dict[str,torch.Tensor] = {}
            for key ,value in x.items():
                sum_dim = tuple(range(2,value.ndim))
                available_tensors[key] = (~value.sum(dim = sum_dim).isnan()).to(dtype = torch.float32)

            available = torch.stack([v for v in available_tensors.values()], dim = -1).any(dim = -1)

            for key , available_tensor in available_tensors.items():
                available_tensor[~available] = torch.nan

            new_x : dict[str,torch.Tensor] = {}
            for key , raw_x in x.items():
                new_x[key] = raw_x
                new_x[f'{key}_is_available'] = available_tensors[key][:,:,None,None]

            return new_x
        else:
            return x

    def fill_y_zero_no_trade(
        self ,
        y : torch.Tensor ,
        dates : np.ndarray ,
        secids : np.ndarray ,
        label_names : list[str] ,
        coverage : torch.Tensor | None = None ,
    ) -> torch.Tensor:
        """
        Fill y NaN with 0 when the name is in the risk residual universe at label end date.

        Distinguishes ``no forward trade ≈ 0 return`` (keep) from ``not in risk
        residual universe`` (leave NaN / discard).  Does not require labels dump
        recalculation.
        ``coverage`` excludes holes introduced when aligning label sources.
        """
        if y.ndim != 3:
            raise ValueError(f'Expected y shape (secid, date, label), got {tuple(y.shape)}')
        assert y.shape[0] == len(secids) and y.shape[1] == len(dates) and y.shape[2] == len(label_names) , (
            y.shape , len(secids) , len(dates) , len(label_names) ,
        )
        y = y.clone()
        nan_any = ~torch.isfinite(y)
        if coverage is not None:
            if coverage.shape != y.shape:
                raise ValueError(f'Label coverage shape {coverage.shape} != {y.shape}')
            nan_any &= coverage.to(device=y.device, dtype=torch.bool)
        if not bool(nan_any.any().item()):
            return y

        from src.data.loader import RISK

        secids_arr = np.asarray(secids)
        dates_arr = np.asarray(dates).astype(int)
        res_univ_cache : dict[int , np.ndarray] = {}

        for li , name in enumerate(label_names):
            spec = LabelSpec.parse(name)
            if spec.source == 'y_raw5' or (
                residual_labels.ACTIVE_RESIDUAL_POLICY == residual_labels.ResidualPolicy.HOLDING
                and spec.feature.startswith('res_lag')
            ):
                # Membership on the last date cannot establish a complete holding window.
                continue
            parsed = self.parse_label_horizon(name)
            if parsed is None:
                continue
            lag , days = parsed
            col_nan = nan_any[: , : , li]
            if not bool(col_nan.any().item()):
                continue
            for ti in torch.where(col_nan.any(dim = 0))[0].tolist():
                date = int(dates_arr[ti])
                d0 = (CALENDAR.td(date) + lag).as_int()
                d1 = CALENDAR.td(d0 , days).as_int()
                if d1 not in res_univ_cache:
                    res = RISK.get_res(d1)
                    if res is None or getattr(res , 'empty' , False):
                        res_univ_cache[d1] = np.array([] , dtype = secids_arr.dtype)
                    elif 'secid' in res.columns:
                        res_univ_cache[d1] = res['secid'].to_numpy()
                    else:
                        res_univ_cache[d1] = res.index.to_numpy()
                in_univ = np.isin(secids_arr , res_univ_cache[d1])
                fill = col_nan[: , ti].cpu().numpy() & in_univ
                if fill.any():
                    y[torch.as_tensor(fill , device = y.device) , ti , li] = 0
        return y

    def effective_samples(
        self ,
        x : dict[str,torch.Tensor] ,
        y : torch.Tensor | None ,
        index1 : torch.Tensor ,
        x_finite : dict[str , torch.Tensor] | None = None ,
    ) -> torch.Tensor | None:
        """
        return effective sample position (with shape of len(index[0]) * step_len) the first 2 dims
        effective sample:
            1. x (NN): pre-fill nan_ratio <= max_nan_ratio, AND post-fill window fully finite
               (residual align/autofill holes and Inf must not enter training)
            2. x should be active, that is for any channel, block of seq_len * inday should be changing
        x : filled (or raw) panel used for DivLast / active checks and for training
        y : endpoint non-nan if y is not None
        x_finite : pre-fill finite masks (same shape as raw x); NN nan_ratio is computed from these
        """
        effs : list[torch.Tensor] = []
        if x:
            if self.config.module_type == 'nn':
                finites = [
                    self.finite_position(
                        k , v , index1 ,
                        finite_mask = None if x_finite is None else x_finite.get(k) ,
                    )
                    for k , v in x.items() if k not in SHARED_INPUT_KEYS
                ]
                if not finites:
                    raise ValueError('Shared input requires a per-stock input block')
                eff = torch.stack(finites , dim = -1).all(dim=-1)
                if 'market63' in x:
                    # A missing index session excludes the whole date, without
                    # expanding the 63 channels to a stock-sized panel.
                    eff &= torch.isfinite(x['market63'][0, index1]).flatten(1).all(-1)
                effs.append(eff)
            elif self.config.module_type == 'boost':
                finites : list[torch.Tensor] = []
                for k , v in x.items():
                    if k.endswith(self.FeatureSuffixes):
                        continue
                    if f'{k}_is_available' in x:
                        available_tensor = x[f'{k}_is_available'][:,index1]
                        finites.append(available_tensor.eq(1).squeeze())
                    else:
                        finites.append(self.finite_position(k , v , index1))
                eff = torch.stack(finites , dim = -1).any(dim=-1)
                effs.append(eff)
            else:
                pass
            if self.config.input_data_types:
                keys = [k for k in x if k not in ('alpha158', *SHARED_INPUT_KEYS)
                        and k in self.config.input_data_types and not PrePros.allow_inactive(k)]
                if keys:
                    eff = torch.stack([self.active_position(k , x[k] , index1) for k in keys] , dim = -1).any(dim=-1)
                    effs.append(eff)
        if 'factorseq' in x:
            stock = x['factorseq']
            compact = stock.shape[-1] == 132 or self.config.Param.get('input.factor_sequence.view') == 'compact'
            k = stock.shape[-1] // (4 if compact else 10)
            effs.append((stock[:,index1,...,k:2*k] > 0).flatten(2).any(-1))
        final_keys = getattr(self.config, 'input_final_types', [])
        if final_keys:
            effs.append(torch.stack([
                torch.isfinite(x[key][:, index1]).flatten(2).all(dim=-1)
                for key in final_keys
            ], dim=-1).all(dim=-1))
        if y is not None:
            y_check = y.unsqueeze(-1) if y.ndim == 2 else y
            eff = self.finite_position(None , y_check , index1)
            effs.append(eff)
        if effs:
            return torch.stack(effs , dim = -1).all(dim = -1)
        else:
            return None

    def nan_ratio_from_finite(
        self , key : str | None , finite_mask : torch.Tensor , index1 : torch.Tensor
    ) -> torch.Tensor:
        """
        Per-sample NaN ratio from a bool finite mask (True = finite).

        Ratio = (~finite).sum / (seqlen * per_day_numel) on the same stepped
        lookback window used by ``finite_position`` / ``rolling_rotation``.
        """
        seqlen , step = self.get_seqlen_step(key)
        assert finite_mask.ndim > 2 , finite_mask.ndim
        assert finite_mask.dtype == torch.bool , finite_mask.dtype
        window = seqlen * step
        per_day = int(np.prod(finite_mask.shape[2:]))
        denom = float(seqlen * per_day)
        if window == 1:
            start , end , rel_index1 = self._index1_date_window(index1 , 1 , finite_mask.shape[1])
            day_nan = (~finite_mask[:,start:end]).sum(dim = tuple(range(2 , finite_mask.ndim)))
            return day_nan[:,rel_index1].to(dtype = torch.float32) / denom

        start , end , rel_index1 = self._index1_date_window(index1 , window , finite_mask.shape[1])
        day_nan = (~finite_mask[:,start:end]).sum(dim = tuple(range(2 , finite_mask.ndim)))
        pad_nan = torch.nn.functional.pad(day_nan , (window - 1 , 0) , value = per_day)
        try:
            win = pad_nan.unfold(1 , window , 1)[..., step - 1::step][:,rel_index1]
            return win.sum(dim = -1).to(dtype = torch.float32) / denom
        except MemoryError:
            abs_index1 = index1
            total = torch.zeros((len(finite_mask) , len(index1)) , dtype = torch.float32 , device = finite_mask.device)
            for i in range(seqlen):
                total += pad_nan[:,abs_index1 - start + (i + 1) * step - 1].to(dtype = torch.float32)
            return total / denom

    def finite_position(
        self ,
        key : str | None ,
        data : torch.Tensor ,
        index1 : torch.Tensor ,
        finite_mask : torch.Tensor | None = None ,
    ) -> torch.Tensor:
        """
        Return finite/valid position (shape: n_sec × len(index1)).

        For NN x keys: ``nan_ratio(finite_mask) <= max_nan_ratio`` (default 0 ≡
        require_all). When ``max_nan_ratio > 0`` and a pre-fill ``finite_mask`` is
        provided, also require the filled ``data`` window to be fully finite
        (forward autofill cannot fix leading NaNs). Then DivLast endpoint check
        on ``data``. For y / boost: legacy any/all finite on ``data``.
        """
        require_all = self.config.module_type == 'nn'
        endpoint_nonzero = PreProHistNorm.is_divlast(key)
        seqlen , step = self.get_seqlen_step(key)
        assert data.ndim > 2 , data.ndim
        window = seqlen * step
        sum_dim = tuple(range(2,data.ndim))

        if require_all and key is not None:
            max_nan = self.config.input_verify_x_max_nan_ratio
            # Pre-fill mask (or post-fill data if none): admit holes up to max_nan_ratio.
            pre = finite_mask if finite_mask is not None else torch.isfinite(data)
            finite = self.nan_ratio_from_finite(key , pre , index1) <= max_nan
            # After autofill (or when no fill), the training window must be fully
            # finite. Residual NaN/Inf from align holes, leading IPO gaps, or
            # float overflow must not enter NN batches.
            post_ok = self.nan_ratio_from_finite(
                key , torch.isfinite(data) , index1 ,
            ) <= 0
            finite = finite & post_ok
        elif window == 1:
            start , end , rel_index1 = self._index1_date_window(index1 , 1 , data.shape[1])
            data_slice = data[:,start:end]
            if require_all:
                fin = data_slice.sum(sum_dim).isfinite()
            else:
                fin = ~data_slice.isnan().all(sum_dim)
            finite = fin[:,rel_index1]
        else:
            start , end , rel_index1 = self._index1_date_window(index1 , window , data.shape[1])
            data_slice = data[:,start:end]
            if require_all:
                fin = data_slice.sum(sum_dim).isfinite()
            else:
                fin = ~data_slice.isnan().all(sum_dim)
            pad_fin = torch.nn.functional.pad(fin, (window - 1,0) , value = False)
            try:
                finite = pad_fin.unfold(1,window,1)[...,step-1::step][:,rel_index1]
                finite = finite.all(dim=-1) if require_all else finite.any(dim=-1)
            except MemoryError:
                abs_index1 = index1
                if require_all:
                    finite = torch.full((len(data),len(index1)), True).to(dtype = torch.bool , device = data.device)
                    for i in range(seqlen):
                        finite &= pad_fin[:,abs_index1 - start + (i + 1) * step - 1]
                else:
                    finite = torch.full((len(data),len(index1)), False).to(dtype = torch.bool , device = data.device)
                    for i in range(seqlen):
                        finite |= pad_fin[:,abs_index1 - start + (i + 1) * step - 1]
        if endpoint_nonzero:
            finite &= data[:,index1].not_equal(0).all(sum_dim)
        return finite

    def active_position(self , key : str | None , data : torch.Tensor , index1 : torch.Tensor) -> torch.Tensor:
        """return active position (with shape of len(index[0]) * step_len) the first 2 dims"""
        seqlen , step = self.get_seqlen_step(key)
        assert data.ndim > 2 , data.ndim
        window = seqlen * step
        if window <= 2:
            return torch.full((len(data),len(index1)) , True).to(dtype = torch.bool , device = data.device)

        start , end , rel_index1 = self._index1_date_window(index1 , window , data.shape[1])
        data_slice = data[:,start:end]
        reduce_dim = tuple(range(2 , data_slice.ndim - 1))
        if data_slice.ndim == 3:
            avg = data_slice
            pos_std = torch.full(avg.shape[:2] , False).to(dtype = torch.bool , device = data.device)
        else:
            avg = data_slice.mean(dim = reduce_dim)
            pos_std = (data_slice.std(dim = reduce_dim , unbiased = False) > 0).any(-1)

        pad_avg = torch.nn.functional.pad(avg, (0 , 0 , window - 1 , 0) , mode = 'replicate')
        pad_std = torch.nn.functional.pad(pos_std, (window - 1 , 0) , value = 0)
        try:
            windows = pad_avg.unfold(1 , window , 1)[...,step-1::step][:,rel_index1]
            moving_avg = self._rolling_feature_activity(windows)
            moving_std = (pad_std.unfold(1 , window , 1)[...,step-1::step][:,rel_index1] > 0).any(-1)
            active = moving_avg | moving_std
        except MemoryError:
            active = torch.full((len(data),len(index1)), False).to(dtype = torch.bool , device = data.device)
            avg_benchmark = pad_avg[:,rel_index1 + step - 1]
            for i in range(seqlen):
                active |= (pad_avg[:,rel_index1 + (i + 1) * step - 1] - avg_benchmark).to(torch.bool).any(-1)
                active |= pad_std[:,rel_index1 + (i + 1) * step - 1] > 0
        return active.nan_to_num_(False)

    @staticmethod
    def _rolling_feature_activity(windows : torch.Tensor) -> torch.Tensor:
        """Whether any feature shows cross-sectional dispersion at any step in a rolling window."""
        feat_dim = windows.shape[-1]
        if feat_dim <= 1:
            return (windows.std(dim = -1 , unbiased = False) > 0).any(-1)
        chunk = 32
        active = torch.zeros(windows.shape[:-2] , dtype = torch.bool , device = windows.device)
        for f0 in range(0 , feat_dim , chunk):
            sub = windows[..., f0:f0 + chunk]
            active |= (sub.std(dim = -1 , unbiased = False) > 0).any(-1)
        return active

    def split_sample(self , effective : torch.Tensor , index0 : torch.Tensor , index1 : torch.Tensor) -> dict[str,list[torch.Tensor]]:
        """
        update index of train/valid sub-samples of flattened all-samples(with in 0:len(index[0]) * step_len - 1)
        sample_tensor should be boolean tensor , True indicates non

        train/valid sample method: sequential , both_shuffle , train_shuffle
        test sample method: sequential
        """
        sample_method = self.config.sample_method
        train_ratio = self.config.train_ratio
        purge = int(getattr(self.config, 'Param', {}).get('train.dataloader.purge_horizon', 0))
        if purge < 0:
            raise ValueError('Negative purge horizon')
        batch_size = self.config.batch_size
        l0 , l1 = effective.shape[:2]
        pos = torch.stack([index0.repeat_interleave(l1) , index1.repeat(l0)] , -1).reshape(l0,l1,2)

        def _shuffle(i , bs = batch_size):
            return [i[p] for p in BatchSampler(permutation(np.arange(len(i))) , bs , drop_last=False)]
        def _sequential(beg , end):
            return [pos[:,j][effective[:,j]] for j in range(beg , end)]

        sample_index = {}
        if self.stage == 'fit':
            valid_days = int(getattr(self.config, 'Param', {}).get('train.dataloader.valid_days', 0))
            if valid_days and not self.config.short_test:
                if valid_days < 0 or valid_days + purge >= l1 or (index1[1:] - index1[:-1] != 1).any():
                    raise ValueError('Fixed validation requires enough consecutive daily samples')
                sep = l1 - valid_days
            elif getattr(self.config, 'model_module', None) == 'ht_master' and not self.config.short_test:
                sep = l1 - 240
                if sep - purge < 720:
                    raise ValueError('HTM requires three training years and one validation year')
            else:
                sep = int(l1 * train_ratio)
            assert sep > 0 and sep < l1 , (sep , l1 , train_ratio)
            if purge:
                effective = effective.clone()
                # index1 is the true trading-date position, not the sampled row number.
                # Strict inequality: endpoint on the first validation date is excluded.
                effective[:, :sep] &= (index1[:sep] + purge < index1[sep])[None, :]
                if not effective[:, :sep].any():
                    raise ValueError('Purge removed every training sample')
            if sample_method == 'both_shuffle':
                sample_index['train'] = _shuffle(pos[:,:sep][effective[:,:sep]])
                sample_index['valid'] = _shuffle(pos[:,sep:][effective[:,sep:]])
            elif sample_method == 'train_shuffle':
                sample_index['train'] = _shuffle(pos[:,:sep][effective[:,:sep]])
                sample_index['valid'] = _sequential(sep , l1)
            elif sample_method == 'sequential':
                sample_index['train'] = _sequential(0 , sep)
                sample_index['valid'] = _sequential(sep , l1)
            else:
                raise ValueError(f'Invalid sample method: {sample_method}')
        else:
            sample_index[self.stage] = _sequential(0 , l1)

        return sample_index
