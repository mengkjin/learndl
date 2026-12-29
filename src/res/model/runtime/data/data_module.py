"""
Data module for the project
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import gc , torch

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property
from typing import Any , Callable, TYPE_CHECKING
from pathlib import Path

from src.proj import CALENDAR , DB , Const, MACHINE , Base , Proj , Dates

from src.shared.numeric.basic import match_values
from src.res.model.runtime.core import BatchInput
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.storage import TorchFileStorage , StoredTorchFileLoader
from src.res.model.runtime.trainer import BaseTrainer
from src.shared.numeric.ht_master import COLUMNS as HT_KEYS
from .module_data import ModuleData, SHARED_INPUT_KEYS
from .dynamic_buffer import DynamicDataBuffer
from .batch_input_loader import DataloaderParam , BatchInputLoader
from .data_callback import DataCallbacks
from .operations import DataOperator
from .prenorm import PrenormOperator
from ..hidden_provenance import checkpoint
from ..hidden_source import (
    hold_hidden_sources, resolve_hidden_sources,
)

if TYPE_CHECKING:
    from src.res.model.model_module.application.predictor import ArchivedPredictorModel
    from .jepa import JEPAPanel

__all__ = ['DataModule']


class _IndexedRowLoader(StoredTorchFileLoader):
    """Expand the stored row numbers only for the batch being consumed."""

    rows: torch.Tensor

    def _expand(self, batch: BatchInput) -> BatchInput:
        if isinstance(batch.x, torch.Tensor):
            return replace(batch, x=self.rows[batch.x.squeeze(-1).long()])
        indices, market = batch.x
        return replace(batch, x=[self.rows[indices.squeeze(-1).long()], market])

    def __getitem__(self, i):
        return self._expand(super().__getitem__(i))

    def __iter__(self):
        for batch in super().__iter__():
            yield self._expand(batch)


class DataModule(Base.BoundLogger):
    """
    DataModule for model fitting / testing / predicting
    """
   
    # Populated by PredRecorder when preparing linear-model inference.
    linear_completed_dates: np.ndarray
    linear_known_empty_dates: np.ndarray
    resume_input: tuple[tuple[int, int], np.ndarray, list[tuple[Path, list[list[int]]]]] | None = None

    def __init__(
        self , config : ModelConfig | None = None , 
        use_data : Base.lit.DataBlockTimeFrames = 'fit' , * , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.config    : ModelConfig = config or ModelConfig(stage=0)
        self._use_data : Base.lit.DataBlockTimeFrames = use_data
        self.memory_tracker: Any | None = None

    def _memory_mark(self, phase: str, **details: Any) -> None:
        """Annotate the active trainer memory report without requiring one."""
        tracker = getattr(self, 'memory_tracker', None)
        if tracker is not None:
            tracker.mark(phase, **details)

    @classmethod
    def initialize(cls , trainer_or_config : BaseTrainer | ModelConfig | None = None , use_data : Base.lit.DataBlockTimeFrames = 'fit' , *args , **kwargs):
        if trainer_or_config is None:
            config = ModelConfig(stage=0)
            vb_level = kwargs.pop('vb_level' , 1)
        elif isinstance(trainer_or_config , BaseTrainer):
            config = trainer_or_config.config
            use_data = trainer_or_config.use_data
            vb_level = vb_level = kwargs.pop('vb_level' , trainer_or_config.vb_level + 1)
        elif isinstance(trainer_or_config , ModelConfig):
            config = trainer_or_config
            vb_level = kwargs.pop('vb_level' , 1)
        else:
            raise ValueError(f'Invalid trainer_or_config: {trainer_or_config}')
        data = cls(config , use_data = use_data , *args , vb_level = vb_level , **kwargs)
        if isinstance(trainer_or_config , BaseTrainer):
            for hook in ['on_before_batch_transfer' , 'on_after_batch_transfer']:
                data.register_callbacks(hook , *trainer_or_config.callback.get_implemented_hook_callables(hook))
        return data

    def print_out(self , vb_level : Base.lit.VerbosityLevel = 2 , min_key_len = 30):
        self.logger.stdout_pairs({'Use Data' : self.use_data} , title = 'Module Data Initiated:' , vb_level = vb_level , min_key_len = min_key_len)

    def __repr__(self): 
        keys =  self.input_keys
        if len(keys) >= 5: 
            keys_str = f'[{keys[0]},...,{keys[-1]}({len(keys)})]'
        else:
            keys_str = str(keys)
        return f'{self.__class__.__name__}(model_name={self.config.model_name},use_data={self.use_data},datas={keys_str})'    
    
    def no_need_to_load_data(self , use_data : Base.lit.DataBlockTimeFrames | None = None) -> bool:
        use_data = use_data or self._use_data
        if not hasattr(self , 'datas'):
            return False
        if self.datas.y_labels != self.config.labels:
            return False
        if self.datas.use_data == 'both' or self.datas.use_data == use_data:
            return True
        return False

    def target_use_data(self , use_data : Base.lit.DataBlockTimeFrames | None = None) -> Base.lit.DataBlockTimeFrames:
        use_data = use_data or self._use_data
        if not hasattr(self , 'datas'):
            return use_data
        if self.datas.use_data == 'both' or self.datas.use_data == use_data:
            return self.datas.use_data
        return 'both'

    def load_data(self , use_data : Base.lit.DataBlockTimeFrames | None = None):
        """load prepared data at training begin , only load data once in a fitting"""
        if 'market63' in self.input_keys_data:
            if self.config.module_type != 'nn' or self.config.sample_method != 'sequential':
                raise ValueError('market63 requires a sequential, single-date neural network batch')
            if self.config.seq_lens.get('market63') != 1 or self.config.seq_steps.get('market63') != 1:
                raise ValueError('market63 requires one shared row at the signal date')
        if self.config.model_module != 'ht_master' and any(
                k in HT_KEYS or k == 'market84' for k in self.input_keys_data):
            raise ValueError('Huatai stock and market histories require ht_master')
        if 'alpha158' in self.input_keys_data and self.config.model_module != 'master':
            raise ValueError('Raw alpha158 rows require MASTER cross-sectional scaling')
        if 'factorseq' in self.input_keys_data:
            keys = tuple(self.input_keys)
            if keys not in (
                ('factorseq',), ('factorseq', 'factorperf'), ('factorseq', 'factorperf', 'factormarket')
            ):
                raise ValueError('Invalid factor streams')
            if self.config.sample_method != 'sequential':
                raise ValueError('Factor sequence requires ordered streams and single-date sequential batches')
            if any(self.config.seq_steps.get(k,1) != 1 for k in keys):
                raise ValueError('Factor sequence v1 requires daily aligned windows')
            lens = self.config.seq_lens
            if 'factorperf' in keys and lens.get('factorperf', 0) < lens.get('factorseq', 0):
                raise ValueError('Factor performance must cover the stock window')
            if 'factormarket' in keys and lens.get('factorperf') != lens.get('factormarket'):
                modes = self.config.algo_config.Param.get('mode', [])
                legacy_current_market = (
                    self.config.model_module == 'factorseq_residual' and lens.get('factormarket') == 1
                    and modes in (['contextual_v4_market'], ['contextual_v4_events'])
                )
                v5_current_market = (
                    self.config.model_module == 'factorseq_contextual_v5'
                    and lens.get('factormarket') == 1 and lens.get('factorperf') == 60
                )
                if not (legacy_current_market or v5_current_market):
                    raise ValueError('Performance and market windows must match')
        if self.no_need_to_load_data(use_data):
            return self
        self._memory_mark('module_data_initialize_start')
        self.__dict__.pop('jepa_panel', None)
        self.datas = ModuleData.initialize(
            self.input_keys_data + self.input_keys_factor ,  self.config.labels , 
            use_data = self.target_use_data(use_data) ,
            factor_names = self.config.input_factor_names , 
            factor_start_dt = self.factor_start_dt , 
            factor_end_dt = self.factor_end_dt , 
            filter_secid = self.config.input_filter_secid , 
            filter_date = self.config.input_filter_date , 
            dtype = self.config.precision,
            factor_sequence_label_snapshot=self.config.Param.get('input.factor_sequence.label_snapshot'),
            factor_sequence_dataset=self.config.Param.get('input.factor_sequence.dataset'),
            require_observed_risk=self.config.model_module == 'astgnn_base',
            use_day_universe=self.config.model_module in ('stock_jepa_full', 'stock_jepa_v3'),
            factor_sequence_view=self.config.Param.get('input.factor_sequence.view','full'))

        self._memory_mark(
            'module_data_load_start', input_keys=self.input_keys,
            use_data=str(self.target_use_data(use_data)), precision=str(self.config.precision),
        )
        if self.resume_input is not None:
            from src.data.preprocess.resume_window import window_stamps
            self.datas.resume_bounds = self.resume_input[0]
            try:
                self.datas.load()
                if any(window_stamps(path) != stamp for path, stamp in self.resume_input[2]):
                    raise ValueError('preprocessed inputs changed during load')
            except (OSError, ValueError, KeyError) as error:
                self.logger.warning(f'Resume predict window unavailable; loading ordinary inputs: {error}')
                self.resume_input = None
                self.datas.resume_bounds = None
                self.datas.loaded = False
            else:
                self.logger.note(f'Resume inference inputs: predict window {self.resume_input[0]}', vb=1)
        self.datas.load()
        if self.config.model_module == 'master' and 'alpha158' not in self.datas.x:
            from src.data.preprocess.core import TRADE_FEAT
            from src.data.preprocess.processors.trade import PrePro_dayohlcv
            key = 'dayohlcv' if 'dayohlcv' in self.datas.x else 'day'
            columns = PrePro_dayohlcv.columns if key == 'dayohlcv' else TRADE_FEAT
            if tuple(self.datas.x[key].feature) != columns:
                raise ValueError(f'MASTER requires daily columns in order {columns}')
        self._memory_mark(
            'module_data_load_end',
            block_shapes={key: list(block.shape) for key, block in self.datas.blocks.items()},
        )
        self.logger.stdout(f'Data loaded, shape: {self.datas.shape}' , vb = 1)
        
        inputs = self.datas.x
        if self.datas.alpha158_rows is not None:
            # Infer feature width from the observation table, not its compact row index.
            inputs = inputs | {'alpha158': self.datas.alpha158_rows[:, None, None, :]}
        if self.datas.ht_rows is not None:
            key = next(k for k in inputs if k in HT_KEYS)
            inputs = inputs | {key: self.datas.ht_rows[:, None, None, :]}
        self.config.update_data_param(inputs)
        
        self.set_critical_dates()
        self.ensure_hidden_values()
        
        self._memory_mark('label_standardize_start', label_shape=list(self.datas.y.shape))
        self.labels = self.data_operator.standardize_y(self.datas.y.values.squeeze(2).clone() , no_weight = True)[0]
        self._memory_mark('label_standardize_end', standardized_shape=list(self.labels.shape))

        if self.config.module_type != 'linear':
            self.preload_final_inputs()

        if self.empty_x:
            self.logger.alert2(f'DataModule got empty x , fit and test stage will be skipped')
            self.logger.note(f'{self.input_type} input keys: {self.input_keys}' , vb = 1)
            if 'fit' in self.config.queue_of_stages:
                self.config.queue_of_stages.remove('fit')
            if 'test' in self.config.queue_of_stages:
                self.config.queue_of_stages.remove('test')
        return self

    def set_critical_dates(self):
        """set critical dates for model date list and test full dates"""
        full_axis = self.datas.date if self.resume_input is None else self.resume_input[1]
        dates = full_axis[(full_axis >= self.beg_date) & (full_axis <= self.end_date)]
        folds = self.config.Param.get('train.factor_sequence.folds', [])
        rolling = self.config.requires_fit and self.use_data != 'predict' and not folds
        # check if dates is align with CALENDAR
        if not len(dates) and not rolling:
            raise ValueError(f'dates is empty: {self.beg_date} , {self.end_date}')
        calendar_dates = CALENDAR.range(min(dates), max(dates), 'td') if len(dates) else dates
        if not np.isin(dates , calendar_dates).all() or not np.isin(calendar_dates , dates).all():
            self.logger.error(f'dates is not align with calendar dates!')
            if len(np.setdiff1d(dates , calendar_dates)) > 0:
                self.logger.alert1(f'dates not in calendar dates: {np.setdiff1d(dates , calendar_dates)}' , idt = 1 , vb = 1)
            if len(np.setdiff1d(calendar_dates , dates)) > 0:
                self.logger.alert1(f'calendar dates not in dates: {np.setdiff1d(calendar_dates , dates)}' , idt = 1 , vb = 1)
            if not MACHINE.platform_coding:
                raise ValueError(f'dates is not align with calendar dates!')
        self.data_dates = dates
        
        if not self.config.requires_fit:
            # previos month end (use calendar date)
            self.test_full_dates = dates
            self.model_date_list = CALENDAR.tds(CALENDAR.offset(dates // 100 * 100 + 1 , offset = -1 , type = 'cd'))
        else:
            self.test_full_dates = dates[1:]
            if self.use_data == 'predict':
                self.model_date_list = dates[:1]
            elif rolling:
                from src.res.model.runtime.lifecycle import ModelLifecycle
                self.model_date_list = np.asarray(ModelLifecycle.training_nodes(self.config, full_axis), dtype=int)
                if not len(self.model_date_list):
                    raise ValueError(f'No model dates with available fit history in {self.beg_date}..{self.end_date}')
                self.test_full_dates = dates[dates > self.model_date_list[0]]
                if not len(self.test_full_dates) and 'test' in self.config.queue_of_stages:
                    self.config.queue_of_stages.remove('test')

        if folds and self.use_data != 'predict':
            from src.res.model.runtime.lifecycle import ModelLifecycle
            self.model_date_list, self.test_full_dates = ModelLifecycle.fold_nodes(self.config, folds, dates)

    def ensure_hidden_values(self):
        """
        ensure the hidden block dates of the current model date are loaded
        this includes all fit dates (assume seqlen == 1) and test dates
        if current hidden block dates are insufficient, complete them in advance
        """
        if self.input_type not in ['hidden' , 'combo'] or not self.input_keys_hidden: 
            return
        import gc
        self.logger.stdout(f'Ensuring hidden values for {self.input_keys_hidden}')

        with Proj.vb.temporary_vb('max'), self.hidden_predictors('data') as predictors:
            for hd_key, hd_model in predictors:
                hd_model_hd_dates : dict[int,list[int]] = defaultdict(list)

                for model_date in self.model_date_list:
                    hd_model_date = self.hidden_checkpoint(hd_key, hd_model, int(model_date))

                    # fit dates
                    if 'fit' in self.config.queue_of_stages:
                        d1 = self.fit_history_end(model_date)
                        d0 = max(0, d1 - self.config.window - 1)
                        hd_model_hd_dates[hd_model_date].extend(self.datas.date[d0:d1][::self.config.interval].tolist())
                    
                    # test dates
                    next_model_date = self.next_model_date(model_date)
                    hd_model_hd_dates[hd_model_date].extend(self.test_full_dates[(self.test_full_dates <= next_model_date) & (self.test_full_dates >= model_date)].tolist())
                    
                for hd_model_date , hd_dates in hd_model_hd_dates.items():
                    hd_dates = np.unique(hd_dates)
                    hd_model.hidden_values(
                        hd_dates , hd_model_date , silent = False , print_dates = True , async_save = False ,
                        include_pred = self.config.input_hidden_include_pred)
                    hd_model.data.storage.del_all()
                    gc.collect()
                    torch.cuda.empty_cache()

    def preload_final_inputs(self):
        """Read and prepare final sources once, before any fit/test batches."""
        if not self.config.input_final_types:
            return
        from src.res.model.runtime.final_source import FinalInputLoader
        self._final_loader = FinalInputLoader(self.config)
        linear = self.config.module_type == 'linear'
        dates = self.linear_pending_dates if linear else self.datas.date
        if linear and not len(dates) and not len(self.linear_completed_dates):
            raise ValueError(f'Final inputs: no usable dates during {self.beg_date}..{self.end_date}')
        if len(dates):
            self.logger.note(f'Loading final inputs for {len(dates)} dates: {dates[0]}..{dates[-1]}', vb=1)
            self.datas.x.update(self._final_loader.blocks(dates, self.datas.secid, self.datas.date))
            self.config.update_data_param(self.datas.x)
            # Prepared tensors are retained; test batches never need the raw frames again.
            self._final_loader.frames.clear()
        self._final_preloaded = True
        if linear:
            usable = np.array([date for date in dates if self._final_loader.coverage_by_date[int(date)] > 0], dtype=int)
            if len(usable) or (len(dates) and not len(self.linear_completed_dates)):
                self.logger.note(self._final_loader.validate_coverage(dates), vb=1)
            elif len(dates):
                self.logger.note(f'Final inputs: no usable new dates in {dates[0]}..{dates[-1]}; keeping saved predictions', vb=1)
            else:
                self.logger.note('Final inputs: no new dates to evaluate', vb=1)
            self.linear_pending_dates = usable
            self.test_full_dates = np.union1d(self.linear_completed_dates, usable)
            self.model_date_list = np.unique(CALENDAR.tds(CALENDAR.offset(
                usable // 100 * 100 + 1, offset=-1, type='cd'))) if len(usable) else np.array([], dtype=int)
            if len(self.test_full_dates):
                self.logger.note(f'Linear effective test period: {self.test_full_dates[0]}..{self.test_full_dates[-1]} '
                                 f'({len(self.test_full_dates)} dates)', vb=1)


    def setup(
        self, stage : Base.lit.StageAll , 
        param : dict[str,Any] = {'seqlens' : {'day': 30 , '30m': 30 , 'style': 30}} , 
        model_date = -1 , **kwargs
    ) -> None:
        """
        setup data module for a given stage
        other kwargs:
            retro_start_date : int | None = None # start date for retrospective data , None means year start of model date
            retro_end_date : int | None = None # end date for retrospective data , None means year end of model date
        """
        if self.setup_new_param(stage , param , model_date , **kwargs):
            self.setup_loader_kwargs()
            self.setup_loader_inputs()
            self.setup_loader_static()
        if self.is_fitting:
            counts = {key: len(self.loader_dict[key]) for key in ('train', 'valid')}
            if not all(counts.values()):
                raise ValueError(
                    f'No usable fit batches: model_date={self.model_date}, '
                    f'inputs={self.input_keys}, seqlens={self.seq_lens}, batches={counts}. '
                    'Check DataBlock features/date coverage, labels, missing-value filters '
                    'and minimum batch size before training.'
                )

    def setup_new_param(
            self , stage : Base.lit.StageAll , 
            param : dict[str,Any] = {'seqlens' : {'day': 30 , '30m': 30 , 'style': 30}} , 
            model_date : int = -1 , retro_start_date : int | None = None , retro_end_date : int | None = None
        ) -> bool:
        assert self.use_data in ['fit' , 'both'] or stage in ['predict' , 'test' , 'retrospective'] , (self.use_data , stage)
        slens = self.config.seq_lens | param.get('seqlens',{})
        slens = {key:int(val) for key,val in slens.items() if key in self.input_keys}
        slens.update({key:int(val) for key,val in param.items() if key.endswith('_seq_len')})
        if 'market63' in slens and slens['market63'] != 1:
            raise ValueError('market63 requires sequence length 1, including algorithm overrides')
        
        if any(slens.get(key) != 1 for key in self.config.input_final_types):
            raise ValueError('Final inputs require sequence length 1, including algorithm overrides')
        assert slens , (self.config.seq_lens | param.get('seqlens',{}) , self.input_keys)
        loader_param = DataloaderParam(stage , model_date , slens , retro_start_date , retro_end_date)
        if self.loader_param == loader_param: 
            return False
        else:
            self.loader_param = loader_param
            self.data_operator = DataOperator(self.config , loader_param)
            return True

    def fit_history_end(self, model_date: int) -> int:
        """Exclusive fit bound; frozen splits validate their exact sample dates separately."""
        from src.res.model.runtime.lifecycle import ModelLifecycle
        cutoff = ModelLifecycle.fit_sample_cutoff(self.config, model_date)
        end = int(np.searchsorted(self.datas.date, cutoff, side='right'))
        if ('factorseq' in self.input_keys and (self.config.Param.get('train.factor_sequence.folds')
                or self.config.Param.get('train.factor_sequence.train_dates'))):
            return end
        if end == 0 or self.datas.date[end - 1] != cutoff:
            raise ValueError(f'Missing fit history through {cutoff} for model date {model_date}')
        for label in self.config.labels:
            horizon = DataOperator.parse_label_horizon(label)
            if horizon and sum(horizon) > self.config.skip_horizon + 1:
                raise ValueError(f'Label {label} crosses model date {model_date}; increase train.skip_horizon')
        # A label dump can contain calendar padding beyond its mature observations.
        last_labels = self.datas.y.values[:, end - 1]
        if not torch.isfinite(last_labels).any(dim=(0, 1)).all():
            raise ValueError(f'Missing fit labels on {cutoff} for model date {model_date}')
        return end

    def setup_loader_kwargs(self):
        assert all(k > 0 for k in self.seq_lens.values()) , self.seq_lens
        assert all(k > 0 for k in self.seq_steps.values()) , self.seq_steps
        y_keys = [k for k in self.seq_lens.keys() if k not in self.input_keys]
        y_extend = max([self.seq_lens[y] for y in y_keys]) if y_keys else 1
        x_extend = max([self.seq_lens[x] * self.seq_steps[x] for x in self.input_keys]) if self.input_keys else 1
        if getattr(self.config, 'model_module', None) == 'ht_master':
            # History is gathered from the full date grid, with explicit missing tokens.
            x_extend = 1
        d_extend = x_extend + y_extend - 1

        match self.stage:
            case 'fit':
                self.d1 = self.fit_history_end(self.model_date)
                self.d0 = max(0, self.d1 - self.config.window - d_extend)
            case 'predict' | 'test' | 'retrospective':
                if self.stage == 'retrospective':
                    start_date = self.loader_param.retro_start_date
                    end_date = self.loader_param.retro_end_date
                    possible_dates = self.datas.date
                else:
                    start_date = max(CALENDAR.cd(self.model_date , 1) , CALENDAR.td(self.config.resumed_max_pred_date , -1).as_int())
                    end_date = self.next_model_date(self.model_date)
                    possible_dates = self.test_full_dates
                    if self.config.module_type == 'linear':
                        start_date = CALENDAR.cd(self.model_date, 1)
                        possible_dates = self.linear_pending_dates
                    
                before_dates = self.datas.date[self.datas.date < min(possible_dates)][-y_extend:]
                possible_dates = np.concatenate([before_dates , possible_dates])
                self.early_test_dates = possible_dates[possible_dates < start_date][-(y_extend-1):] if y_extend > 1 else possible_dates[-1:-1]
                self.model_test_dates = possible_dates[(possible_dates >= start_date) & (possible_dates <= end_date)]
                test_dates = np.concatenate([self.early_test_dates , self.model_test_dates])
                
                if test_dates.size == 0:
                    self.d0 = len(self.datas.date) - x_extend
                    self.d1 = len(self.datas.date) - 1
                else:
                    self.d0 = max(np.where(self.datas.date == test_dates[0])[0][0] - x_extend + 1 , 0)
                    self.d1 = np.where(self.datas.date == test_dates[-1])[0][0] + 1
                test_dates = self.datas.date[self.d0 + x_extend - 1:self.d1]
            case _:
                raise KeyError(self.stage)

        self.step_len = (self.day_len - x_extend + 1) // self.data_step
        if self.step_len < 0:
            self.logger.error( 
                f'Step length is less than 0 ({self.step_len}) , stage: {self.stage} , '
                f'd0: {self.d0} , d1: {self.d1} , day_len: {self.day_len} , ' 
                f'data_len: {len(self.datas.date)} , x_extend: {x_extend} , data_step: {self.data_step}')
            self.logger.print_traceback_stack()
            raise ValueError(f'Step length is less than 0')
        self.step_idx = torch.flip(self.day_len - 1 - torch.arange(self.step_len) * self.data_step , [0])
        self.date_idx = self.d0 + self.step_idx

        if self.stage in ['predict' , 'test']:
            assert self.step_len == len(test_dates) , (self.step_len , len(test_dates))

    def setup_loader_inputs(self):
        """additional input prepare for hidden input"""
        self.setup_loader_inputs_hidden()
        self.setup_loader_inputs_final()

    def setup_loader_inputs_final(self):
        if not self.config.input_final_types:
            return
        if not getattr(self, '_final_preloaded', False):
            raise RuntimeError('Final inputs must be preloaded in data stage')

    def setup_loader_inputs_hidden(self):
        """additional input prepare for hidden input , calculate hiddens and temporary store them"""
        if self.input_type not in ['hidden' , 'combo'] or not self.input_keys_hidden: 
            return
        hd_dates = self.y_date[self.step_idx]

        with self.hidden_predictors(self.stage) as predictors:
            for hd_key, hd_model in predictors:
                model_date = self.hidden_checkpoint(hd_key, hd_model, int(self.model_date))
                bd_block = hd_model.hidden_block(
                    hd_dates, model_date, align_secid=self.datas.secid, align_date=self.datas.date,
                    async_save=False, include_pred=self.config.input_hidden_include_pred)
                self.datas.x[hd_key] = bd_block
        self.config.update_data_param(self.datas.x)

    @contextmanager
    def hidden_predictors(self, phase: str) -> Iterator[list[tuple[str, ArchivedPredictorModel]]]:
        from src.res.model.model_module.application.predictor import ArchivedPredictorModel

        config = self.config
        sources = config.value_dict.get('hidden_sources')
        if sources is None:
            sources = resolve_hidden_sources(config.base_path, config.input_hidden_types, phase=phase)
        with hold_hidden_sources(config.base_path, sources, phase=phase):
            yield [(key, ArchivedPredictorModel.from_hidden_source(source))
                   for key, source in zip(self.input_keys_hidden, sources, strict=True)]

    def hidden_checkpoint(self, key: str, predictor: ArchivedPredictorModel, model_date: int) -> int:
        source = predictor.bound_hidden_source
        if source is None:  # Unbound representations have no provenance record.
            return int(predictor.model_dates[predictor.model_dates <= model_date][-1])
        return checkpoint(self.config.base_path, source, model_date, phase=self.stage,
                          index=self.input_keys_hidden.index(key) + 1)

    @cached_property
    def jepa_panel(self) -> JEPAPanel:
        from .jepa import JEPAPanel
        return JEPAPanel(self.datas)

    def filter_st_samples(self, effective: torch.Tensor) -> torch.Tensor:
        """Filter known ST endpoints before fitting labels and splitting train/validation."""
        if not self.is_fitting:
            return effective
        enabled = getattr(self.config, 'Param', {}).get('train.dataloader.exclude_st', False)
        if not isinstance(enabled, bool):
            raise ValueError('train.dataloader.exclude_st must be a boolean')
        if not enabled:
            return effective

        dates = self.y_date[self.step_idx.cpu().numpy()]
        ids = self.y_secid
        keep = effective.cpu().numpy().copy()
        unknown = removed = 0
        for j, day in enumerate(dates):
            rows = np.flatnonzero(keep[:, j])
            if not len(rows):
                continue
            frame = DB.load('exposure', 'st', int(day), missing_ok=False, vb_level='never')
            if (frame.empty or frame.date.isna().any() or not frame.date.eq(day).all()
                    or frame.secid.isna().any() or not frame.secid.is_unique
                    or not pd.api.types.is_bool_dtype(frame.st)):
                raise ValueError(f'Invalid exposure/st at {day}')
            state = frame.set_index('secid')['st'].reindex(ids[rows])
            unknown += int(state.isna().sum())
            excluded = state.to_numpy(dtype=bool, na_value=False)
            removed += int(excluded.sum())
            keep[rows[excluded], j] = False
        self.logger.note(f'Fit ST filter: removed {removed} samples, kept {unknown} unknown')
        return torch.as_tensor(keep, device=effective.device)

    def setup_loader_static(self) -> None:
        if self.day_len == 0:
            self.emptry_dataloader()
            return
        if getattr(self.config, 'model_module', None) in ('stock_jepa_full', 'stock_jepa_v3'):
            from .jepa import setup_jepa_loaders
            setup_jepa_loaders(self, self.jepa_panel)
            return

        from src.data.util import DataBlock
        from src.data.preprocess import PrePros

        # Clone panel; treat Inf as invalid; NN weights are float32.
        source_shapes = {k: list(v.values[:,self.d0:self.d1].shape) for k, v in self.datas.x.items()}
        self._memory_mark(
            'loader_static_clone_start', stage=self.stage, d0=int(self.d0), d1=int(self.d1),
            source_shapes=source_shapes,
        )
        x_full = {k: v.values[:,self.d0:self.d1].clone() for k , v in self.datas.x.items()}
        self._memory_mark('loader_static_clone_end')
        for k , v in x_full.items():
            if k == 'alpha158' or k in HT_KEYS:
                continue  # Exact float64 row numbers or NaN. Values are already validated.
            if v.dtype != torch.float32:
                v = v.to(dtype = torch.float32)
            x_full[k] = torch.where(torch.isfinite(v) , v , torch.nan)
        self._memory_mark('loader_static_sanitize_end')
        # Pre-fill finite mask (True = finite); measured before autofill.
        x_finite = {k: torch.isfinite(v) for k , v in x_full.items()}
        self._memory_mark('loader_static_finite_mask_end')

        model_module = getattr(self.config, 'model_module', None)
        max_nan = self.config.input_verify_x_max_nan_ratio
        daily_jepa = model_module in ('stock_jepa', 'stock_jepa_rank')
        if max_nan > 0 and daily_jepa:
            from src.data.preprocess.jepa import fill_history_gaps
            raw = self.datas.x['day'].values[:, self.d0:self.d1, 0]
            fill_history_gaps(x_full['day'][:, :, 0], absent=raw.isnan().all(-1))
        elif max_nan > 0:
            autofill_kw = self.config.input_verify_x_autofill
            for key in self.input_keys_data:
                if key == 'indus' and self.datas.observed_risk is not None:
                    continue  # Membership is always the observed signal-date row.
                if key in x_full and key not in ("factorseq", *SHARED_INPUT_KEYS):
                    # week-like packs: axis=1 only; 15m/30m: stretch date×inday
                    stretch = not PrePros.use_direct_ffill(key)
                    DataBlock.autofill_values(
                        x_full[key] , self.datas.x[key].feature ,
                        stretch = stretch , **autofill_kw ,
                    )
        self._memory_mark('loader_static_autofill_end')

        # Peers are selected using information available at the close. An
        # unobserved forward return is neither a zero nor a reason to drop a peer.
        master = model_module in ('master', 'ht_master')
        # JEPA also keeps unobserved labels missing, without querying the risk
        # universe at a future date during prediction.
        if 'factorseq' in x_full or master or daily_jepa:
            self.y_std = self.labels[:,self.d0:self.d1].clone()
        else:
            self.y_std = self.data_operator.fill_y_zero_no_trade(
                self.labels[:,self.d0:self.d1] ,
                self.y_date ,
                self.y_secid ,
                self.config.labels ,
                coverage = self.datas.label_coverage[:,self.d0:self.d1] ,
            )

        x_shapes = [x.shape[:2] for key, x in x_full.items() if key not in SHARED_INPUT_KEYS]
        assert all(x == self.y_std.shape[:2] for x in x_shapes) , (x_shapes , self.y_std.shape)

        x_input = self.data_operator.model_x_input(x_full)
        check_targets = (self.is_fitting and not master) or (
            'factorseq' in x_full and self.stage == 'test' and self.config.Param.get('input.factor_sequence.dataset'))
        y_to_check = self.y_std if check_targets else None

        if model_module == 'ht_master':
            key = next(k for k in x_input if k in HT_KEYS)
            eff_mask = x_finite[key][:, self.step_idx, 0, 0].clone()
            if 'market84' in x_finite:
                eff_mask &= x_finite['market84'][0, self.step_idx].flatten(1).all(-1)
        else:
            eff_mask = self.data_operator.effective_samples(
                x_input , y_to_check , self.step_idx , x_finite = x_finite ,
            )
        if model_module == 'master' or daily_jepa:
            assert eff_mask is not None
            # A longer replay must never supply a pre-window fill for a peer
            # that would be absent from a single-date forecast.
            key = next((k for k in ('alpha158', 'dayohlcv') if k in x_finite), 'day')
            first = self.step_idx - self.seq_lens[key] + 1
            eff_mask &= x_finite[key][:, first].flatten(2).all(-1)
            eff_mask &= x_finite[key][:, self.step_idx].flatten(2).all(-1)
            if daily_jepa:
                eff_mask &= x_input['day'][:, self.step_idx, 0, 5] > 0
        if eff_mask is not None and self.is_fitting:
            eff_mask = self.filter_st_samples(eff_mask)
            if master:
                observed = torch.isfinite(self.y_std[:, self.step_idx, 0]) & eff_mask
                eff_mask &= observed.sum(dim=0) > 50
        if self.datas.observed_risk is not None:
            assert eff_mask is not None
            eff_mask &= self.datas.observed_risk[:, self.d0:self.d1][:, self.step_idx]
        self._memory_mark(
            'loader_static_effective_samples_end',
            effective_shape=list(eff_mask.shape) if eff_mask is not None else None,
            effective_count=int(eff_mask.sum().item()) if eff_mask is not None else None,
        )
        
        if '15m_original' in self.input_keys_data and eff_mask is not None:
            # Observability only: record label-filtered counts without changing selection.
            import json
            audit_dir = self.config.base_path.snapshot('15m_original')
            audit_dir.mkdir(parents=True, exist_ok=True)
            audit_path = audit_dir / f'{self.stage}.{self.model_date}.json'
            audit_tmp = audit_path.with_suffix('.tmp')
            audit_tmp.write_text(json.dumps({
                'stage': self.stage, 'model_date': int(self.model_date),
                'effective_count': int(eff_mask.sum().item()),
                'dates': self.datas.date[self.date_idx].tolist(),
                'counts': eff_mask.sum(dim=0).cpu().tolist(),
                'scope': 'after input/label validity, before train/validation split',
            }))
            audit_tmp.replace(audit_path)

        self.display_loader_static_stats(x_input , eff_mask)

        y_sampled , w_sampled = self.data_operator.standardize_y(self.y_std , eff_mask , self.step_idx)
        # since in fit stage , step_idx can be larger than 1 , different effective and result may occur
        self.y_std[:,self.step_idx] = y_sampled[:]
        self._memory_mark('loader_static_materialize_start')
        self.static_dataloader(x_input , y_sampled , w_sampled , eff_mask)
        self._memory_mark('loader_static_materialize_end')
        
        if self.config.gc_collect_each_model:
            gc.collect() 
            torch.cuda.empty_cache()

    def display_loader_static_stats(
        self , x_full : dict[str,torch.Tensor] , 
        eff_mask : torch.Tensor | None , 
        stat_types : tuple[str,...] = ('min', 'mean' , 'max')
    ) -> None:
        if not self.stage == 'fit' or not Proj.verbose(self.vb_level + 1) or getattr(self , f'_display_loader_static_stats_{self.stage}_done', False):
            return
        self.logger.stdout(f'Loader Parameters: stage={self.stage} , model_date={self.model_date} , seqlens={self.seq_lens}')
        self.logger.stdout(f'Sample Input Shapes: {[f'{key}: {value.shape}' for key,value in x_full.items()]}' , idt = 1)
        self.logger.stdout(f'Sample Dates Range: {Dates(self.y_date)}' , idt = 1)

        if eff_mask is not None:
            count_dates = np.atleast_1d(self.y_date[self.step_idx])
            eff_counts = pd.DataFrame({
                'date' : count_dates,
                'Year' : count_dates // 10000,
                'Effective Count' : eff_mask.sum(dim=0).cpu().numpy(),
            })
            if getattr(self.config, 'model_module', None) in ('master', 'ht_master'):
                # Price-only peers need not belong to the risk model universe.
                # Report the fraction of peers that actually supervise the loss.
                labeled = eff_mask & torch.isfinite(self.y_std[:, self.step_idx, 0])
                coverage = 'Label Coverage'
                eff_counts[coverage] = labeled.sum(0).cpu().numpy() / eff_counts['Effective Count'].replace(0, np.nan)
            else:
                from src.data import DATAVENDOR
                coverage = 'Coverage'
                eff_counts[coverage] = eff_counts['Effective Count'] / DATAVENDOR.INFO.list_num_by_date(count_dates, self.model_date)
            eff_stats = eff_counts.groupby('Year').agg({'Effective Count': stat_types, coverage: stat_types}).\
                rename_axis(['', 'Stat'], axis=1).astype({('Effective Count',): int, (coverage,): float}).round(3)
            self.logger.stdout(f'Effective Count Statistics by Year:' , idt = 1)
            self.logger.display(eff_stats , idt = 1)

        setattr(self , f'_display_loader_static_stats_{self.stage}_done' , True)

    def train_dataloader(self)   -> BatchInputLoader: 
        return BatchInputLoader(self.loader_dict['train'] , self , desc = 'Train')
    def val_dataloader(self)     -> BatchInputLoader: 
        return BatchInputLoader(self.loader_dict['valid'] , self , desc = 'Valid')
    def test_dataloader(self)    -> BatchInputLoader: 
        return BatchInputLoader(self.loader_dict['test'] , self , desc = 'Test')
    def predict_dataloader(self) -> BatchInputLoader: 
        return BatchInputLoader(self.loader_dict['predict'] , self , tqdm = False , desc = 'Predict')
    def retrospective_dataloader(self) -> BatchInputLoader: 
        return BatchInputLoader(self.loader_dict['retrospective'] , self , tqdm = False , desc = 'Retrospective')

    @cached_property
    def data_callbacks(self) -> DataCallbacks:
        return DataCallbacks()
    
    def register_callbacks(self , hook_name : str , *callbacks : Callable):
        self.data_callbacks.register_callbacks(hook_name , *callbacks)
    def on_before_batch_transfer(self , batch : BatchInput) -> BatchInput: 
        return self.data_callbacks.on_before_batch_transfer(batch)
    def on_after_batch_transfer(self , batch : BatchInput) -> BatchInput: 
        return self.data_callbacks.on_after_batch_transfer(batch)
    def transfer_batch_to_device(self , batch : BatchInput , device = None) -> BatchInput:
        if self.config.module_type == 'nn':
            batch = batch.to(self.config.device if device is None else device)
        return batch

    def emptry_dataloader(self) -> None:
        if self.is_fitting:
            self.loader_dict['train'] = StoredTorchFileLoader(self.storage , [] , 'static')
            self.loader_dict['valid'] = StoredTorchFileLoader(self.storage , [] , 'static')
        else:
            self.loader_dict[self.stage] = StoredTorchFileLoader(self.storage , [] , 'static')
            self.loader_dates[self.stage] = []

    def prev_model_date(self , model_date) -> int:
        if self.stage == 'retrospective':
            return model_date - 10000
        prev_dates = self.model_date_list[self.model_date_list < model_date]
        return max(prev_dates) if len(prev_dates) > 0 else -1

    def next_model_date(self , model_date) -> int:
        if self.stage == 'retrospective':
            return model_date + 10000
        late_dates = self.model_date_list[self.model_date_list > model_date]
        return min(late_dates) if len(late_dates) > 0 else max(model_date, self.max_test_date) + 1

    def y_label(self , dates : Base.alias.DateType) -> pd.DataFrame:
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame()
        labels : list[pd.DataFrame] = []
        if self.resume_input is not None:
            older = np.setdiff1d(dates.dates, self.datas.date)
            if len(older):
                from src.data.preprocess import PrePros
                block = PrePros.get_processor('y', 'fit', self.indent + 1, self.vb_level).load(older)
                if block.initiated:
                    from .module_data import parse_labels
                    label = parse_labels(self.config.labels)[0].feature
                    block = block.align_feature([label])
                    values = self.data_operator.standardize_y(block.values.squeeze(2), no_weight=True)[0]
                    frame = block.update(values=values.unsqueeze(2)).to_dataframe().reset_index()
                    labels.append(frame.rename(columns={label: 'label'}).dropna())
        for date in dates:
            label = self.label_of_date(date)
            if label.size > 0:
                labels.append(pd.DataFrame({
                    'secid' : self.datas.secid, 'date' : date,
                    'label' : label.flatten()
                }).dropna())
        return pd.concat(labels) if labels else pd.DataFrame(columns=['secid', 'date', 'label'])

    @cached_property
    def labels_np(self) -> np.ndarray:
        return self.labels.cpu().numpy()

    def label_of_date(self , date : int) -> np.ndarray:
        return self.labels_np[:,self.datas.date == date][...,0].squeeze()

    def get_batch_input_of_date(self , date : int) -> BatchInput:
        assert self.stage in ['predict' , 'test' , 'retrospective'] , f'stage should be predict , test or retrospective, but got {self.stage}'
        return self.loader_dict[self.stage][self.loader_dates[self.stage].index(date)]
       
    def static_dataloader(
        self , x : dict[str,torch.Tensor] , y : torch.Tensor , 
        w : torch.Tensor | None , effective : torch.Tensor | None
    ) -> None:
        """update loader_dict , save batch_input to f'PATH.batch.joinpath(f'{set_key}.{bnum}.pt')' and later load them"""   
        if effective is None: 
            effective = torch.ones(y.shape[:2] , dtype=torch.bool , device=y.device)
        index0, index1 = torch.arange(len(effective)) , self.step_idx
        folds=self.config.Param.get('train.factor_sequence.folds',[])
        explicit=None
        if 'factorseq' in x and self.stage == 'fit':
            if folds:
                from .factor_sequence_plan import select_fold
                explicit=select_fold(folds,self.model_date)
            elif self.config.Param.get('train.factor_sequence.train_dates'):
                explicit={key:self.config.Param[f'train.factor_sequence.{key}_dates'] for key in ('train','valid')}
        if explicit is not None:
            from src.res.model.runtime.lifecycle import ModelLifecycle
            explicit = ModelLifecycle.compressed_split(self.config, explicit, {int(self.y_date[int(t)]) for t in index1})
            tr = explicit['train']
            va = explicit['valid']
            horizon = self.config.Param.get('train.dataloader.purge_horizon', 0)
            for label in self.config.labels:
                label_horizon = DataOperator.parse_label_horizon(label)
                if label_horizon:
                    horizon = max(horizon, sum(label_horizon))
            if not va or int(CALENDAR.td(max(tr), horizon)) >= min(va):
                raise ValueError('Factor sequence train labels cross the validation boundary')
            if int(CALENDAR.td(max(va), horizon)) > self.model_date:
                raise ValueError('Factor sequence validation labels cross the test boundary')
            sample_index = {}
            for group in ('train', 'valid'):
                wanted = set(explicit[group])
                available = {int(self.y_date[int(t)]) for t in index1}
                if not wanted <= available:
                    raise ValueError(f'Explicit {group} dates are absent from the loaded window')
                sample_index[group] = [torch.stack((index0[effective[:,j]], torch.full_like(index0[effective[:,j]], int(t))),dim=1)
                                       for j,t in enumerate(index1) if int(self.y_date[int(t)]) in wanted]
                if not sample_index[group]:
                    raise ValueError(f'No {group} batches for the explicit purged split')
        else:
            sample_index = self.data_operator.split_sample(effective , index0 , index1)
        need_prior = False
        first_valid = None
        module = getattr(self.config, 'model_module', None)
        if module in ('stock_jepa', 'stock_jepa_rank'):
            from src.data.preprocess.core import TRADE_FEAT
            from src.data.preprocess.jepa import HISTORY_DAYS, RANK_HISTORY_DAYS

            rank = module == 'stock_jepa_rank'
            history_days = RANK_HISTORY_DAYS if rank else HISTORY_DAYS
            if (tuple(x) != ('day',) or tuple(self.datas.x['day'].feature) != TRADE_FEAT
                    or x['day'].shape[2:] != (1, len(TRADE_FEAT))):
                raise ValueError(f'stock_jepa requires daily features in order {TRADE_FEAT}')
            if (self.seq_lens != {'day': history_days} or self.seq_steps['day'] != 1
                    or self.config.sample_method != 'sequential' or self.prenorm_operator['day']):
                raise ValueError(f'{module} requires single-date batches of {history_days} raw daily rows')
            # One materialized loader may serve multiple model numbers in a sweep.
            variants = {p.get('variant', 'anchor') for p in getattr(self.config, 'model_param', [{}])}
            need_prior = not rank and bool(variants - {'direct', 'supervised'})
            if self.is_fitting and (rank or variants - {'supervised'}):
                # Sequential split retains empty dates. The first valid *slot* is the
                # boundary even when that particular day has no usable stocks.
                first_valid = int(index1[len(sample_index['train'])])
        self._memory_mark(
            'static_dataloader_split_end',
            batches={key: len(value) for key, value in sample_index.items()},
        )
        self.storage.del_group(self.stage)
        self.loader_dates[self.stage] = []
        for set_key , set_samples in sample_index.items():
            self._memory_mark(
                f'static_dataloader_{set_key}_start', batch_count=len(set_samples),
            )
            assert set_key in ['train' , 'valid' , 'test' , 'predict' , 'retrospective'] , set_key
            shuf_opt = self.config.shuffle_option if set_key == 'train' else 'static'
            batch_keys : list[str] = []
            for bnum , b_i in enumerate(set_samples):
                if 'factorseq' in x and self.config.Param.get('input.factor_sequence.dataset') and len(b_i) <= 50:
                    raise ValueError(f'Factor sequence {set_key} batch {bnum} has at most 50 valid stocks')
                if len(b_i) == 0:
                    continue
                if len(b_i) <= 50:
                    self.logger.error(f'batch_input of date {self.y_date[int(b_i[0, 1])]} is too small: {len(b_i)} stocks')
                    continue

                assert torch.isin(b_i[:,1] , index1).all() , f'all b_i[:,1] must be in index1'
                index0 , xindex1 , yindex1 = b_i[:,0] , b_i[:,1] , match_values(b_i[:,1] , index1) # here

                b_x = self.batch_data_x(x , index0 , xindex1)
                b_y = self.batch_data_y(y , index0 , yindex1)
                b_w = self.batch_data_y(w , index0 , yindex1)
                b_v = self.batch_data_y(effective , index0 , yindex1)

                batch_input = BatchInput(b_x , b_y , b_w , b_i , b_v , self.y_date , self.y_secid)
                boundary = first_valid if set_key == 'train' else None
                if need_prior or boundary is not None:
                    self._attach_jepa_inputs(batch_input, need_prior, boundary)
                if self.config.module_type == 'nn':
                    batch_input = batch_input.check_x_integrity_for_nn(auto_fix = False)

                batch_key = f'{set_key}.{bnum}'
                self.storage.save(batch_input , batch_key , group = self.stage)
                batch_keys.append(batch_key)
                if set_key in ['predict' , 'test' , 'retrospective']:
                    self.loader_dates[set_key].append(self.y_date[int(xindex1[0].item())])
                
            if 'alpha158' in x or any(k in HT_KEYS for k in x):
                rows = self.datas.alpha158_rows if 'alpha158' in x else self.datas.ht_rows
                assert rows is not None
                loader = _IndexedRowLoader(self.storage, batch_keys, shuf_opt)
                loader.rows = rows
                self.loader_dict[set_key] = loader
            else:
                self.loader_dict[set_key] = StoredTorchFileLoader(self.storage , batch_keys , shuf_opt)
            self._memory_mark(
                f'static_dataloader_{set_key}_end', stored_batch_count=len(batch_keys),
                memory_storage=bool(self.storage.is_mem),
            )

    def _attach_jepa_inputs(
        self, batch: BatchInput, need_prior: bool, first_valid: int | None,
    ) -> None:
        """Build the market prior before label filtering and expose raw forward bars only for training."""
        from src.data.preprocess.jepa import FUTURE_DAYS, RANK_FUTURE_DAYS, rolling_prior

        history_days = self.seq_lens['day']
        future_days = RANK_FUTURE_DAYS if self.config.model_module == 'stock_jepa_rank' else FUTURE_DAYS
        rows = batch.i[:, 0]
        t = int(batch.i[0, 1])
        if t < history_days - 1 or not batch.i[:, 1].eq(t).all():
            raise ValueError('stock_jepa needs one signal date with complete history')
        # Neither ridge calibration nor the teacher may see synthetic encoder bars.
        raw = self.datas.x['day'].values
        start = self.d0 + t + 1
        if need_prior:
            history = raw[:, start - history_days:start, 0]
            batch.kwargs['jepa_prior'] = rolling_prior(history)[rows]
        if first_valid is None:
            return
        if not self.is_fitting or t + future_days >= first_valid or first_valid >= self.day_len:
            raise ValueError('stock_jepa future window crosses the validation boundary')
        future = raw[rows, start:start + future_days, 0]
        batch.kwargs['jepa_future'] = future.to(dtype=torch.float32)

    def batch_data_x(
        self , x : dict[str,torch.Tensor] , 
        index0 : torch.Tensor | np.ndarray , 
        index1 : torch.Tensor | np.ndarray
    ) -> list[torch.Tensor]:
        if getattr(self.config, 'model_module', None) == 'ht_master':
            if not (index1 == index1[0]).all():
                raise ValueError('HTM requires a single close')
            key = next(k for k in x if k in HT_KEYS)
            assert self.datas.ht_positions is not None
            positions = self.datas.ht_positions[self.d0 + int(index1[0])]
            idx = positions.clamp_min(0)
            grid = self.datas.x[key].values[:, :, 0, 0]
            rows = grid[torch.as_tensor(index0)[:, None], idx].nan_to_num(0.).int()
            rows[:, positions < 0] = 0
            streams = [rows.unsqueeze(-1)]
            if 'market84' in x:
                market = self.datas.x['market84'].values[:, idx, 0].float()
                absent = (positions < 0) | ~market.isfinite().all(dim=(0, 2))
                market[:, absent] = 0
                rows[:, absent] = 0
                streams.append(market)
            return streams
        datas = []
        for model_data_type , data in x.items():
            if model_data_type in SHARED_INPUT_KEYS:
                if len(torch.unique(torch.as_tensor(index1))) != 1:
                    raise ValueError('Shared context requires single-date batches')
                shared_i0 = torch.zeros(1, dtype=torch.long)
                shared_i1 = torch.as_tensor(index1[:1])
                batch = self.data_operator.rolling_rotation(model_data_type, data, shared_i0, shared_i1)
                if not torch.isfinite(batch).all():
                    raise ValueError('Nonfinite shared context')
                datas.append(batch)
                continue
            if self.config.module_type == 'nn' and (~torch.isfinite(data[index0 , index1])).all():
                self.logger.error(f'{model_data_type} meaningful_dates: {self.datas.x[model_data_type].meaningful_dates}')
                self.logger.error(f'date: {self.y_date[index1[0]]} , keys: {x.keys()}')
                self.logger.error(f'seq_lens: {self.seq_lens} , seq_steps: {self.seq_steps}')
                raise ValueError(f'Get all non-finite in {model_data_type} at index {index0} , {index1}')
            features = self.datas.x[model_data_type].feature if model_data_type in self.datas.x else None
            data = self.data_operator.rolling_rotation(model_data_type , data , index0 , index1)
            if model_data_type != 'factorseq':
                data = self.prenorm_operator.prenorm(model_data_type , data , features)
            if self.config.module_type == 'nn' and (~torch.isfinite(data)).any():
                date = int(self.y_date[int(index1[0].item())])
                raise ValueError(
                    f'Non-finite values in {model_data_type} batch window at date={date} '
                    f'after rolling/prenorm (nan%={float(torch.isnan(data).float().mean()):.4g} '
                    f'inf%={float(torch.isinf(data).float().mean()):.4g}); '
                    f'autofill/effective-sample filter failed to drop residual holes'
                )
            datas.append(data)
        return datas

    def batch_data_y(
        self , y : torch.Tensor | None , 
        index0 : torch.Tensor | np.ndarray , 
        index1 : torch.Tensor | np.ndarray
    ) -> torch.Tensor | Any:
        if y is None:
            return None
        return y[index0 , index1]

    @cached_property
    def data_operator(self) -> DataOperator:
        return DataOperator(self.config , self.loader_param)
    @cached_property
    def prenorm_operator(self) -> PrenormOperator:
        return PrenormOperator(self.config , self.datas.norms)
    @cached_property
    def loader_param(self) -> DataloaderParam:
        return DataloaderParam()
    @cached_property
    def loader_dict(self) -> dict[str , StoredTorchFileLoader]:
        return {}
    @cached_property
    def loader_dates(self) -> dict[str , list[int]]:
        return {}

    @property
    def use_data(self) -> Base.lit.DataBlockTimeFrames:
        return self._use_data if not hasattr(self , 'datas') else self.datas.use_data

    @property
    def stage(self) -> Base.lit.StageAll:
        return self.loader_param.stage

    @cached_property
    def storage(self):
        return TorchFileStorage(self.config.mem_storage)

    def clear_disk_batches(self, stage=None):
        storage = self.__dict__.get('storage')
        if storage is None or storage.is_mem:
            return
        try:
            if stage is None:
                storage.close_disk()
            else:
                storage.del_group(stage)
        except OSError as exc:
            self.logger.warning(f'Unable to clear {stage} batches: {exc}')
        finally:
            # A reused DataModule must regenerate a loader whose files are gone.
            if stage is None or self.stage == stage:
                self.__dict__.pop('loader_param', None)

    @cached_property
    def buffer(self):
        return DynamicDataBuffer(self.config.device)

    @property
    def is_fitting(self): 
        return self.stage == 'fit'

    @property
    def input_keys(self) -> list[str]:
        input_keys = [key for value in self.config.input_keys_all.values() for key in value]
        if self.config.module_type == 'factor':
            input_keys.append('factor')
        return input_keys

    @property
    def input_keys_all(self) -> dict[str,list[str]]:
        input_keys = {key : [*value] for key , value in self.config.input_keys_all.items()}
        if self.config.module_type == 'factor':
            input_keys['factor'] = ['factor']
        input_keys = {key : value for key , value in input_keys.items() if value}
        assert len(input_keys) > 0 , (self.config.input_keys_all , self.config.module_type)
        return input_keys

    @property
    def input_keys_subkeys(self) -> dict[str,str]:
        try:
            subkeys = {f'{key}.{subkey}' : str(list(self.datas.x[subkey].feature)) for key , value in self.input_keys_all.items() for subkey in value if subkey in self.datas.x}
            for key, fields in HT_KEYS.items():
                if f'data.{key}' in subkeys:
                    subkeys[f'data.{key}'] = str(list(fields))
            if 'data.alpha158' in subkeys:
                from src.shared.numeric.qlib import ALPHA158
                subkeys['data.alpha158'] = str(list(ALPHA158))
        except Exception as e:
            self.logger.alert2(f'Error getting input keys subkeys: {e}')
            self.logger.alert2(f'Input keys: {self.input_keys}')
            return {f'{key}.{subkey}' : subkey for key , value in self.input_keys_all.items() for subkey in value}
        return subkeys

    @property
    def model_date(self) -> int:
        return self.loader_param.model_date

    @property
    def seq_lens(self) -> dict[str,int]:
        return self.loader_param.seqlens

    @property
    def y_secid(self) -> np.ndarray:
        return self.datas.secid

    @property
    def y_date(self) -> np.ndarray:
        return self.datas.date[self.d0:self.d1]

    @property
    def day_len(self) -> int:
        return self.d1 - self.d0

    @property
    def data_step(self) -> int:
        return self.config.fitting_step if self.stage in ['fit'] else 1

    @property
    def empty_x(self):
        return self.datas.empty_x and not self.input_keys_hidden and not self.config.input_final_types

    @property
    def beg_date(self):
        return 19000101 if self.use_data == 'predict' else self.config.beg_date

    @property
    def end_date(self):
        return 99991231 if self.use_data == 'predict' else self.config.end_date

    @property
    def input_type(self): 
        return self.config.input_type

    @property
    def input_keys_data(self) -> list[str]:
        return [ModuleData.abbr(key) for key in self.config.input_data_types]

    @property
    def input_keys_factor(self) -> list[str]:
        return [ModuleData.abbr(key) for key in self.config.input_factor_types]

    @property
    def input_keys_hidden(self) -> list[str]:
        return [ModuleData.abbr(key) for key in self.config.input_hidden_types]

    @property
    def seq_steps(self) -> dict[str,int]:
        return self.config.seq_steps

    @property
    def min_test_date(self):
        if hasattr(self , 'test_full_dates'):
            return self.test_full_dates.min() if len(self.test_full_dates) > 0 else 99991231
        if self.config.Param.get('input.factor_sequence.dataset'):
            from src.data.preprocess.factor_sequence.bundle import load
            return load(self.config.Param['input.factor_sequence.dataset'])['dates'][0]
        return ModuleData.min_data_date(self.input_keys_data + self.input_keys_factor , factor_names = self.config.input_factor_names, y_labels = self.config.labels) or 99991231

    @property
    def max_test_date(self):
        if hasattr(self , 'test_full_dates'):
            return self.test_full_dates.max() if len(self.test_full_dates) > 0 else 19000101
        if self.config.Param.get('input.factor_sequence.dataset'):
            from src.data.preprocess.factor_sequence.bundle import load
            return load(self.config.Param['input.factor_sequence.dataset'])['dates'][1]
        return ModuleData.max_data_date(self.input_keys_data + self.input_keys_factor , factor_names = self.config.input_factor_names) or 19000101

    @property
    def factor_start_dt(self):
        beg_date = self.beg_date
        if self.config.is_null_model and self.config.is_resuming and Const.Model.resume_test:
            beg_date = max(beg_date , self.config.resumed_max_pred_date)
        return CALENDAR.td(beg_date , -1).as_int()

    @property
    def factor_end_dt(self):
        return self.end_date

    @property
    def no_date_to_test(self):
        return self.stage not in ['fit'] and len(self.model_test_dates) == 0
