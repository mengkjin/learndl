"""
Predictor for model , which can predict the model output for a given date
"""
from __future__ import annotations
import torch
import numpy as np
import pandas as pd
import polars as pl
from portalocker.exceptions import LockException

from functools import cached_property
from contextlib import ExitStack
from typing import Any , ClassVar , Self , overload , TypeAlias , cast

from src.res.model.bindings import factories
from src.proj import MACHINE , Proj , CALENDAR , Base , Save , Load , Dates
from src.data.util import DataBlock
from src.res.model.core.model_path import PredictorPath
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.data.data_module import DataModule
from src.res.model.prediction.predictor_model import PredictorModel
from src.res.model.prediction.module.module_selector import get_predictor_module
from src.res.model.core.model_path import ModelPath
from src.res.model.lifecycle.hidden_source import HiddenSource, HiddenSourceError, HiddenSourceIssue, hold_hidden_sources
from src.res.model.lifecycle.hidden_provenance import configured_sources, lock_inputs, representation_version
from src.shared.model_manifest import json_digest

__all__ = ['ArchivedPredictorModel', 'ModelNumInputType']

ModelNumInputType : TypeAlias = Base.intNums | Base.ALL | Any | None


class _Grads:
    def __init__(self , require_grad : bool = True):
        self.require_grad = require_grad

    def __enter__(self):
        self.prev = torch.is_grad_enabled()
        torch.set_grad_enabled(self.require_grad)

    def __exit__(self , exc_type , exc_value , traceback):
        torch.set_grad_enabled(self.prev)

class ArchivedPredictorModel(Base.BoundLogger):
    """for a model to predict recent/history data"""
    SECID_COLS : ClassVar[str] = 'secid'
    DATE_COLS  : ClassVar[str] = 'date'

    @overload
    def __init__(
        self , model_input : PredictorPath , / , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1
    ) -> None:
        """Initialize from a PredictorPath object"""
    @overload
    def __init__(
        self , model_input : Base.strPath | Any | None ,
        model_num : ModelNumInputType = None ,
        submodel : str = 'best' , pred_name : str | None = None , / ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1
    ) -> None:
        """Initialize from a model input, and convert to PredictorPath object"""
    def __init__(
        self , model_input : Base.strPath | PredictorPath | Any | None ,
        model_num : ModelNumInputType = None ,
        submodel : str | None = 'best' , pred_name : str | None = None , / ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ) -> None:
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self._representation_versions: dict[tuple[int, int, str], str] = {}
        self._strict_model_source = False
        self._version_source_cache = False
        self._hidden_source: HiddenSource | None = None
        if isinstance(model_input , PredictorPath):
            self.path = model_input
        else:
            assert model_num is not None and submodel is not None , 'model_num and submodel must be provided'
            self.path = PredictorPath(model_input , model_num , submodel , pred_name)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(path={self.path})'

    def __call__(self , date : int):
        if self.cached_df.empty or date not in self.cached_df['date'].unique():
            self.predict_dates([date])
        return self.cached_df.query('date == @date')

    @classmethod
    def from_path(cls , path : PredictorPath):
        """Initialize from a PredictorPath object"""
        return cls(path)

    @classmethod
    def from_model_str(cls , model_str : str):
        """Load an exact hidden source; missing model/number/checkpoint is an error.

        Preferred: gru@gru_day_new_rtn@1@0@best (directory 1, model number 0).
        Legacy gru@gru_day_new_rtn@0@best means the unnumbered directory only.
        """
        return cls.from_model_reference(model_str)

    @classmethod
    def from_model_reference(cls, model_str: str):
        from src.res.model.lifecycle.model_source import model_source_path
        instance = cls(model_source_path(model_str))
        instance._strict_model_source = True
        instance._version_source_cache = True
        return instance

    @classmethod
    def from_hidden_source(cls, source: HiddenSource):
        """Use the already resolved build and retain its original feature names."""
        instance = cls(source.path)
        instance._strict_model_source = True
        instance._hidden_source = source
        return instance

    @property
    def bound_hidden_source(self) -> HiddenSource | None:
        return self._hidden_source

    def _bound_cache_version(self, model_num: int, model_date: int, submodel: str, *,
                             dates: Dates | None = None) -> str:
        source = self._hidden_source
        version = representation_version(ModelPath(self.path.base), model_date, model_num, submodel,
                                         start=None if dates is None else int(dates.min),
                                         end=None if dates is None else int(dates.max))
        return json_digest([source.fingerprint if source else None, version])

    @property
    def model_name(self) -> str:
        return self.path.model_name

    @property
    def pred_name(self) -> str:
        return self.path.pred_name

    @cached_property
    def cached_df(self) -> pd.DataFrame:
        return pd.DataFrame()

    @cached_property
    def current_update_dates(self) -> list[Any]:
        return []

    @cached_property
    def current_deploy_dates(self) -> list[Any]:
        return []

    @cached_property
    def config(self) -> ModelConfig:
        with Proj.silence:
            if not self._strict_model_source:
                return start_model(ModelConfig(self.path.base, stage=2, resume=1, selection=0))
            if not self.path.base.is_dir():
                raise FileNotFoundError(f'Prediction model directory does not exist: {self.path.base}')
            return start_model(ModelConfig(self.path.base, stage=2, resume=1, selection=0,
                                           short_test=self.path.is_short_test))

    @cached_property
    def model(self) -> PredictorModel:
        return get_predictor_module(self.config)

    @cached_property
    def model_dates(self) -> np.ndarray:
        if self._strict_model_source:
            # Other model numbers can have different archive dates.
            return self.path.sub_dirs(self.path.archive(int(self.path.use_model_nums[0])), as_int=True)
        return self.path.model_dates

    @cached_property
    def model_nums(self) -> np.ndarray:
        return self.path.model_nums

    @cached_property
    def model_submodels(self) -> np.ndarray:
        return self.path.model_submodels

    @cached_property
    def data(self) -> DataModule:
        return DataModule(self.config, 'predict', predictor_type=type(self))

    def load_data(self , min_date : int | None = None , max_date : int | None = None):
        """load data for predictor's DataModule, depending on the min_date to determine the use_data is 'predict' or 'both'"""
        min_date = min_date or 20170101
        if min_date > CALENDAR.update_to(-100):
            use_data = 'predict'
        else:
            use_data = 'both'
        self.data.load_data(use_data)
        return self

    def update_preds(self , update = True , overwrite = False , start = None , end = None) -> Base.UpdateFlag:
        """get update dates and predict these dates"""
        assert update != overwrite , 'update and overwrite must be different here'
        dates = self.path.pred_target_dates.diff(self.path.pred_dates if update else [] , inplace = False).slice(start , end)
        with Proj.silence:
            self.predict_dates(dates)
        self.save_preds()
        self.deploy()
        if self.current_update_dates:
            self.logger.success(f'Update model prediction for {self.pred_name} , len={len(self.current_update_dates)}')
        else:
            self.logger.skipping(f'Model prediction for {self.pred_name} is up to date')

        if self.deploy_required and self.current_deploy_dates:
            self.logger.success(f'Deploy model prediction for {self.pred_name} , len={len(self.current_deploy_dates)}')
        elif self.deploy_required:
            self.logger.skipping(f'Model prediction for {self.pred_name} is up to date')

        return Base.UpdateFlag.SUCCESS if self.current_update_dates else Base.UpdateFlag.SKIPPED

    def _get_model_num_and_submodel(self , model_num : int | None = None , submodel : str | None = None):
        if model_num is None:
            assert len(self.path.use_model_nums) == 1 , f'There should be only one model number for {self.path.pred_name}'
            model_num = int(self.path.use_model_nums[0])
        else:
            assert model_num in self.model_nums , f'model_num {model_num} not in {self.model_nums}'
        if submodel is None:
            submodel = self.path.use_submodel
        else:
            assert submodel in self.model_submodels , f'submodel {submodel} not in {self.model_submodels}'
        return model_num , submodel

    def batch_data(
        self , date : int , model_date : int | None = None , * ,
        model_num : int | None = None , submodel : str | None = None ,
        retro_start_date : int | None = None , retro_end_date : int | None = None ,
        require_grad = False , silent = True
    ):
        """
        calculate the batch data of a given date
        Args:
            date : int, the query date
            model_date : int | None = None, the model date of the model archive , None means the closest model date before the query date (or the first model date)
            model_num : int | None = None, the model number of the model archive, None use default model number
            submodel : str | None = None, the model submodel, None use default model submodel
            retro_start_date : int | None = None, if given, init the retrospective_dataloader with this start date
            retro_end_date : int | None = None, if given, init the retrospective_dataloader with this end date
            require_grad : bool = False, whether to require gradient
            silent : bool = True, whether to silence the warning
        Returns:
            BatchData(batch_input , batch_output) of date
        """
        model_num , submodel = self._get_model_num_and_submodel(model_num , submodel)
        if model_date is None:
            prev_model_dates = self.model_dates[self.model_dates < date]
            model_date = prev_model_dates[-1] if len(prev_model_dates) > 0 else self.model_dates[0]
        assert model_date is not None and model_date in self.model_dates , f'model_date {model_date} not in {self.model_dates}'
        with Proj.silence(silent):
            self.config.apply_inference_device('retrospective')
            model_param = self.config.model_param[model_num]
            self.load_data(date)
            self.data.setup('retrospective' , model_param , date , retro_start_date = retro_start_date , retro_end_date = retro_end_date)
            model = self.model.load_model(model_num , model_date , self.path.use_submodel , model_param = model_param , cache_model = True)
            self.dataloader = self.data.retrospective_dataloader()
        with _Grads(require_grad):
            batch_input = self.dataloader.of_date(date)
            return model.get_batch_data(batch_input)

    def _get_dates(
        self , dates : Base.alias.DateType = None ,
        start : int | None = None , end : int | None = None , step : int = 1
    ) -> Dates:
        if start is not None or end is not None:
            assert start is not None and end is not None , 'start and end must be provided together'
            assert start < end , f'start {start} must be less than end {end}'
            assert step > 0 , f'step {step} must be greater than 0'
        dates = Dates(dates , start , end).slice(step = step)
        return dates

    def iter_batch_data(
        self , dates : Base.alias.DateType , model_date : int , * ,
        start : int | None = None , end : int | None = None , step : int = 1 ,
        model_num : int | None = None , submodel : str | None = None ,
        require_grad = False , silent = True
    ):
        """
        Iterate batch data of a given model number, model date, start date, and end date
        Args:
            dates : Base.alias.DateType , the dates to iterate
            model_date : int, the model date of the archived model
            start : int | None = None, the start date, if given, iterate dates from start to end with step
            end : int | None = None, the end date, if given, iterate dates from start to end with step
            step : int = 1, the step size
            model_num : int | None = None, the model number of the model archive, None use default model number
            submodel : str | None = None, the model submodel, None use default model submodel
            require_grad : bool = False, whether to require gradient
        Returns:
            Iterator of BatchData(batch_input , batch_output)
        """
        model_num , submodel = self._get_model_num_and_submodel(model_num , submodel)
        assert model_date in self.model_dates , f'model_date {model_date} not in {self.model_dates}'
        dates = self._get_dates(dates , start , end , step)
        if dates.empty:
            return iter([])
        start_date , end_date = dates.min , dates.max
        self.config.apply_inference_device('retrospective')
        model_param = self.config.model_param[model_num]
        with Proj.silence(silent):
            self.load_data(start_date , end_date)
            self.data.setup('retrospective' , model_param , model_date , retro_start_date = start_date , retro_end_date = end_date)
            model = self.model.load_model(model_num , model_date , submodel , model_param = model_param , cache_model = True)
            self.dataloader = self.data.retrospective_dataloader()
        with _Grads(require_grad):
            for batch_input in self.dataloader:
                if len(self.data.early_test_dates) == 0 and batch_input.date0 not in dates:
                    # if no early test dates, and the batch date is not in dates, no need to warmup,skip
                    continue
                batch_data = model.get_batch_data(batch_input)
                if batch_data.batch_date in dates:
                    yield batch_data

    def hidden_values(
        self ,
        dates : Base.alias.DateType , model_date : int , * ,
        start = None , end = None , step : int = 1 ,
        model_num : int | None = None , submodel : str | None = None ,
        load_first = True , silent = True , print_dates = False , async_save = True ,
        include_pred : bool = False ,
    ) -> pl.DataFrame:
        """
        Iterate hidden block of a given model number, model date, start date, and end date
        Args:
            dates : Base.alias.DateType , the dates to iterate
            model_date : int, the model date of the archived model
            start : int | None = None, the start date, if given, iterate dates from start to end with step
            end : int | None = None, the end date, if given, iterate dates from start to end with step
            step : int = 1, the step size
            model_num : int | None = None, the model number of the model archive, None use default model number
            submodel : str | None = None, the model submodel, None use default model submodel
            include_pred : bool = False, join separately cached output scores by secid/date
            load_first : bool = True, whether to load the first batch data to get the hidden block
            silent : bool = True, whether to silence the warning
        Returns:
            pl.DataFrame of hiddens
        """
        values = self._cached_representation_values(
            dates, model_date, kinds=('hidden', 'pred') if include_pred else ('hidden',),
            start=start, end=end, step=step, model_num=model_num, submodel=submodel,
            load_first=load_first, silent=silent, print_dates=print_dates, async_save=async_save)
        hidden = values['hidden']
        if not include_pred or hidden.is_empty():
            return hidden
        pred = values['pred']
        if pred.is_empty():
            raise ValueError(f'No prediction values available for hidden source {self.path} at {model_date}')
        return hidden.join(pred, on=['secid', 'date'], how='left', validate='1:1')

    def pred_values(
        self, dates: Base.alias.DateType, model_date: int, *,
        start=None, end=None, step: int = 1,
        model_num: int | None = None, submodel: str | None = None,
        load_first=True, silent=True, print_dates=False, async_save=True,
    ) -> pl.DataFrame:
        """Return all output scores from one fixed checkpoint, without labels.

        Unlike rolling/deployed predictions, historical dates are all evaluated
        using ``model_date``. Missing dates are computed and cached independently
        of hidden values. ``load_first=False`` refreshes only requested dates.
        """
        return self._cached_representation_values(
            dates, model_date, kinds=('pred',), start=start, end=end, step=step,
            model_num=model_num, submodel=submodel, load_first=load_first,
            silent=silent, print_dates=print_dates, async_save=async_save)['pred']

    def _cached_representation_values(
        self, dates, model_date, *, kinds, start=None, end=None, step=1,
        model_num=None, submodel=None, load_first=True, silent=True,
        print_dates=False, async_save=True,
    ) -> dict[str, pl.DataFrame]:
        """Fill independent hidden/pred caches in a single forward pass per missing date."""
        model_num, submodel = self._get_model_num_and_submodel(model_num, submodel)
        dates = self._get_dates(dates, start, end, step)
        if dates.empty:
            return {kind: pl.DataFrame() for kind in kinds}
        with ExitStack() as locks:
            model = ModelPath(self.path.base)
            dependent = False
            if model.requires_fit and model.base.is_dir():
                from src.res.model.lifecycle.manager import ModelLifecycle

                try:
                    locks.enter_context(ModelLifecycle(model.base).lock(existing_only=True))
                except LockException as exc:
                    raise HiddenSourceError(HiddenSourceIssue(
                        'busy', model.full_name, '', 'prediction', f'Source is locked: {model.full_name}',
                        'Retry when available', retryable=True)) from exc
                ModelLifecycle.approved_path(model)
                sources = configured_sources(model, phase='prediction')
                dependent = lock_inputs(locks, model, sources)
            if self._hidden_source is not None:
                # The caller usually holds this lock already. Recheck the build for direct uses too.
                locks.enter_context(hold_hidden_sources(model, (self._hidden_source,), phase='execution'))
            return self._read_representation_values(
                dates, model_date, kinds=kinds, model_num=model_num, submodel=submodel,
                load_first=load_first, silent=silent, print_dates=print_dates, async_save=async_save,
                bound=bool(dependent or self._hidden_source or self._version_source_cache))

    def _read_representation_values(self, dates, model_date, *, kinds, model_num, submodel,
                                    load_first, silent, print_dates, async_save, bound):
        version = self._bound_cache_version(model_num, model_date, submodel, dates=dates) if bound else None
        if version is not None:
            key = model_num, model_date, submodel
            if self._representation_versions.get(key, version) != version:
                for name in ('config', 'model', 'data', 'dataloader'):
                    self.__dict__.pop(name, None)
                self._representation_versions.clear()
            self._representation_versions[key] = version
        paths = {
            kind: (self.hidden_values_path if kind == 'hidden' else self.pred_values_path)(
                model_num, model_date, submodel) if version is None else
            self._representation_path(f'{"hidden" if kind == "hidden" else "pred"}_values',
                                      model_num, model_date, submodel, version=version)
            for kind in kinds
        }
        frames: dict[str, list[pl.DataFrame]] = {}
        missing: dict[str, set[int]] = {}
        requested = dates.dates.tolist()
        for kind, path in paths.items():
            saved = Load.polars(path)
            if saved.height and (not {'date', 'secid'}.issubset(saved.columns)
                                 or not any(col.startswith(f'{kind}.') for col in saved.columns)):
                self.logger.warning(f'Ignore malformed {kind} values at {path}')
                saved = pl.DataFrame()
            if not load_first and saved.height:
                saved = saved.filter(~pl.col('date').is_in(requested))
            frames[kind] = [saved] if saved.height else []
            existing = saved['date'].unique().to_list() if saved.height else []
            missing[kind] = set(requested).difference(existing)

        pending = sorted(set().union(*missing.values()))
        if print_dates and pending:
            self.logger.stdout(f'Model {self.model_name} {"/".join(kinds)} values of '
                               f'Model Date {model_date} have {len(pending)} dates awaiting')
        updated = set()
        if pending:
            try:
                for batch_data in self.iter_batch_data(
                    pending, model_date, model_num=model_num, submodel=submodel,
                    require_grad=False, silent=silent,
                ):
                    if batch_data.output.empty or batch_data.batch_date in self.data.early_test_dates:
                        continue
                    for kind in kinds:
                        if batch_data.batch_date not in missing[kind]:
                            continue
                        frame = (batch_data.hidden_df_pl() if kind == 'hidden'
                                 else pl.from_pandas(batch_data.pred_df(label=False)))
                        frames[kind].append(frame)
                        updated.add(kind)
            finally:
                self.data.storage.del_group('retrospective')

        result = {}
        for kind in kinds:
            frame = pl.concat(frames[kind], how='vertical_relaxed') if frames[kind] else pl.DataFrame()
            if kind in updated:
                frame = frame.sort(['date', 'secid'])
                Save.df(frame, paths[kind], async_save=async_save, overwrite=True,
                        prefix=f'{self.pred_name} {kind.title()} Values',
                        indent=self.indent + 1, vb_level=self.vb_level + 1)
            result[kind] = frame
        return result

    def hidden_block(
        self ,
        dates : Base.alias.DateType , model_date : int , * ,
        start = None , end = None , step : int = 1 ,
        model_num : int | None = None , submodel : str | None = None , feature_prefix : bool = True ,
        align_secid : Base.alias.SecidType = None , align_date : Base.alias.DateType = None ,
        load_first = True , silent = True , async_save = True ,
        include_pred : bool = False ,
    ) -> DataBlock:
        """
        Iterate hidden block of a given model number, model date, start date, and end date
        Args:
            dates : Base.alias.DateType , the dates to iterate
            model_date : int, the model date of the archived model
            start : int | None = None, the start date, if given, iterate dates from start to end with step
            end : int | None = None, the end date, if given, iterate dates from start to end with step
            step : int = 1, the step size
            model_num : int | None = None, the model number of the model archive, None use default model number
            submodel : str | None = None, the model submodel, None use default model submodel
            feature_prefix : bool = True, whether to add feature prefix to the column names
            include_pred : bool = False, append all output scores as input features
            load_first : bool = True, whether to load the first batch data to get the hidden block
            silent : bool = True, whether to silence the warning
        Returns:
            DataBlock of hiddens
        """
        model_num , submodel = self._get_model_num_and_submodel(model_num , submodel)
        df = self.hidden_values(
            dates , model_date , start = start , end = end , step = step ,
            model_num = model_num , submodel = submodel , silent = silent ,
            load_first = load_first , async_save = async_save , include_pred = include_pred ,
        )
        if df.height == 0:
            return DataBlock()

        if (align_secid := Base.ensure_secid(align_secid)) is not None:
            df = df.filter(pl.col('secid').is_in(align_secid))
        if (align_date := Base.ensure_date(align_date)) is not None:
            df = df.filter(pl.col('date').is_in(align_date))

        block = DataBlock.from_polars(df)
        if feature_prefix:
            source = self._hidden_source
            prefix = (source.feature_prefix if source else
                      '@'.join([self.config.model_module, self.config.model_clean_name, str(model_num), submodel]))
            block.update(feature = [f'{prefix}.{col}' for col in block.feature])

        block = block.align_secid_date(align_secid , align_date)
        return block

    def hidden_values_path(self , model_num : int , model_date : int , submodel : str):
        return self._representation_path('hidden_values', model_num, model_date, submodel)

    def pred_values_path(self , model_num : int , model_date : int , submodel : str):
        return self._representation_path('pred_values', model_num, model_date, submodel)

    def _representation_path(self, folder: str, model_num: int, model_date: int, submodel: str, *, version=None):
        path = self.path.snapshot(folder)
        if version is None and (self._hidden_source is not None or self._version_source_cache):
            version = self._bound_cache_version(model_num, model_date, submodel)
        if version is not None:
            path /= version
        return path / f'{model_num}.{model_date}.{submodel}.feather'

    def predict_dates(self , dates : Base.alias.DateType) -> Self:
        """predict recent days"""
        dates = Dates(dates)
        if dates.empty:
            return self
        self.load_data(dates.min , dates.max)
        pred_dates = dates.slice(end = max(self.data.test_full_dates))
        if pred_dates.empty:
            return self
        assert any(self.path.model_dates < pred_dates.min) , f'no model date before {pred_dates}'
        df_task = pd.DataFrame({
            'pred_dates' : pred_dates ,
            'model_date' : [max(self.path.model_dates[self.path.model_dates < d]) for d in pred_dates] ,
            'calculated' : 0
        })
        torch.set_grad_enabled(False)
        self.config.apply_inference_device('retrospective')
        df_list : list[pd.DataFrame] = []
        for model_date , df_sub in df_task.query('calculated == 0').groupby('model_date'):
            assert isinstance(model_date , int) and model_date in self.model_dates , \
                f'model_date {model_date} not in {self.model_dates}'
            for model_num in self.path.use_model_nums:
                model_param = self.config.model_param[model_num]
                tdates = df_sub['pred_dates'].unique()
                self.data.setup('retrospective' ,  model_param , model_date , retro_start_date = tdates.min() , retro_end_date = tdates.max())
                model = self.model.load_model(model_num , model_date , self.path.use_submodel , model_param = model_param)

                for batch_input in self.data.retrospective_dataloader():
                    tdate = batch_input.date0
                    if tdate not in pred_dates or len(batch_input) == 0:
                        continue
                    df = model.get_batch_data(batch_input).pred_df(colnames = self.model_name , model_num = model_num)
                    df_list.append(df)
                    df_task.loc[df_task['pred_dates'] == tdate , 'calculated'] = 1

        if df_list:
            self.cached_df = pd.concat(df_list , axis = 0).groupby(['date','secid'])[self.model_name].mean().reset_index()
        return self

    @factories.batch_outputs
    def save_preds(
        self , df : pd.DataFrame | None = None ,
        overwrite = False , secid_col = SECID_COLS , date_col = DATE_COLS
    ) -> Self:
        if df is None:
            df = self.cached_df
        if df.empty:
            return self
        for date , subdf in df.groupby(date_col):
            subdf = subdf.drop(columns='date').set_index(secid_col)
            self.path.set_vb(self.vb_level + 1 , self.indent + 1)
            self.path.save_pred(subdf , cast(int, date) , overwrite)
            self.current_update_dates.append(date)
        if not self.current_update_dates:
            self.logger.stdout(df)
            raise ValueError(f'No update dates for {self.path.pred_name}')
        return self

    @property
    def deploy_required(self) -> bool:
        return MACHINE.hfm_factor_dir is not None

    def deploy(self , overwrite = False) -> Self:
        """deploy df by day to class.destination"""
        if MACHINE.hfm_factor_dir is None:
            return self
        try:
            path_deploy = MACHINE.hfm_factor_dir.joinpath(self.path.pred_name)
            path_deploy.parent.mkdir(parents=True,exist_ok=True)
            if overwrite:
                dates = self.path.pred_dates
            else:
                deployed_dates = [int(path.name.removesuffix('.txt').split('_')[-1]) for path in path_deploy.glob('*.txt')]
                dates = np.setdiff1d(self.path.pred_dates , deployed_dates)

            for date in dates:
                df = self.path.load_pred(date , vb_level = 'never')
                df.to_csv(path_deploy.joinpath(f'{self.path.pred_name}_{date}.txt') , sep='\t', index=False, header=False)
                self.current_deploy_dates.append(date)
        except OSError as e:
            self.logger.error(f'{self.path.pred_name} deploy error: {e}')

        return self

    def df_corr(
        self , df = None , window = 30 ,
        secid_col = SECID_COLS , date_col = DATE_COLS
    ) -> pd.DataFrame:
        """prediction correlation of ecent days"""
        if df is None:
            df = self.cached_df
        if df is None:
            return NotImplemented
        dates : Any = df[date_col].unique()
        dates = np.sort(dates)[-window:]
        df = df.query(f'{date_col} in @dates')
        assert isinstance(df , pd.DataFrame) , f'{type(df)} is not a DataFrame'
        return df.pivot_table(values = self.model_name , index = secid_col , columns = date_col).fillna(0).corr()

    @classmethod
    def get_model(cls , model_name : str) -> Self:
        model = PredictorPath.SelectModels(model_name)[0]
        return cls(model)

    @classmethod
    def update(
        cls , model_name : str | None = None ,
        start = None , end = None , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1
    ) -> Base.UpdateFlag:
        """Update prediction factors to '//hfm-pubshare/HFM各部门共享/量化投资部/龙昌伦/Alpha' """
        cls.SetClassVB(vb_level , indent)
        cls.logger.note('Update since last update!')
        if start is not None or end is not None:
            cls.logger.stdout(f'Update from {start} to {end}' , idt = 1)
        models = PredictorPath.SelectModels(model_name)
        if model_name is None:
            cls.logger.stdout(f'model_name is None, update all prediction models (len={len(models)})' , idt = 1)
        flags = Base.UpdateFlagList()
        for model in models:
            md = cls(model , indent = indent , vb_level = vb_level)
            with md.logger.subprocess(idt = 1 , vb = 1):
                flags += md.update_preds(update = True , overwrite = False , start = start , end = end)
        return flags.summarize()

    @classmethod
    def recalculate(
        cls , model_name : str | None = None ,
        start = None , end = None , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1
    ) -> Base.UpdateFlag:
        """Recalculate all model predictions"""
        cls.SetClassVB(vb_level , indent)
        cls.logger.note('Recalculate All!')
        if start is not None or end is not None:
            cls.logger.stdout(f'Recalculate from {start} to {end}' , idt = 1)
        models = PredictorPath.SelectModels(model_name)
        if model_name is None:
            cls.logger.stdout(f'model_name is None, update all prediction models (len={len(models)})' , idt = 1)
        flags = Base.UpdateFlagList()
        for model in models:
            md = cls(model)
            with md.logger.subprocess(idt = 1 , vb = 1):
                flags += md.update_preds(update = False , overwrite = True , start = start , end = end)
        return flags.summarize()
