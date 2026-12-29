"""
ModelPath: The all-in-one model path class for model training and inference.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import shutil
from datetime import datetime , timedelta
from functools import cached_property
from pathlib import Path
from typing import Any

from src.shared.class_property import class_property
from src.res.model.bindings import factories
from src.shared.file_ops import real_tree
from src.proj import PATH , DB , CALENDAR , Const , Logger , Base , Save , Load , Dates
from src.proj.core import as_int_array

from .basic import combine_full_name
from .model_file import ModelFile
from .directory import ModelDirectory

__all__ = ['ModelPath' , 'PredictorPath', 'source_models']

class ModelPath(ModelDirectory):
    """
    model path
    access stored model in learndl/models
    example:
        model_path = ModelPath('gru_day_V0')

    should supply a subdirectory under models/ , or a string that contains at least 'module_name@model_name' , or a ModelPath object
    full_name: [st@]module_type@module_name@model_name[@index]
        st: optional, short test mode
        module_type: nn, boost, db, factor
        module_name: module name under the module type
        model_name: model name , custom, can contain data types and hidden types
        index: optional, model index

    """
    @property
    def relative_base(self) -> str:
        return str(self.base.relative_to(PATH.model))

    @property
    def root_path(self) -> Path:
        return self.base.parent

    @cached_property
    def log_file(self):
        from src.proj.log.logfile import LogFile
        return LogFile.initialize('model' , 'operation' , f'{self.full_name}')

    @property
    def is_resumable(self) -> bool:
        if self.module_type == 'linear':
            return False  # only explicit resume=1 resumes a linear test
        return self.archive().exists() and any(p.is_file() for p in self.archive().rglob('*'))

    @property
    def model_nums(self) -> np.ndarray:
        """model numbers"""
        return self.sub_dirs(self.archive() , as_int = True)
    @property
    def model_dates(self) -> np.ndarray:
        """model dates"""
        if len(self.model_nums) == 0:
            return np.array([])
        return self.sub_dirs(self.archive(self.model_nums[-1]) , as_int = True)
    @property
    def model_submodels(self) -> np.ndarray:
        """model submodels"""
        if len(self.model_nums) == 0 or len(self.model_dates) == 0:
            return np.array([])
        return self.sub_dirs(self.archive(self.model_nums[-1] , self.model_dates[-1]) , as_int = False)

    def with_new_index(self , index : int):
        assert index > 0 , f'index {index} must be greater than 0'
        new_full_name_kwargs : dict[str,Any] = self.full_name_kwargs | {'model_name_index' : index}
        self.parse_input(combine_full_name(**new_full_name_kwargs))
        return self

    def with_full_name(self , full_name : str):
        self.parse_input(full_name)
        return self

    def replace_by(self , other : ModelPath):
        self.parse_input(other.full_name)
        return self

    @staticmethod
    def sub_dirs(path : Path , as_int = False) -> np.ndarray:
        """sub directories"""
        if not path.exists():
            return np.array([])
        arr = [sub.name for sub in path.iterdir() if sub.is_dir()]
        if as_int:
            arr = np.array([v for v in arr if v.isdigit()]).astype(int)
        return np.sort(arr)

    def __call__(self , *args):
        return self.base.joinpath(*[str(arg) for arg in args])
    def archive(self , *args) -> Path:
        """model archive path"""
        return self('archive' , *args)
    def conf(self , *args) -> Path:
        """model configs path"""
        return self('configs' , *args)
    def conf_file(self , key : str) -> Path:
        """model config file"""
        assert self , 'empty model path cannot have config files'
        return self('configs').joinpath(f"{key}.yaml")
    def rslt(self , *args) -> Path:
        """model results path"""
        return self('results' , *args)
    def snapshot(self , *args) -> Path:
        """model snapshot path"""
        return self('snapshot' , *args)
    def full_path(self , model_num , model_date , submodel) -> Path:
        """full model path of a given model date / num / submodel"""
        return self('archive', model_num , model_date , submodel)
    def model_file(self , model_num , model_date , submodel) -> ModelFile:
        """model file of a given model date / num / submodel"""
        return ModelFile(self('archive', model_num , model_date , submodel))
    def exists(self , model_num , model_date , submodel) -> bool:
        """check if a given model date / num / submodel exists"""
        path = self.full_path(model_num , model_date , submodel)
        if self.module_type not in ('nn', 'boost'):
            return path.is_dir() and any(file.is_file() for file in path.iterdir())
        required = 'state_dict.pt' if self.module_type == 'nn' else 'boost_dict.pt'
        weight = path / required
        return weight.is_file() and weight.stat().st_size > 0
    def mkdir(self , model_nums = None , exist_ok=False):
        """create model directory"""
        if not self.base.exists():
            self.base.mkdir(parents=True,exist_ok=exist_ok)
            self.log_operation('create_model_path')
        self.archive().mkdir(exist_ok=exist_ok)
        if model_nums is not None:
            [self.archive(mm).mkdir(exist_ok=exist_ok) for mm in model_nums]
        self.conf().mkdir(exist_ok=exist_ok)
        self.rslt().mkdir(exist_ok=True)
        self.snapshot().mkdir(exist_ok=True)

    def auto_reindex(self) -> ModelPath | None:
        """auto reindex model directory"""
        if self.is_null_model or self.is_short_test or not self.is_resumable or self.model_name_index == 1:
            return None
        target_model_path = self.copy().with_new_index(1)
        if target_model_path.base.exists():
            Logger.alert1(f'{PATH.relative(self.base)} remains! ({PATH.relative(target_model_path.base)} exists)')
            return None
        else:
            new_model_path = self.rename(target_model_path.model_clean_name , target_model_path.model_name_index)
            Logger.success(f'{PATH.relative(self.base)} >> {PATH.relative(target_model_path.base)}')
            return new_model_path

    def rename(self , new_clean_name : str , new_index : int = 1):
        from src.res.model.lifecycle.state import LifecycleState

        if not self.base.is_dir():
            return self._rename(new_clean_name, new_index)
        with LifecycleState(self.base).lock(existing_only=True):
            return self._rename(new_clean_name, new_index)

    def _rename(self, new_clean_name: str, new_index: int):
        """rename model directory"""
        # get new full name
        if new_clean_name == self.model_clean_name and new_index == self.model_name_index:
            return self
        old_full_name = self.full_name
        new_full_name = combine_full_name(**self.full_name_kwargs | {'model_clean_name' : new_clean_name , 'model_name_index' : new_index})
        assert not ModelPath(new_full_name).base.exists() , f'{new_full_name} already exists , cannot rename to it!'

        from src.ops.scheduling.model_dependency_changes import dependency_change

        with dependency_change(self.base, ModelPath(new_full_name).base):
            if (model_config_file := self.conf_file('model')).exists():
                configs = PATH.read_yaml(model_config_file) | {'model.name' : new_clean_name}
                PATH.dump_yaml(configs , model_config_file , overwrite = True)
            if (schedule_config_file := self.conf_file('schedule')).exists():
                configs = PATH.read_yaml(schedule_config_file) | {'model.name' : new_clean_name}
                PATH.dump_yaml(configs , schedule_config_file , overwrite = True)

            if self.log_file.host_file.exists():
                self.log_file.rename(new_full_name)

            if self.base.exists():
                old_base_path = self.base
                self.full_name_kwargs['model_clean_name'] = new_clean_name
                self.parse_input(new_full_name)
                old_base_path.rename(self.base)
                self.log_operation(f'rename_model_path from {old_full_name} to {new_full_name}')
        return self

    def clear_model_path(self):
        """Preserve published results and start a new build on the next fit."""
        from src.res.model.identity.model_identity import preserve_build
        from src.res.model.lifecycle.state import LifecycleState

        from src.ops.scheduling.model_dependency_changes import dependency_change

        with LifecycleState(self.base).lock(), dependency_change(self.base):
            if self.is_resumable and not self.is_short_test:
                Logger.error(f'{self} is resumable and not a short test model, cannot clear , you have to delete it manually')
                return
            preserve_build(self)
            for folder in (self.archive(), self.conf(), self.rslt(), self.snapshot(), self('metadata'), self('logs'), self('run_logs')):
                if folder.exists():
                    shutil.rmtree(folder)
            self.log_operation('clear_model_path')

    def remove_model_path(self):
        """delete model directory and log file , will ask for confirmation if not a short test model"""
        raise NotImplementedError('remove_model_path is not implemented')

    def confirm(self , model_module : str | None = None):
        """confirm model path"""
        if model_module:
            if self.model_module != model_module:
                raise ValueError(f'model_module of {self} is {self.model_module}, does not match given model_module {model_module}')
        if self.is_null_model:
            assert self.model_module == self.model_name , f'{self} is a null model, {self.model_module} and {self.model_name} do not match'

    def find_resumable_candidates(self , sort = True , folder_not_exist = False) -> list[ModelPath]:
        if self.is_null_model and self.model_module == self.model_name:
            return []
        else:
            candidates = []
            for path in self.root_path.glob('*'):
                if path.is_file() or path.name.startswith('./$@'):
                    continue
                model_path = self if path == self.base else ModelPath(path)
                if model_path.model_clean_name == self.model_clean_name and (model_path.is_resumable or folder_not_exist):
                    candidates.append(model_path)
            if sort:
                candidates.sort(key = lambda x: x.model_name_index)
            return candidates

    def find_resumable_candidates_indices(self , folder_not_exist = False) -> list[int]:
        candidates = self.find_resumable_candidates(sort = False, folder_not_exist = folder_not_exist)
        return [mp.model_name_index for mp in candidates]

    def find_new_index(self , folder_not_exist = False) -> int:
        """find unoccupied new index for a new model"""
        candidates_indices = self.find_resumable_candidates_indices(folder_not_exist = folder_not_exist)
        if not candidates_indices:
            return 1
        return int(np.setdiff1d(np.arange(1, max(candidates_indices) + 2),candidates_indices).min())

    def iter_model_archives(self , start_model_date : int = -1 , end_model_date : int = 99991231):
        if not self.archive().exists():
            return
        for model_num_path in self.archive().iterdir():
            if model_num_path.is_file():
                continue
            model_num = int(model_num_path.name)
            for model_date_path in model_num_path.iterdir():
                if model_date_path.is_file():
                    continue
                model_date = int(model_date_path.name)
                if model_date < start_model_date or model_date > end_model_date:
                    continue
                for submodel_path in model_date_path.iterdir():
                    if submodel_path.is_file():
                        continue
                    submodel = submodel_path.name
                    for file in submodel_path.rglob('*.*'):
                        if file.is_dir():
                            continue
                        yield model_num , model_date , submodel , file

    def load_config(self):
        """load model config"""
        return factories.load_config(self.base)
    def next_model_date(self):
        """next model date to train"""
        from src.proj import CALENDAR
        config = self.load_config()
        return CALENDAR.td(self.model_dates[-1] , config.interval).as_int()
    def collect_model_archives(self , start_model_date : int = -1 , end_model_date : int = 99991231) -> list[Path]:
        """collect model archive paths"""
        from src.res.model.lifecycle.state import LifecycleState
        return ([p for _,_,_,p in self.iter_model_archives(start_model_date , end_model_date)]
                + LifecycleState(self.base).portable_files())

    def log_operation(self , operation : str | None = None):
        if operation is None or not self:
            return
        self.log_file.write(operation)

    def check_last_operation(self , operation : str | None = None , interval_hours : int = 24) -> tuple[datetime | None, timedelta, bool]:
        """check if the last operation is within the interval
        Args:
            category (str | None): the category of the operation
            interval_hours (int): the interval in hours
        Returns:
            tuple[last_time , time_elapsed , skip]: the last operation time, the time elapsed, and whether to skip the operation
            - last_time: the time of the last operation , if no operation logs are found, return 2000-01-01
            - time_elapsed: the time elapsed since the last operation
            - skip: if the last operation is inside the interval and should be skipped
        """
        last_time = datetime(2000,1,1)
        entries = self.log_file.read() if operation else []
        for entry in entries:
            if entry.title == operation:
                last_time = entry.timestamp
                break

        time_elapsed = datetime.now() - last_time
        skip = time_elapsed.total_seconds() / 3600  < interval_hours
        return last_time , time_elapsed , skip

    def move_to_archive(self):
        """Move this directory after the workflow verifies its dependencies."""
        return factories.archive(self)

    def get_creation_time(self , all_resumables : bool = False):
        if all_resumables:
            candidates = self.find_resumable_candidates()
            if not candidates:
                return None
            else:
                return max([datetime.fromtimestamp(cand.base.stat().st_ctime) for cand in candidates])
        else:
            return datetime.fromtimestamp(self.base.stat().st_ctime)

    @classmethod
    def resume_from_archive(cls, start_with: str):
        """Restore a matching archive under the workflow's lifecycle guard."""
        return factories.restore(cls, start_with)


def source_models(root):
    """Yield complete identities and actual paths, including archived copies."""
    for base in sorted(root.glob('*/*')):
        try:
            real_tree(base)
            if not base.is_dir() or base.name.startswith('.'):
                continue
            if base.parent.name == 'archive':
                name, _, stamp = base.name.rpartition('.')
                if len(stamp) == 14 and stamp.isdigit() and (model := ModelPath(name)):
                    yield model, base, stamp
            elif model := ModelPath(base):
                yield model, base, ''
        except (AssertionError, OSError, ValueError):
            continue


class PredictorPath(ModelPath , Base.BoundLogger):
    """
    for a prediction model to predict recent/history data
    model dict stored in configs/proj/model_settings.yaml file under prediction section
    """
    START_DATE = 20170101
    FMP_STEP = 5
    @class_property
    def MODEL_DICT() -> dict[str, dict[str, Any]]:
        return Const.Model.strategies['prediction']

    def __init__(
        self, model_input : str | Base.strPath | ModelPath | None ,
        model_num : Base.intNums | Base.ALL | None = None ,
        submodel : str = 'best' , pred_name : str | None = None , * ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ) -> None:
        super().__init__(model_input = model_input , indent=indent, vb_level=vb_level, **kwargs)
        self._model_num = model_num
        self._submodel = submodel
        self._pred_name = pred_name

    def to_model_path(self) -> ModelPath:
        return ModelPath(self.base)

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}(pred_name={self.pred_name},full_name={self.full_name},'
            f'model_num={str(self._model_num)},submodel={self._submodel})'
        )

    def __eq__(self , other : PredictorPath):
        return (
            self.full_name == other.full_name and
            np.array_equal(self.use_model_nums , other.use_model_nums) and
            self._submodel == other._submodel
        )

    def to_model(self):
        return factories.predictor()(self)

    @property
    def is_stored_strategy(self) -> bool:
        return self.pred_name in self.MODEL_DICT

    @property
    def start(self) -> int:
        return self.START_DATE

    @property
    def pred_name(self) -> str:
        if self._pred_name is None:
            self._pred_name = self.model_name
        return self._pred_name

    @property
    def use_model_nums(self) -> np.ndarray:
        if self._model_num == 'all':
            return self.model_nums
        else:
            return as_int_array(self._model_num)

    @property
    def use_submodel(self) -> str:
        return self._submodel

    @property
    def pred_dates(self) -> Dates:
        """model pred dates"""
        return DB.dates('pred' , self.pred_name)

    @property
    def pred_target_dates(self) -> Dates:
        """model pred target dates"""
        if len(self.model_dates) == 0:
            return Dates()
        start = max(self.start , int(CALENDAR.td(min(self.model_dates) , 1)))
        end = None
        return Dates(start , end , updated = True)

    @property
    def fmp_dates(self) -> Dates:
        """model factor portfolio dates"""
        return DB.flat_dates(PATH.fmp_port / self.pred_name, prefix=f'{self.pred_name}.', suffix='.feather')

    @property
    def fmp_target_dates(self) -> Dates:
        """model factor portfolio target dates"""
        return self.pred_target_dates[::self.FMP_STEP]

    def save_pred(self , df : pd.DataFrame , date : int , overwrite = False , reason : str = '') -> None:
        """save model pred"""
        df = df.rename(columns={self.model_clean_name:self.pred_name , self.model_name:self.pred_name})
        saved = DB.save(df , 'pred' , self.pred_name , date , overwrite = overwrite ,
                        indent = self.indent + 1 , vb_level = self.vb_level + 1 , reason = reason)
        if saved and not self.is_short_test:
            from src.ops.artifact_exchange.production import saved as publish_saved

            publish_saved(DB.path('pred' , self.pred_name , date))

    def load_pred(self , date : int , closest = False , **kwargs) -> pd.DataFrame:
        """load model pred"""
        df = DB.load('pred' , self.pred_name , date , closest = closest , vb_level = 'max' , **kwargs)
        if not df.empty and self.pred_name not in df.columns:
            assert self.model_clean_name in df.columns or self.model_name in df.columns , \
                f'{self.pred_name} / {self.model_clean_name} / {self.model_name} not in df.columns : {df.columns}'
            df = df.rename(columns={self.model_clean_name:self.pred_name , self.model_name:self.pred_name})
            self.save_pred(df , date , overwrite = True , reason = f'column rename from {self.model_clean_name} to {self.pred_name}')
        return df

    def save_fmp(self , df : pd.DataFrame , date : int , overwrite = False) -> None:
        """save model factor portfolios for a given date (multiple portfolios in one dataframe)"""
        path = PATH.fmp_port.joinpath(self.pred_name , f'{self.pred_name}.{date}.feather')
        saved = Save.df(df , path , overwrite = overwrite , prefix = 'Model FMP' ,
                        indent = self.indent + 1 , vb_level = self.vb_level + 1)
        if not self.is_short_test:
            from src.ops.artifact_exchange.production import saved as publish_saved

            publish_saved(path , saved)

    def load_fmp(self , date : int , **kwargs) -> pd.DataFrame:
        """load model factor portfolios for a given date (multiple portfolios in one dataframe)"""
        path = PATH.fmp_port.joinpath(self.pred_name , f'{self.pred_name}.{date}.feather')
        if not path.exists():
            Logger.alert1(f'{path} does not exist')
        return Load.df(path)

    @property
    def account_dir(self) -> Path:
        """model factor portfolio account directory"""
        return PATH.fmp_acc.joinpath(self.pred_name)

    @classmethod
    def SelectModels(cls , pred_names : Base.alias.NamesType = None) -> list[PredictorPath]:
        """select prediction models"""
        pred_names = Base.ensure_name_list(pred_names,list(cls.MODEL_DICT.keys()))
        paths = []
        for key in pred_names:
            if key in cls.MODEL_DICT:
                reg_dict = cls.MODEL_DICT[key]
                name     = reg_dict['name']
                num      = reg_dict['num']
                submodel = reg_dict['submodel']
                from src.res.model.lifecycle.state import LifecycleState
                selected = cls(name, num, submodel, pred_name=key)
                try:
                    paths.append(LifecycleState.approved_path(selected, registered=True))
                except ValueError as exc:
                    Logger.warning(str(exc))
        return paths

    @classmethod
    def CollectModelArchives(
        cls , pred_names : Base.alias.NamesType = None ,
        start_model_date : int = -1 , end_model_date : int = 99991231) -> list[Path]:
        paths : list[Path] = []
        for model in cls.SelectModels(pred_names):
            paths.extend(model.collect_model_archives(start_model_date , end_model_date))
        return paths

    @classmethod
    def PackModelArchives(
        cls , start_model_date : int = -1 , end_model_date : int = 99991231
    ) -> Path:
        files = cls.CollectModelArchives(start_model_date = start_model_date , end_model_date = end_model_date)
        path = PATH.updater.joinpath('model_archives').joinpath(f'model_archives_{start_model_date}_{end_model_date}.tar')
        Save.pack(files , path , overwrite = True , indent = 0 , vb_level = 1)
        return path

    @classmethod
    def UnpackModelArchives(
        cls , path : Base.strPath | None = None , delete_tar = True , overwrite = False
    ) -> None:
        if path is None:
            paths = [p for p in PATH.main.glob('*.tar') if p.name.startswith('model_archives_')]
            paths += [p for p in PATH.updater.joinpath('model_archives').glob('*.tar')]
        else:
            paths = [Path(path)]

        for path in paths:
            Load.unpack(path , PATH.main , overwrite = overwrite , indent = 0 , vb_level = 1)
            if delete_tar:
                path.unlink()
