"""
Predictor recorder for trainer
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from functools import cached_property
from pathlib import Path

from src.proj import PATH , Const , CALENDAR , Save , Load , Base , Dates
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.prediction_scores import evaluation_score_names
from .pipeline import TrainerPipeline
from .base_trainer import BaseTrainer

__all__ = ['PredRecorder']
class PredRecorder(TrainerPipeline):
    """Trainer predictor recorder class, used to record the predictor results"""
    PRED_KEYS = ['model_num' , 'model_date' , 'submodel' , 'batch_idx']
    PRED_IDXS = ['secid' , 'date']
    PRED_COLS = ['pred' , 'label']
    def __init__(self , trainer_or_config : BaseTrainer | ModelConfig) -> None:
        self.bound_with(trainer_or_config)
        self.folder_preds.mkdir(exist_ok=True , parents=True)
        self.folder_avg_preds.mkdir(exist_ok=True , parents=True)

    def __repr__(self):
        return f'{self.__class__.__name__}(trainer={self.trainer})'

    @property
    def pred_idx(self):
        """unique index for each prediction batch"""
        return f'{self.model_num}.{self.model_date}.{self.model_submodel}.{self.batch_idx}'

    @cached_property
    def pred_dict(self) -> dict[str,pd.DataFrame]:
        """stored predictions for each batch"""
        return {}

    @cached_property
    def resumed_models(self) -> pd.DataFrame:
        """
        Resumed models in testing, these models are finished and will not be loaded and tested again. 
        Columns: model_num, model_date

        The dataframe is the same for both scenarios of resuming testing from last pred date and last model date.
        """
        return pd.DataFrame(columns = ['model_num' , 'model_date'])
    @property
    def snap_folder(self) -> Path: 
        """folder to save model predictions"""
        return self.base_path.snapshot('pred_recorder')
    @property
    def folder_preds(self) -> Path:
        """folder to save model predictions"""
        return self.snap_folder.joinpath('preds')
    @property
    def folder_avg_preds(self) -> Path:
        """folder to save averaged model predictions"""
        return self.snap_folder.joinpath('avg_preds')
    @property
    def folder_records(self) -> Path:
        """folder to save prediction records, such as missing pred dates"""
        return self.snap_folder.joinpath('records')
    @property
    def min_test_date(self) -> int:
        """minimum test date , considering the data and config"""
        return max(self.data.min_test_date , self.config.beg_date)
    @property
    def max_test_date(self) -> int:
        """maximum test date , considering the data and config"""
        return max(self.data.max_test_date , self.config.end_date)

    def save_preds(
        self , df : pd.DataFrame , model_date : int , model_num : int , 
        append : bool = False , async_save : bool = False
    ) -> None:
        if df.empty:
            return
        
        old_path = [path for path in self.folder_preds.glob('*.feather') if path.name.startswith(f'{model_num}.{model_date}.')]
        assert len(old_path) <= 1 , f'Multiple old paths found for model {model_num} at date {model_date}: {old_path}'
        if old_path and append:
            old_df = Load.df(old_path[0])
            keys = self.PRED_KEYS + self.PRED_IDXS
            df = pd.concat([old_df , df], ignore_index=True).drop_duplicates(subset=keys, keep='last').sort_values(
                by=keys, ignore_index=True
            )
            
        min_pred_date , max_pred_date = df['date'].min() , df['date'].max()
        path = self.folder_preds.joinpath(f'{model_num}.{model_date}.{min_pred_date}.{max_pred_date}.feather')
        self.update_missing_pred_dates(CALENDAR.range(min_pred_date , max_pred_date , 'td') , df['date'].unique())
        if old_path and path != old_path[0]:
            Path(old_path[0]).unlink()
        Save.df(df , path , async_save = async_save , overwrite = True , future_group = 'pred_recorder' , vb_level = 'max')

    def save_avg_preds(self , model_date : int , async_save : bool = False) -> None:
        Save.async_wait_all(future_group = 'pred_recorder' , caller_name = self.__class__.__name__)
        pred_paths = [path for path in self.folder_preds.glob('*.feather') if path.name.split('.')[1] == str(model_date)]
        df = Load.df(pred_paths , key_column = None)
        if df.empty:
            return
        df = df.groupby(['model_date' , 'submodel' , 'secid' , 'date'])[['pred' , 'label']].mean().reset_index()
        min_pred_date , max_pred_date = df['date'].min() , df['date'].max()
        path = self.folder_avg_preds.joinpath(f'{model_date}.{min_pred_date}.{max_pred_date}.feather')
        Save.df(df , path , async_save = async_save , overwrite = True , future_group = 'pred_recorder' , vb_level = 'max')

    def update_avg_preds(self , pred_df : pd.DataFrame) -> pd.DataFrame:
        if pred_df.empty:
            return pred_df.drop(columns = ['model_num'] , errors='ignore')
        avg_df = pred_df.groupby(['model_date' , 'submodel' , 'secid' , 'date'])[['pred' , 'label']].mean().reset_index()
        for model_date in avg_df['model_date'].unique():
            avg_paths = [path for path in self.folder_avg_preds.glob('*.feather') if path.name.startswith(f'{model_date}.')]
            assert len(avg_paths) <= 1 , f'Multiple old paths found for model {model_date}: {avg_paths}'
            if avg_paths:
                old_path = avg_paths[0]
                old_df = Load.df(old_path)
            else:
                old_path = None
                old_df = pd.DataFrame()
            new_df = avg_df.query('model_date == @model_date').reset_index(drop=True)
            if not old_df.empty:
                new_df = pd.concat([old_df , new_df]).drop_duplicates(subset=['model_date' , 'submodel' , 'secid' , 'date'] , keep='last').\
                    sort_values(by=['model_date' , 'submodel' , 'secid' , 'date']).reset_index(drop=True)

            min_pred_date , max_pred_date = new_df['date'].min() , new_df['date'].max()
            new_path = self.folder_avg_preds.joinpath(f'{model_date}.{min_pred_date}.{max_pred_date}.feather')
            if old_path and old_path != new_path:
                old_path.unlink()
            Save.df(new_df , new_path , overwrite = True , vb_level = 'max')
            
        self.logger.note(f'Updated avg preds for pred dates {pred_df["date"].unique()}')
        return avg_df

    def archive_model_records(self) -> pd.DataFrame:
        records : list[tuple[int,int]] = []
        for model_num , model_date , _ , _ in self.config.base_path.iter_model_archives():
            records.append((model_num , model_date))
        df = pd.DataFrame(records , columns = ['model_num' , 'model_date']) if records else pd.DataFrame(columns = ['model_num' , 'model_date']).astype(int)
        df = df.drop_duplicates().sort_values(by=['model_num' , 'model_date'])
        df['next_model_date'] = df.groupby('model_num')['model_date'].shift(-1)
        return df

    def pred_records(self) -> pd.DataFrame: 
        """model_date/model_num of saved predictions"""
        return pd.DataFrame([[path , *path.name.split('.')[:4]] for path in self.folder_preds.glob('*.feather')], columns = ['path' , 'model_num' , 'model_date' , 'min_pred_date' , 'max_pred_date']).\
            astype({'model_num' : int , 'model_date' : int , 'min_pred_date' : int , 'max_pred_date' : int})

    def avg_pred_records(self) -> pd.DataFrame:
        return pd.DataFrame([[path , *path.name.split('.')[:3]] for path in self.folder_avg_preds.glob('*.feather')], columns = ['path' , 'model_date' , 'min_pred_date' , 'max_pred_date']).\
            astype({'model_date' : int , 'min_pred_date' : int , 'max_pred_date' : int})

    def update_missing_pred_dates(self , required_dates : Base.intDates, existing_dates : Base.alias.DateType = None):
        """log missing prediction dates in records folder"""
        existing_missing_dates = self.get_missing_pred_dates()
        missing_dates = existing_missing_dates.union(required_dates , inplace = False)
        if existing_dates is not None:
            missing_dates = missing_dates.diff(existing_dates)

        PATH.dump_json({'missing_dates' : missing_dates.dates.tolist()} , 
                       self.folder_records.joinpath('missing_pred_dates.json') , overwrite = True)

    def get_missing_pred_dates(self) -> Dates:
        """get missing prediction dates from records folder"""
        try:
            path = self.folder_records.joinpath('missing_pred_dates.json')
            if not path.exists():
                return Dates()
            return Dates(PATH.read_json(path)['missing_dates'])
        except Exception:
            return Dates()

    @cached_property
    def retrained_models(self) -> list[tuple[int,int]]:
        """retrained models for resumed testing , must be tested"""
        return []

    @classmethod
    def empty_preds(cls) -> pd.DataFrame:
        """empty predictions dataframe"""
        return pd.DataFrame(columns = cls.PRED_KEYS + cls.PRED_IDXS + cls.PRED_COLS)

    def append_retrained_model(self) -> None:
        """
        append retrained model to retrained_models list
        """
        self.retrained_models.append((self.model_date , self.model_num))

    @cached_property
    def has_purged_preds(self) -> bool:
        return False

    def purge_retrained_model_preds(self, nodes=None) -> None:
        """Invalidate refitted members and trim earlier predictions routed past a new node."""
        nodes = self.retrained_models if nodes is None else nodes
        if not nodes:
            return
        by_number: dict[int, set[int]] = {}
        for date, number in nodes:
            by_number.setdefault(number, set()).add(date)
        all_dates = set().union(*by_number.values())
        for records in (self.pred_records(), self.avg_pred_records()):
            for row in records.to_dict('records'):
                changed = by_number.get(row['model_num'], set()) if 'model_num' in row else all_dates
                cutoff = min((d for d in changed if d >= row['model_date']), default=None)
                if cutoff is None or row['max_pred_date'] <= cutoff:
                    continue
                old_path = Path(row['path'])
                if row['model_date'] < cutoff and row['min_pred_date'] <= cutoff:
                    frame = Load.df(old_path)
                    frame = frame.loc[frame['date'] <= cutoff].reset_index(drop=True)
                    if not frame.empty:
                        prefix = old_path.name.rsplit('.', 3)[0]
                        path = old_path.with_name(f'{prefix}.{frame.date.min()}.{frame.date.max()}.feather')
                        Save.df(frame, path, overwrite=True, vb_level='max')
                old_path.unlink()
                self.has_purged_preds = True

    def purge_outdated_model_preds(self) -> None:
        archive_records = self.archive_model_records()
        pred_records = self.pred_records()
        new_pred_records = archive_records.merge(pred_records , on=['model_num' , 'model_date'] , how='outer')
        new_pred_records['next_model_date'] = new_pred_records['next_model_date'].fillna(99991231)
        df = new_pred_records.query('min_pred_date <= model_date or max_pred_date > next_model_date')
        if df.empty:
            self.logger.stdout(f'No outdated predictions found, no purge needed')
            return

        purge_info = f'Purged outdated predictions, {len(df)} models(date/num) partially purged :'
        self.logger.display(df , title = purge_info)
        for _ , (model_date , model_num , path , next_model_date) in df.loc[:,['model_date' , 'model_num' , 'path' , 'next_model_date']].iterrows():
            df = Load.df(path).query('date <= @next_model_date and date >= @model_date').reset_index(drop=True)
            Path(path).unlink()
            self.save_preds(df , model_date , model_num)
        self.has_purged_preds = True

    def purge_duplicated_model_preds(self) -> None:
        """purge duplicated model predictions"""
        Save.async_wait_all(future_group = 'pred_recorder' , caller_name = self.__class__.__name__)
        pred_records = self.pred_records()
        pred_records = pred_records.sort_values(by = ['model_date' , 'model_num' , 'max_pred_date' , 'min_pred_date'] , ascending = [True , True , False , True])
        obsolete_records = pred_records[pred_records.duplicated(subset = ['model_date' , 'model_num'])]

        avg_pred_records = self.avg_pred_records()
        avg_pred_records = avg_pred_records.sort_values(by = ['model_date' , 'max_pred_date' , 'min_pred_date'] , ascending = [True , False , True])
        obsolete_avg_records = avg_pred_records[avg_pred_records.duplicated(subset = ['model_date'])]
        if obsolete_records.empty and obsolete_avg_records.empty:
            return
        purge_info = f'Purged obsolete predictions'
        if not obsolete_records.empty:
            purge_info += f', {len(obsolete_records)} model preds'
            for path in obsolete_records['path']:
                Path(path).unlink()
        if not obsolete_avg_records.empty:
            purge_info += f', {len(obsolete_avg_records)} avg model preds'
            for path in obsolete_avg_records['path']:
                Path(path).unlink()
        purge_info += f' deleted!'
        self.logger.stdout(purge_info)
        self.has_purged_preds = True

    def setup_resuming_status(self) -> None:
        """
        setup resuming status for previous saved predictions
        notes:
        - only resume predictions before the last model date if resume option is 'last_model_date'
        - only resume predictions with all submodels
        """ 
        self.resume_info = ''
        if self.config.module_type == 'linear' or not self.config.is_resuming or not Const.Model.resume_test:
            return
        
        self.resumed_models = pd.DataFrame(columns=['model_date', 'model_num'])
        pred_records = self.pred_records().query('max_pred_date >= @self.min_test_date & min_pred_date <= @self.max_test_date')
        if pred_records.empty:
            self.resume_info = f', no saved preds found'
            self.config.resumed_max_pred_date = 19000101
            return

        closest_model_date = pred_records.groupby('model_num')['model_date'].max().min() # noqa: F841
        min_pred_date = pred_records.groupby('model_num')['min_pred_date'].min().max()
        if self.min_test_date < CALENDAR.td(min_pred_date , -5): # leave 5 days buffer for resume testing model
            self.resume_info = f', but new test start {self.min_test_date} is too many days earlier than saved preds {min_pred_date}, forfeiting resume preds'
            self.config.resumed_max_pred_date = 19000101
            return
 
        missing_dates = self.get_missing_pred_dates().slice(self.min_test_date , self.max_test_date)
        max_pred_date = min([
            pred_records.groupby('model_num')['max_pred_date'].max().min(),
            CALENDAR.td(missing_dates.min , -1).td if missing_dates else self.max_test_date,
            self.max_test_date
        ])
        
        valid_models = pred_records.query('model_date <= @closest_model_date')
        prev_models = valid_models.query('model_date < @closest_model_date')
        resumed_models = prev_models.query('max_pred_date <= @max_pred_date')[['model_date' , 'model_num']].reset_index(drop=True)
        self.resumed_models = resumed_models
        if self.retrained_models:
            # Later unaffected archives can extend beyond a hole left by refitting an earlier node.
            max_pred_date = min(max_pred_date, min(date for date, _ in self.retrained_models))
        if Const.Model.resume_test_start == 'last_model_date':
            if not prev_models.empty:
                max_pred_date = min(max_pred_date , prev_models['max_pred_date'].max())
            self.config.resumed_max_pred_date = max_pred_date
            self.resume_info = f', recognize past saved preds before model date {self.resumed_models["model_date"].max()} and prediction date {self.config.resumed_max_pred_date}'
        elif Const.Model.resume_test_start == 'last_pred_date':
            self.config.resumed_max_pred_date = max_pred_date
            self.resume_info = f', recognize past saved preds before prediction date {self.config.resumed_max_pred_date}'
    
    def prepare_linear_test(self) -> None:
        """Resolve exact completed dates before final inputs are read in data stage."""
        self.purge_outdated_model_preds()
        completed = np.array([], dtype=int)
        empty_dates = np.array([], dtype=int)
        if self.config.is_resuming and Const.Model.resume_test:
            dates = self.data.test_full_dates
            coverage_path = self.folder_records / 'linear_empty_dates.json'
            if coverage_path.is_file():
                empty_dates = np.asarray(PATH.read_json(coverage_path)['empty_dates'], dtype=int)
            records = self.pred_records().query('min_pred_date <= @dates.max() & max_pred_date >= @dates.min()')
            if not records.empty:
                saved = Load.df(records['path'].tolist(), key_column=None)
                saved = saved.query('model_num == 0 & submodel == "best"')
                completed = np.intersect1d(dates, saved.loc[np.isfinite(saved['pred']), 'date'].unique())
        self.data.linear_completed_dates = completed
        self.data.linear_known_empty_dates = empty_dates
        self.data.linear_pending_dates = np.setdiff1d(self.data.test_full_dates, np.union1d(completed, empty_dates))
        self.config.resumed_max_pred_date = int(completed.max()) if len(completed) else 19000101
        self.resumed_models = pd.DataFrame(columns=['model_date', 'model_num'])
        self.resume_info = f', linear: {len(completed)} completed dates, {len(self.data.linear_pending_dates)} pending dates'
        self.logger.note(self.resume_info.lstrip(', '), vb=1)

    def append_batch_preds(self) -> None:
        if self.pred_idx in self.pred_dict.keys() or self.batch_output.empty: 
            return
        df = self.batch_data.pred_df().dropna(how = 'all').query('date in @self.data.test_full_dates')
        if df.empty:
            return
        df['submodel'] = self.model_submodel
        if 'score_stock' in self.batch_output.other:
            df = pd.concat((
                df.assign(pred=df['pred.0']),
                df.assign(pred=df['pred.1'], submodel=f'{self.model_submodel}_stock'),
            ), ignore_index=True)
        elif (which_output := self.trainer.model_param.get('which_output' , 0)) is None:
            df['pred'] = df.loc[:,[col for col in df.columns if col.startswith('pred.')]].mean(axis=1)
        else:
            df['pred'] = df[f'pred.{which_output}']
        df = df.assign(model_num = self.model_num , model_date = self.model_date , batch_idx = self.batch_idx)
        df = df.loc[:,self.PRED_KEYS + self.PRED_IDXS + self.PRED_COLS]
        self.pred_dict[self.pred_idx] = df

    def collect_model_preds(self) -> None:
        if not self.pred_dict:
            return
        new_preds = pd.concat(self.pred_dict.values(), ignore_index=True)
        self.save_preds(new_preds , self.model_date , self.model_num , append = True , async_save = True)
        from src.ops.scheduling.model_update_notifications import completed_node

        if not new_preds.empty:
            completed_node('test', int(self.model_date), int(self.model_num))
        self.pred_dict.clear()
        self.updated_test_nodes.add(int(self.model_date))

    @cached_property
    def updated_test_nodes(self) -> set[int]:
        return set()

    test_predictions_purged = False

    def complete_dates(self, folder: Path, prefix: str, dates: np.ndarray) -> bool:
        """Check persisted date and submodel pairs rather than filename bounds alone."""
        if not len(dates):
            return True
        paths = list(folder.glob(f'{prefix}.*.feather'))
        if len(paths) != 1:
            return False
        first, last = map(int, paths[0].stem.split('.')[-2:])
        if first > int(dates[0]) or last < int(dates[-1]):
            return False
        try:
            pairs = pd.read_feather(paths[0], columns=['date', 'submodel']).drop_duplicates()
        except (OSError, ValueError, KeyError):
            return False
        names = evaluation_score_names(self.config)
        counts = pairs[pairs.submodel.isin(names)].groupby('date').size()
        return bool(np.isin(dates, counts.index[counts == len(names)]).all())

    def completed_test_node(self, model_date: int, model_num: int) -> bool:
        if (not self.can_skip_test_nodes or self.retrained_models or self.test_predictions_purged):
            return False
        dates = self.node_test_dates(model_date)
        return self.complete_dates(self.folder_preds, f'{model_num}.{model_date}', dates)

    @property
    def can_skip_test_nodes(self) -> bool:
        return (self.config.requires_fit and self.config.module_type in ('nn', 'boost')
                and self.config.is_resuming and 'fit' not in self.config.queue_of_stages
                and self.data.use_data != 'predict' and Const.Model.resume_test
                and Const.Model.resume_test_start == 'last_pred_date')

    def node_test_dates(self, model_date: int) -> np.ndarray:
        dates = self.data.test_full_dates
        return dates[(dates > model_date) & (dates <= self.data.next_model_date(model_date))]

    def collect_avg_preds(self) -> None:
        date = int(self.model_date)
        if (self.can_skip_test_nodes and not self.test_predictions_purged
                and date not in self.updated_test_nodes
                and self.complete_dates(self.folder_avg_preds, str(date), self.node_test_dates(date))):
            return
        self.save_avg_preds(date, async_save=True)
        
    def read_metric_preds(self, dates: np.ndarray, *, average=False) -> pd.DataFrame:
        """Read stored scores without modifying prediction or missing-date records."""
        columns = ['model_num', 'model_date', 'submodel', 'date', 'secid', 'pred']
        if average:
            columns.remove('model_num')
        if not len(dates):
            return pd.DataFrame(columns=columns)
        records = self.avg_pred_records() if average else self.pred_records()
        dates = np.sort(dates)
        starts = dates.searchsorted(records.min_pred_date)
        ends = dates.searchsorted(records.max_pred_date, side='right')
        frames = []
        for path in records.loc[starts < ends, 'path']:
            frame = pd.read_feather(path, columns=columns)
            frames.append(frame[frame.date.isin(dates)])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    def get_preds(self , pred_dates : Base.intDates , model_num : int | None = None , closest : bool = False) -> pd.DataFrame:
        # maybe give start and end dates to the function? so that analysis can start from last analysis date, instead of last pred date
        pred_dates = Dates(pred_dates)
        if pred_dates.empty:
            return self.empty_preds()
        pred_records = self.pred_records().query('min_pred_date <= @pred_dates.max & max_pred_date >= @pred_dates.min')
        if model_num is not None:
            pred_records = pred_records.query('model_num == @model_num')
        if pred_records.empty:
            self.logger.error(f'No pred records found for test dates {pred_dates}')
            if closest:
                pred_records = self.pred_records().query('max_pred_date <= @pred_dates.min')
                closest_pred_date = pred_records['max_pred_date'].max() # noqa: F841
                pred_records = pred_records.query('max_pred_date == @closest_pred_date')
                df = Load.df({path:path for path in pred_records['path']} , key_column = 'path')
            else:
                df = self.empty_preds()
        else:
            df = Load.df({path:path for path in pred_records['path']} , key_column = 'path')
            self.update_missing_pred_dates(pred_dates , df['date'].unique())
        df = self.try_fill_na_label(df , try_rewrite = True).drop(columns = ['path'] , errors = 'ignore')
        df = df.query('date in @pred_dates.dates').reset_index(drop = True)
        return df

    def get_avg_preds(self , pred_dates : np.ndarray , closest : bool = False) -> pd.DataFrame:
        # maybe give start and end dates to the function? so that analysis can start from last analysis date, instead of last pred date
        if len(pred_dates) == 0:
            return self.empty_preds()
        avg_pred_records = self.avg_pred_records().query('min_pred_date <= @pred_dates.max() & max_pred_date >= @pred_dates.min()')
        pred_records = self.pred_records().query('min_pred_date <= @pred_dates.max() & max_pred_date >= @pred_dates.min()')
        [self.save_avg_preds(model_date) for model_date in np.setdiff1d(pred_records['model_date'] , avg_pred_records['model_date'])]
        
        avg_pred_records = self.avg_pred_records().query('min_pred_date <= @pred_dates.max() & max_pred_date >= @pred_dates.min()')
        if avg_pred_records.empty:
            self.logger.error(f'No avg pred records found for test dates {pred_dates}')
            pred_df = self.get_preds(pred_dates , closest = closest)
            df = self.update_avg_preds(pred_df)
            if df.empty:
                if closest:
                    avg_pred_records = self.avg_pred_records().query('max_pred_date <= @pred_dates.min()')
                    closest_avg_pred_date = avg_pred_records['max_pred_date'].max() # noqa: F841
                    avg_pred_records = avg_pred_records.query('max_pred_date == @closest_avg_pred_date')
                    df = Load.df({path:path for path in avg_pred_records['path']} , key_column = 'path')
                else:
                    df = self.empty_preds()
        else:
            df = Load.df({path:path for path in avg_pred_records['path']} , key_column = 'path')
        df = self.try_fill_na_label(df , try_rewrite = not self.can_skip_test_nodes).drop(columns = ['path'] , errors = 'ignore')
        df = df.query('date in @pred_dates').reset_index(drop = True)
        return df

    def try_fill_na_label(self , pred_df : pd.DataFrame , try_rewrite : bool = True) -> pd.DataFrame:
        if pred_df.empty:
            return pred_df
        new_df = pred_df.assign(na_label = pred_df['label'].isna()).groupby('date')['na_label'].all().reset_index()
        na_label_dates = new_df.query('na_label == True')['date'].unique()
        if len(na_label_dates) == 0:
            return pred_df
        new_df = self.data.y_label(na_label_dates).rename(columns = {'label' : 'new_label'})
        pred_df = pred_df.merge(new_df , on = ['secid' , 'date'] , how = 'left')
        pred_df['label'] = pred_df['label'].where(pred_df['label'].notna(), pred_df['new_label'])
        if try_rewrite and 'path' in pred_df.columns:
            for path in pred_df['path'].unique():
                subdf = pred_df.query('path == @path').drop(columns = ['path']).reset_index(drop = True)
                if not subdf.empty and subdf['new_label'].notna().any():
                    self.logger.stdout(f'Rewriting na label for {path}')
                    Save.df(subdf.drop(columns = ['new_label']) , path , overwrite = True , vb_level = 'max')
        return pred_df.drop(columns = ['new_label']).reset_index(drop = True)

    def on_configure_model(self):
        self.setup_resuming_status()
        if self.resume_info:
            self.logger.stdout(f'Resume testing {self.resume_info}')

    def on_fit_model_end(self):
        self.append_retrained_model()

    def on_test_start(self):
        if self.config.module_type == 'linear':
            return  # Prepared in data stage, before reading final inputs.
        self.purge_retrained_model_preds()
        self.purge_outdated_model_preds()
        self.test_predictions_purged = self.has_purged_preds
        if self.has_purged_preds or self.retrained_models:
            self.setup_resuming_status()
            self.has_purged_preds = False
        if self.resume_info:
            self.logger.stdout(f'Resume testing {self.resume_info}')
    
    def on_test_batch_end(self): 
        self.append_batch_preds()

    def on_test_model_end(self):
        self.collect_model_preds()

    def on_test_model_date_end(self):
        self.collect_avg_preds()

    def on_test_end(self):
        self.purge_duplicated_model_preds()
        if self.config.module_type == 'linear':
            empty_dates = [date for date, count in self.data._final_loader.coverage_by_date.items() if not count]
            empty_dates = np.union1d(self.data.linear_known_empty_dates, empty_dates).astype(int)
            PATH.dump_json({'empty_dates': empty_dates.tolist()},
                           self.folder_records / 'linear_empty_dates.json', overwrite=True)
        avg_pred_records = self.avg_pred_records()
        if not avg_pred_records.empty:
            self.logger.stdout(f'Avg model preds updated to {avg_pred_records["max_pred_date"].max()}')
