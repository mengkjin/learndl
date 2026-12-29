"""
Callback to perform basic test of RankIC
"""
from __future__ import annotations
from copy import copy
from src.shared.model_report import BASIC_REPORT, report_name

import pandas as pd
import numpy as np
from typing import Any, cast

from src.proj import Save , Load

from src.res.model.runtime import BaseCallBack
from src.res.model.runtime.prediction_scores import evaluation_score_names
from src.res.model.runtime.report_saving import save_report, save_report_snapshot

__all__ = ['BasicTestResult', 'basic_group_stats']

def basic_group_stats(frame: pd.DataFrame) -> pd.Series:
    """Compute the five model evaluation statistics for one complete-case group.

    Callers remove missing predictions and either evaluation label before grouping.
    Reuse pandas average ranks and sample-standardized returns across statistics.
    """
    pred_rank = frame['pred'].rank()
    pct = pred_rank / frame['pred'].count()
    rtn = frame['rtn_lag1_10']
    standardized = (rtn - rtn.mean()) / (rtn.std() + 1e-6)
    return pd.Series({
        'rankic_rtn': pred_rank.corr(rtn.rank()),
        'rankic_std': pred_rank.corr(frame['std_lag1_10'].rank()),
        'top5pct': standardized.loc[pct >= .95].mean(),
        'mid20pct': standardized.loc[(pct >= .4) & (pct < .6)].mean(),
        'bot5pct': standardized.loc[pct < .05].mean(),
    })


class BasicTestResult(BaseCallBack):
    """Basic Test of RankIC against unified eval labels (rtn/std_lag1_10)."""

    EVAL_LABELS : tuple[str, ...] = ('rtn_lag1_10' , 'std_lag1_10')
    EVAL_LABEL_MATURITY = 11
    _stat_cols : tuple[str, ...] = ('rankic_rtn' , 'rankic_std' , 'top5pct' , 'mid20pct' , 'bot5pct')
    
    def __init__(self , trainer , **kwargs) -> None:
        super().__init__(trainer , **kwargs)
        self.snap_folder.mkdir(exist_ok=True , parents=True)

    @property
    def model_test_dates(self) -> np.ndarray: 
        return self.trainer.data.model_test_dates
    @property
    def test_full_dates(self) -> np.ndarray: 
        return self.trainer.data.test_full_dates
    @property
    def snap_folder(self): 
        return self.config.base_path.snapshot('basic_test')
    @property
    def path_test_df(self): 
        return self.snap_folder.joinpath('test_by_date.feather')
    @property
    def path_result(self): 
        return self.config.base_path.rslt(report_name(BASIC_REPORT))

    @property
    def stat_cols(self) -> list[str]:
        return list(self._stat_cols)

    @property
    def test_df_cols(self) -> list[str]:
        return ['model_num' , 'model_date' , 'submodel' , 'date' , *self.stat_cols]

    @classmethod
    def complete_dates(cls, frame, members, submodels) -> np.ndarray:
        if not set(cls._stat_cols).issubset(frame.columns):
            return np.array([], dtype=int)
        complete = frame.dropna(subset=list(cls._stat_cols))
        complete = complete[complete.model_num.isin(members) & complete.submodel.isin(submodels)]
        counts = complete.drop_duplicates(['date', 'model_num', 'submodel']).groupby('date').size()
        return counts.index[counts == len(members) * len(submodels)].to_numpy()

    @classmethod
    def pending_dates(cls, frame, dates, members, submodels) -> np.ndarray:
        return np.setdiff1d(dates, cls.complete_dates(frame, members, submodels))

    def _attach_eval_labels(self , preds : pd.DataFrame) -> pd.DataFrame:
        """Load fixed evaluation targets independently of training label sources."""
        if preds.empty:
            return preds
        dates = np.sort(preds['date'].unique())
        y_blk = self.data.datas.blocks['y']
        if (not y_blk.initiated or any(c not in y_blk.feature for c in self.EVAL_LABELS)
                or (self.data.resume_input is not None and not np.isin(dates, y_blk.date).all())):
            # Training y contains only selected targets, and may use no default y.
            # Load full cross sections so on-demand neutralisation is unchanged.
            y_blk = self.data.datas.load_one('y', dates=dates, evaluation=True)
        if y_blk.initiated and set(self.EVAL_LABELS).issubset(y_blk.feature):
            selected = copy(y_blk).align_date(dates, inplace=True).align_feature(list(self.EVAL_LABELS), inplace=True)
            y_df = selected.to_dataframe().reset_index()
        else:
            y_df = pd.DataFrame(columns=['secid', 'date', *self.EVAL_LABELS])
        preds = preds.drop(columns=[c for c in self.EVAL_LABELS if c in preds.columns] , errors='ignore')
        return preds.merge(y_df , on=['secid' , 'date'] , how='left')

    def complete_test_df(self, target_dates: np.ndarray | None = None) -> pd.DataFrame:
        df = Load.df(self.path_test_df) if self.config.is_resuming else pd.DataFrame()
        if df.empty or not all(col in df.columns for col in self.stat_cols):
            df = pd.DataFrame(columns=self.test_df_cols)
        else:
            df = df[['model_num' , 'model_date' , 'submodel' , 'date' , *self.stat_cols]]

        prior_rows = len(df)
        if target_dates is None:
            for node, member in self.record.retrained_models:
                df = df.loc[~((df.model_num == member) & (df.date > node))]
            target_dates = BasicTestResult.pending_dates(
                df, self.test_full_dates, self.config.model_num_list, evaluation_score_names(self.config))
            preds = self.record.get_preds(target_dates)
        else:
            preds = self.record.read_metric_preds(target_dates)
        preds = preds.dropna(subset=['pred'])
        if preds.empty and len(df) == prior_rows:
            return df
        if not preds.empty:
            preds = self._attach_eval_labels(preds).dropna(subset=['pred' , *self.EVAL_LABELS])

        if preds.empty:
            new_df = pd.DataFrame(columns=self.test_df_cols)
        else:
            grouped = preds.groupby(by=['model_num' , 'model_date' , 'submodel' , 'date'], as_index=True)
            # pandas 2.2 drops grouping columns; stubs lag the include_groups argument.
            new_df = cast(Any, grouped.apply)(basic_group_stats, include_groups=False).reset_index()
        if df.empty:
            df = new_df
        elif not new_df.empty:
            keys = ['model_num', 'model_date', 'submodel', 'date']
            df = df.set_index(keys).combine_first(new_df.set_index(keys)).sort_index().reset_index()
            df = df[self.test_df_cols]

        Save.df(
            df.reset_index(drop=True), self.path_test_df, empty_ok=True, async_save=True, copy_for_safety=False, overwrite=True,
            prefix = f'Basic Test Result' , vb_level = self.vb_level + 1 , indent = self.indent + 1)

        return df

    def on_test_end(self): 
        """update test_summary"""
        self.write_summary(self.complete_test_df())

    def write_summary(self, df: pd.DataFrame):
        df_date = df.query('date in @self.test_full_dates').copy()
        if df_date.empty:
            return

        with self.logger.paragraph('Test Summary' , 3): 
            if df_date['model_date'].nunique() == 1 or not self.config.requires_fit:
                # only one model_date, calculate by year
                df_date['model_date'] = (df_date['date'].astype(int) // 10000).apply(lambda x:f'Y{x}')
            else:
                df_date['model_date'] = df_date['model_date'].astype(str)

            df_date = df_date.melt(
                id_vars=['model_num' , 'model_date' , 'submodel' , 'date'] , var_name='stat' , value_name='value').\
                reset_index(drop=False)
            df_model = df_date.groupby(['model_num' , 'model_date' , 'submodel' , 'stat'])[['value']].\
                mean().reset_index().rename(columns={'model_date':'entry'})

            col_cats = {
                'submodel' : list(dict.fromkeys([*self.config.submodels, *df_model['submodel'].unique()])),
                'stat' : self.stat_cols,
                'entry' : [md for md in df_model['entry'].unique()] + ['Avg' , 'Sum' , 'Std' , 'T' , 'IR']
            }

            for col, cats in col_cats.items():
                if col in df_date.columns:
                    df_date[col] = pd.Categorical(df_date[col] , categories = cats, ordered=True) 
                if col in df_model.columns:
                    df_model[col] = pd.Categorical(df_model[col] , categories = cats, ordered=True) 

            df_date = df_date.sort_values(by=['model_num' , 'submodel' , 'model_date' , 'stat' , 'date']).reset_index(drop=True)
            df_model = df_model.sort_values(by=['model_num' , 'submodel' , 'entry' , 'stat']).reset_index(drop=True)

            dfs : dict[str,pd.DataFrame | pd.Series | Any] = {}
            dfs['Avg'] = df_date.groupby(['model_num','submodel','stat'],observed=True)[['value']].mean()
            dfs['Sum'] = df_date.groupby(['model_num','submodel','stat'],observed=True)[['value']].sum()
            dfs['Std'] = df_date.groupby(['model_num','submodel','stat'],observed=True)[['value']].std()

            dfs['T']   = ((dfs['Avg'] / dfs['Std']) * (len(df_date['date'].unique())**0.5))
            dfs['IR']  = ((dfs['Avg'] / dfs['Std']) * ((240 / 10)**0.5))

            stat_df = pd.concat([df.reset_index().assign(entry=k) for k,df in dfs.items()])

            # display summary
            df = pd.concat([df_model , stat_df])

            base_name = self.config.model_name
            if self.config.module_type == 'boost' and self.config.boost_optuna: 
                base_name += '.optuna'
            df['model_num'] = df['model_num'].map(lambda x: f'{base_name}.{x}')
            
            test_summary = df.rename(columns={'model_num':'model'}).\
                pivot_table('value' , 'entry' , ['model' , 'submodel' , 'stat'] , observed=True).round(4)
            self.container.dataframes['test_summary'] = test_summary

            # more than 100 rows of test_df_model means the cycle is month / day
            df_display = test_summary
            if len(df_display) > 100: 
                df_display = df_display.loc[['Avg' , 'Sum' , 'Std' , 'T' , 'IR']]          
            criterion_accuracy = list(self.config.criterion_accuracy.keys())[0]
            caption = (
                f'Table: Test Summary for Models '
                f'(rankic_rtn/std vs rtn_lag1_10/std_lag1_10, pct=zscore(rtn_lag1_10), train_acc={criterion_accuracy}):'
            )
            self.logger.display(df_display.round(3) , title = caption)
            
            # export excel
            test_summary = self._revert_col_names(test_summary)
            rslt = {'test_summary' : test_summary , 'test_by_model' : df_model}
            for model_num in self.config.model_num_list:
                df = df_date[df_date['model_num'] == model_num]
                df_day = df.pivot_table('value' , 'date' , ['submodel' , 'stat'] , observed=True)
                df_cum = df_day.cumsum()
                df_cum.columns = pd.MultiIndex.from_arrays(
                    [df_cum.columns.get_level_values(0) , [f'{col}_cum' for col in df_cum.columns.get_level_values(1)]],
                    names=['submodel' , 'stat']
                )
                df = self._revert_col_names(df_day).merge(df_cum , on = 'date')
                rslt[f'{model_num}'] = df
            for key, df in rslt.items():
                self.trainer.test_report_futures.append(
                    save_report_snapshot(self.snap_folder.joinpath(f'{key}.feather'), df)
                )
            self.trainer.test_report_futures.append(save_report(self.path_result, rslt, prefix='Test Summary'))

    @staticmethod
    def _revert_col_names(df : pd.DataFrame) -> pd.DataFrame:
        df.columns = pd.MultiIndex.from_arrays(
            [df.columns.get_level_values(i).astype(str) for i in range(df.columns.nlevels)],
            names=df.columns.names
        )
        return df
