"""
Callback to perform detailed factor and portfolio level analysis
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import pandas as pd
import numpy as np
from typing import Any , Literal , TypeAlias
from matplotlib.figure import Figure

from pathlib import Path
from src.shared.model_report import DETAIL_REPORT, report_name, replace_sheets, save_report

from src.data.loader.trade_data import delisted_price_grace
from src.proj import Proj , Const
from src.proj.util.catcher.html import HtmlCatcher

from src.proj.bases import TestType
from src.res.factor.util import StockFactor 
from src.res.factor.api import FactorTestAPI
from src.res.model.util import BaseCallBack

__all__ = ['DetailedAlphaAnalysis', 'replay_saved_analysis_tasks']

_replay_models: ContextVar[Path | None] = ContextVar('analysis_replay_models', default=None)


@contextmanager
def replay_saved_analysis_tasks(source_models: Path):
    """Include the source build's historical analysis families during a staged replay."""
    token = _replay_models.set(source_models)
    try:
        yield
    finally:
        _replay_models.reset(token)

FactorChoice : TypeAlias = Literal['first' , 'avg']

class DetailedAlphaAnalysis(BaseCallBack):
    """Detailed Factor and Portfolio Level Analysis"""
    CB_ORDER : int = 50
    CB_KEY_PARAMS = ['tasks', 't50_backend', 'generator_backend', 'prepared_universe_mode', 'analysis_snapshot']
    TABLE_VB_LEVELS = {'factor@frontface':'max'}
    FIGURE_VB_LEVELS = {
        'factor@ic_curve@best.market': 2 , 
        'factor@group_return@best':2 ,
        'factor@group_percentile@best':2 ,
        't50@perf_curve@best.univ':2 ,
        # 'screen@perf_curve@best.univ':2 ,
        'reinforce@perf_curve@best.univ':2 ,
    }

    def __init__(self , 
        trainer , 
        tasks : list[TestType | str] = ['factor' , 't50'] , t50_backend: str = 'auto',
        prepared_universe_root=None, prepared_universe_mode='off',
        generator_backend=None, prepared_market_root=None, analysis_snapshot='auto', **kwargs
    ) -> None:
        super().__init__(trainer , **kwargs)
        if (models := _replay_models.get()) is not None:
            staged = self.config.base_path.base
            original = models / staged.parent.name / staged.name / 'snapshot' / 'detailed_alpha'
            historical = [kind for kind in TestType if
                          (original / ('factor_perf_test' if kind == TestType.FACTOR else f'{kind}_fmp_test')).is_dir()]
            tasks = list(dict.fromkeys([*tasks, *historical]))
        if t50_backend not in ('legacy', 'array', 'auto'):
            raise ValueError(f'unknown t50_backend: {t50_backend}')
        self.plot_enabled = getattr(trainer, 'test_plot', None) is not False
        self.force_full_fmp = False
        self.t50_backend = t50_backend
        if prepared_universe_mode not in ('off', 'auto', 'required'):
            raise ValueError(prepared_universe_mode)
        if generator_backend not in (None, 'legacy', 'array', 'auto'):
            raise ValueError(generator_backend)
        if generator_backend is not None and t50_backend != 'auto' and generator_backend != t50_backend:
            raise ValueError('conflicting generator_backend and t50_backend')
        if analysis_snapshot not in ('off', 'auto', 'required'):
            raise ValueError(analysis_snapshot)
        self.analysis_snapshot = analysis_snapshot
        self.generator_backend = generator_backend
        self.prepared_market_root = prepared_market_root
        self.prepared_universe_root = prepared_universe_root
        self.prepared_universe_mode = prepared_universe_mode
        assert all(task in TestType for task in tasks) , \
            f'TASKS must be a list of valid tasks: {TestType} , but got {tasks}'

        self.tasks = ','.join(tasks)
        self.factor_tasks = [TestType(task) for task in tasks if task in ['factor']]
        self.fmp_tasks = [TestType(task) for task in tasks if task not in ['factor']]

        self.test_results : dict[str , pd.DataFrame] = {}
        self.test_figures : dict[str , Figure] = {}
        self.snap_folder.mkdir(exist_ok=True , parents=True)

    def __bool__(self):
        return bool(self.tasks)
        
    @property
    def snap_folder(self): return self.config.base_path.snapshot('detailed_alpha')
    @property
    def path_result_data(self): return self.config.base_path.rslt(report_name(DETAIL_REPORT))
    @property
    def path_result_plot(self): return self.config.base_path.rslt('detailed_alpha_plot.pdf')
    @property
    def table_vb_levels(self) -> dict[str,Any]: return {k:v for k,v in self.TABLE_VB_LEVELS.items() if k in self.test_results}
    @property
    def figure_vb_levels(self) -> dict[str,Any]: return {k:v for k,v in self.FIGURE_VB_LEVELS.items() if k in self.test_figures}
    @property
    def factor_names(self) -> list[str] | Any: 
        return self.trainer.model_submodels
    @property
    def test_dates(self) -> np.ndarray: return self.trainer.data.test_full_dates

    def get_factor(self , pred_dates : np.ndarray , which : FactorChoice = 'avg') -> StockFactor:
        if which == 'first':
            df = self.record.get_preds(pred_dates = pred_dates , model_num = 0 , closest = True)
        elif which == 'avg' and getattr(self, 'repair_dates', None) is not None:
            df = self.record.read_metric_preds(pred_dates, average=True)
        elif which == 'avg':
            df = self.record.get_avg_preds(pred_dates = pred_dates , closest = True)
        else:
            raise ValueError(f'Invalid which: {which}')
        df = df.rename(columns={'submodel':'factor_name'}).pivot_table('pred',['secid','date'],'factor_name').reset_index()
        factor = StockFactor(df , factor_names = self.factor_names)
        return factor

    def get_factor_for_factor_test(self):
        test_dates = self.test_dates[::5]
        if getattr(self, 'repair_dates', None) is not None:
            return self.get_factor(self.repair_dates).set_pseudo_date(test_dates)
        if Const.Model.resume_factor_perf is False:
            return self.get_factor(test_dates)
        else:
            saved_dates = FactorTestAPI.factor_stats_saved_dates(self.snap_folder)
            target_dates = np.setdiff1d(test_dates , saved_dates)
            if len(target_dates) == 0:
                target_dates = test_dates[-1:]
            factor = self.get_factor(target_dates).set_pseudo_date(test_dates)
            return factor

    def get_factor_for_fmp_test(self):
        if Const.Model.resume_fmp is False or getattr(self, 'force_full_fmp', False):
            return self.get_factor(self.test_dates)
        elif Const.Model.resume_fmp.startswith('trailing_'):
            trailing_days = int(Const.Model.resume_fmp.removeprefix('trailing_'))
            assert trailing_days > 0 , f'trailing_days must be greater than 0 , but got {trailing_days}'
            pred_last_date = self.config.resumed_max_pred_date
            port_last_date = FactorTestAPI.last_portfolio_date(self.snap_folder , self.fmp_tasks)
            last_date = min(pred_last_date , port_last_date)
            test_date_num = sum(self.test_dates > last_date) + trailing_days
            return self.get_factor(self.test_dates[-test_date_num:])
        else:
            raise ValueError(f'Invalid resuming test fmp option: {Const.Model.resume_fmp}')

    @delisted_price_grace(7)  # get_factor_for_factor_test samples every five sessions.
    def factor_test(self):
        if not self.factor_tasks:
            return
        self.logger.note('Factor Perf Test')
        with self.logger.subprocess(idt = 1):
            with self.logger.timer(f'FactorPerfTest.get_factor'):
                factor = self.get_factor_for_factor_test()
            with self.logger.timer(f'FactorPerfTest.load_day_rets'):
                from src.res.factor.util.classes.analysis_inputs import CURRENT
                if CURRENT.get() is None:
                    factor.day_returns()
            with self.logger.timer(f'FactorPerfTest.within_benchmarks'):
                factor.within_benchmarks()

            for task in self.factor_tasks:
                self.logger.divider(vb = 2)
                with self.logger.timer(f'FactorPerfTest.{task}' , enter_vb=1):
                    results = FactorTestAPI.run_test(
                        task , factor , test_path = self.snap_folder , 
                        resume = self.config.is_resuming , save_resumable = True , 
                        start = self.trainer.config.beg_date , end = self.trainer.config.end_date ,
                        indent = self.indent + 1 , vb_level = self.vb_level + 1,
                        plot=getattr(self, 'plot_enabled', True), title_prefix=self.config.model_name)

                    self.test_results.update({f'{task}@{k}':v for k,v in results.get_rslts().items()})
                    if getattr(self, 'plot_enabled', True):
                        self.test_figures.update({f'{task}@{k}':v for k,v in results.get_figs().items()})

    def fmp_test(self):
        if not self.fmp_tasks:
            return
        self.logger.note('Factor FMP Test')
        with self.logger.subprocess(idt = 1):
            with self.logger.timer(f'FactorFMPTest.get_factor'):
                factor = self.get_factor_for_fmp_test()
            with self.logger.timer(f'FactorFMPTest.load_alpha_models'):
                factor.alpha_models()
            with self.logger.timer(f'FactorFMPTest.load_risk_models'):
                factor.risk_model()
            with self.logger.timer(f'FactorFMPTest.load_universe'):
                from src.res.factor.util.classes.universe import Universe
                from src.res.factor.util.classes.analysis_inputs import CURRENT
                from src.res.model.util.data.training_analysis_snapshot import TrainingAnalysisSnapshot
                snapshot = CURRENT.get()
                universe_portfolio = (
                    snapshot.universe(factor.date, name='top-1000')
                    if isinstance(snapshot, TrainingAnalysisSnapshot) else None
                )
                if universe_portfolio is None:
                    universe_portfolio = Universe(
                        'top-1000', prepared_root=self.prepared_universe_root,
                        prepared_mode=self.prepared_universe_mode).get(factor.date).rename('univ')
            with self.logger.timer(f'FactorFMPTest.load_day_quotes' ):
                if snapshot is None:
                    factor.day_quotes()

            for task in self.fmp_tasks:
                self.logger.divider(vb = 2)
                with self.logger.timer(f'FactorFMPTest.{task}' , enter_vb=1):
                    task_kwargs: dict[str, Any] = {'t50_backend': self.t50_backend} if task == TestType.T50 else {}
                    if task in (TestType.T50, TestType.SCREEN, TestType.REVSCREEN, TestType.REINFORCE):
                        task_kwargs['universe_portfolio'] = universe_portfolio
                        if snapshot is not None:
                            task_kwargs['generator_backend'] = self.t50_backend if task == TestType.T50 else 'auto'
                            task_kwargs.pop('t50_backend', None)
                        if getattr(self, 'generator_backend', None) is not None:
                            task_kwargs['generator_backend'] = self.generator_backend
                            task_kwargs.pop('t50_backend', None)
                        if getattr(self, 'prepared_market_root', None) is not None:
                            task_kwargs['prepared_market_root'] = self.prepared_market_root
                    results = FactorTestAPI.run_test(
                        task , factor , test_path = self.snap_folder , 
                        resume = self.config.is_resuming , save_resumable = True , 
                        start = self.trainer.config.beg_date , end = self.trainer.config.end_date,
                        indent = self.indent + 1 , vb_level = self.vb_level + 1,
                        plot=getattr(self, 'plot_enabled', True), title_prefix=self.config.model_name,
                        **task_kwargs)

                    self.test_results.update({f'{task}@{k}':v for k,v in results.get_rslts().items()})
                    if getattr(self, 'plot_enabled', True):
                        self.test_figures.update({f'{task}@{k}':v for k,v in results.get_figs().items()})

    @staticmethod
    def training_report_attachment_name(path : Path , model_name : str , html_filename : str | None) -> str:
        """Mail name for a training report, sharing the html attachment's model suffix.

        Disk files stay generic (``detailed_alpha_data.tar``). The suffix is the html
        stem from ``model_name`` through ``_at_<timestamp>`` when that token is present,
        so a recipient can match data and plot to the same html.
        """
        if not model_name:
            raise ValueError('model_name is required')
        return f'{path.stem}_{DetailedAlphaAnalysis._html_model_suffix(html_filename , model_name)}{path.suffix}'

    @staticmethod
    def _html_model_suffix(html_filename : str | None , model_name : str) -> str:
        """Html stem from ``model_name`` to the end, or ``model_name`` when it is absent."""
        if not html_filename:
            return model_name
        stem = Path(html_filename).stem
        folded = f'_{stem.lower()}_'
        if len(folded) != len(stem) + 2:
            return model_name
        pos = folded.find(f'_{model_name.lower()}_')
        if pos < 0:
            return model_name
        return stem[pos:]

    def display_export(self):
        self.logger.note('Display Analytic Results')
        for name , vb_level in self.table_vb_levels.items():
            if not Proj.verbose(vb_level):
                continue
            df = self.test_results[name].copy()
            df = df.reset_index(drop=isinstance(df.index , pd.RangeIndex))
            for col in df.columns:
                if col in ['pf','bm','excess','annualized','mdd','te','ret']: 
                    df[col] = df[col].map(lambda x:f'{x:.2%}')
                elif col in ['ir','calmar','turnover','IC_avg' , 'IC_std' , 'IC(ann)' , 'ICIR', 'IC_mdd' , '|IC|_avg']: 
                    df[col] = df[col].map(lambda x:f'{x:.3f}')
                elif df.columns.name in ['group'] and (isinstance(col , int) or str(col).isdigit()):
                    df[col] = df[col].map(lambda x:f'{x:.3%}')
            self.logger.display(df , title = f'Table: {name.title()}:')

        from src.proj.db.io.figure import figure_io_lock

        if self.figure_vb_levels:
            with figure_io_lock:
                for name, vb_level in self.figure_vb_levels.items():
                    if Proj.verbose(vb_level):
                        self.logger.display(self.test_figures[name], title=f'Figure: {name.title()}:')

        self.trainer.test_report_futures.append(save_report(self.path_result_data, self.test_results, prefix='Detailed Alpha Analysis Datas'))
        reports = [self.path_result_data]
        if self.plot_enabled and self.test_figures:
            from src.proj.db.io.async_saver import AsyncSaver

            saves = self.trainer.deferred_saves
            target = self.path_result_plot if saves is None else saves.stage_file(self.path_result_plot)
            self.trainer.test_pdf_future = AsyncSaver.figs(
                self.test_figures, target,
                prefix='Detailed Alpha Analysis Plots', indent=self.indent + 1, vb_level=self.vb_level + 1)
            if saves is None:
                reports.append(self.path_result_plot)
        primary = HtmlCatcher.PrimaryInstance
        html_filename = primary.filename if primary is not None else None
        for report in reports:
            Proj.exit_files.append(
                report ,
                filename = self.training_report_attachment_name(report , self.config.model_name , html_filename) ,
            )

    def repair_factor_metrics(self, dates: np.ndarray):
        """Refresh only factor sheets when forward returns for saved scores mature."""
        self.repair_dates = dates
        self.plot_enabled = False
        with self.analysis_scope():
            self.factor_test()
        replace_sheets(self.path_result_data, self.test_results)

    def analysis_scope(self):
        from src.res.factor.util.classes.analysis_inputs import return_label_scope
        from src.res.model.util.data.training_analysis_snapshot import TrainingAnalysisSnapshot
        scope = return_label_scope()
        mode = getattr(self, 'analysis_snapshot', 'auto')
        if mode != 'off':
            try:
                snapshot = TrainingAnalysisSnapshot(
                    dates=self.test_dates, allow_partial=mode == 'auto',
                )
                scope = snapshot.activate()
            except (OSError, ValueError, KeyError) as error:
                if mode == 'required':
                    raise
                self.logger.note(f'Training analysis snapshot unavailable; using original inputs: {error}')
        return scope

    def on_test_end(self):
        if not self.tasks:
            return
        assert self.factor_names, 'factor_names is empty'
        with self.analysis_scope(), self.logger.paragraph('Detailed Alpha Analysis' , 3):
            self.factor_test()
            self.fmp_test()
            self.display_export()
