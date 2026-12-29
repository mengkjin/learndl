"""Portfolio account storage, management and task selection."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Literal, TypeAlias

from src.proj import Base, DB, Logger as Logger
from src.proj.util.functional.parallel import parallel
from src.res.portfolio.portfolio_accountant import (
    AccountConfig, AccountInputDataType, AccountInputType, PortfolioAccount, PortfolioAccountant,
)

__all__ = [
    'PortfolioAccountant', 'PortfolioAccountManager', 'PortfolioAccount', 'AccountInputDataType',
    'AccountInputType', 'AccountConfig', 'AccountAnalyticTaskType', 'PortCreatorType',
]

AccountAnalyticTaskType : TypeAlias = Literal[
    'FrontFace' , 'Perf_Curve' , 'Perf_Drawdown' , 'Perf_Year' ,
    'Perf_Month' , 'Perf_Excess' , 'Perf_Lag' , 'Exp_Style' ,
    'Exp_Indus' , 'Attrib_Source' , 'Attrib_Style']
PortCreatorType : TypeAlias = Literal['optim' , 'top']


class PortfolioAccountManager(Base.BoundLogger):
    """
    Manage portfolio accounts in a directory.
    """
    def __init__(self , account_dir : Base.strPath , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.account_dir = Path(account_dir)

        self.accounts : dict[str , PortfolioAccount] = {}
        self.account_metas : dict[str , dict[str, Any]] = {}

        self.load_dir_metas()

    def __repr__(self):
        return f'{self.__class__.__name__}({self.account_names})'

    @property
    def account_names(self):
        return list(self.accounts.keys())

    @cached_property
    def dir_loaded(self):
        return False

    @cached_property
    def account_paths(self):
        account_paths = {path.stem:path for path in self.account_dir.glob('*')}
        invalid = [path.name for path in account_paths.values() if not path.name.endswith(DB.TAR_SUFFIXES)]
        assert not invalid, f'{self.account_dir} contains non-tar files : {invalid}'
        return account_paths

    def load_dir_metas(self):
        for name , path in self.account_paths.items():
            self.account_metas[name] = PortfolioAccount.load_meta(path)
        return self

    def account_last_model_dates(self):
        if all(bool(meta) for meta in self.account_metas.values()):
            return {name:meta['last_model_date'] for name,meta in self.account_metas.items()}
        self.load_dir()
        return {name:account.max_model_date for name,account in self.accounts.items()}

    def account_last_end_dates(self):
        if all(bool(meta) for meta in self.account_metas.values()):
            return {name:meta['last_end_date'] for name,meta in self.account_metas.items()}
        self.load_dir()
        return {name:account.max_end_date for name,account in self.accounts.items()}

    def load_dir(self):
        if self.dir_loaded:
            return self
        for path in self.account_dir.glob('*.pkl'):
            if path.with_suffix('.tar').exists():
                path.unlink()
        func_calls = {path:(PortfolioAccount.load , (path ,)) for path in self.account_dir.glob('*')}
        dfs : dict[Path , PortfolioAccount] = parallel(func_calls)
        for path , account in dfs.items():
            self.accounts[path.stem] = account
        self._dir_loaded = True
        return self

    def append_accounts(self , **accounts : PortfolioAccount):
        for name , new_account in accounts.items():
            self.accounts[name] = PortfolioAccount.Concat(self.accounts.get(name , None) , new_account)
        return self

    def clear(self):
        self.accounts.clear()
        return self

    def deploy(self , fmp_names : Base.alias.NamesType = None , overwrite = False , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , async_save = True):
        fmp_names = Base.ensure_name_list(fmp_names , list(self.accounts.keys()))
        fmp_paths = {name:self.account_dir.joinpath(f'{name}.tar') for name in fmp_names}
        if not overwrite:
            existed = [path for path in fmp_paths.values() if path.exists()]
            assert not existed , f'Existed paths : {existed}'
        for name in fmp_names:
            self.accounts[name].save(fmp_paths[name] , indent = indent , vb_level = vb_level , async_save = async_save)
        return self

    def select_analytic(self , category : PortCreatorType , task_name : str , **kwargs):
        from .calculator import AnalyticCalculator
        from . import optim, top

        task_list = top.TASK_LIST if category == 'top' else optim.TASK_LIST
        match_task = [task for task in task_list if task.match_name(task_name)]
        assert match_task and len(match_task) <= 1 , f'no match or duplicate match tasks : {task_name}'
        task , task_name = match_task[0] , match_task[0].__name__
        if not hasattr(self , 'analytic_tasks'):
            self.analytic_tasks : dict[str , AnalyticCalculator] = {}
        # Top and optimized accounts share task names but use different calculators.
        if not isinstance(self.analytic_tasks.get(task_name), task):
            self.analytic_tasks[task_name] = task(**kwargs)
        return self.analytic_tasks[task_name]

    def analyze(
        self , category : PortCreatorType ,
        task_name : AccountAnalyticTaskType ,
        plot : bool = True , display : bool = True , **kwargs
    ):
        dfs = {name : df for name , df in self.accounts.items() if name.lower().startswith(category)}
        if not dfs:
            self.logger.skipping(f'No {category} accounts to account!')
        account = PortfolioAccount.Total(*dfs.values())

        if account.empty:
            return self
        task = self.select_analytic(category , task_name , **kwargs)
        task.calc(account)
        if plot:
            task.plot(show = display)
        return self
