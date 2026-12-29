"""
Portfolio builder for Factor Model Portfolio
"""

from __future__ import annotations
import itertools
import numpy as np

from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from src.proj import Proj , Base , Dates

from src.res.portfolio import Portfolio, Benchmark, PortfolioAccount
from src.res.factor.core import AlphaModel, PortCreateResult, PortCreator
from src.res.risk.risk_model import RISK_MODEL
from src.res.factor.fmp.fmp_basic import (
    get_prefix , get_port_index , get_strategy_name , get_suffix , get_factor_name ,
    get_full_name , parse_full_name , category_title
)

FMP_RESUME_VERSION = 'execution-daily-weights-v2'

__all__ = ['FMP_RESUME_VERSION', 'PortfolioBuilder' , 'PortfolioGroupBuilder']

class PortfolioBuilder(Base.BoundLogger):
    """
    category : str but in BUILDER_TYPES
    alpha : AlphaModel
    benchmark : Base.alias.SingleBenchmark
    lag : int , lag periods (not days)
    strategy : str
    suffixes : Base.alias.NamesType
    build_on : Portfolio | None

    optim accepted kwargs:
        prob_type : Base.PortOptimProblem | str = Base.PortOptimProblem.QUADPROG
        engine_type : Base.PortOptimEngine | str = Base.PortOptimEngine.MOSEK
        cvxpy_solver : Base.PortOptimCvxpySolver | str = Base.PortOptimCvxpySolver.MOSEK
        config_path : str | None = None
        opt_relax : bool = True
        opt_turn  : bool = True
        opt_qobj  : bool = True
        opt_qcon  : bool = True
        opt_short : bool = True
    top accepted kwargs:
        n_best : int = 50
        turn_control : float = 0.2
        buffer_zone : float = 0.8
        no_zone : float = 0.5
        indus_control : float = 0.1

    revscreen accepted kwargs:
        screen_ratio : float = 0.5
        screener : Base.alias.NamesType = "gru_day_V1"
        n_best : int = 50
        turn_control : float = 0.2
        buffer_zone : float = 0.8
        no_zone : float = 0.5
        indus_control : float = 0.1
        
    screen accepted kwargs:
        screen_ratio : float = 0.5
        sorter : Base.alias.NamesType = "gru_day_V1"
        n_best : int = 50
        turn_control : float = 0.2
        buffer_zone : float = 0.8
        no_zone : float = 0.5
        indus_control : float = 0.1
    
    reinforce accepted kwargs:
        screen_ratio : float = 0.5
        screener : Base.alias.NamesType = "gru_day_V1"
        n_best : int = 50
        turn_control : float = 0.2
        buffer_zone : float = 0.8
        no_zone : float = 0.5
        indus_control : float = 0.1
    """
    def __init__(
        self , category : str | Any , 
        alpha : AlphaModel , benchmark : Base.alias.SingleBenchmark = None, lag : int = 0 ,
        strategy : str = 'default' , suffixes : Base.alias.NamesType = None , build_on : Portfolio | None = None , 
        resume_path : Base.strPath | None = None , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):

        assert build_on is None or resume_path is None , 'build_on and resume_path cannot be provided together'
        
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.category     = category
        self.alpha        = alpha
        self.benchmark    = Benchmark.to_benchmark(benchmark)
        self.kwargs       = kwargs
        self.lag          = lag
        self.build_on     = build_on 

        self.resume_path  = resume_path
        
        self.prefix         = get_prefix(category)
        self.factor_name    = get_factor_name(alpha)
        self.benchmark_name = Benchmark.get_benchmark_name(benchmark)
        self.strategy       = get_strategy_name(category , strategy , kwargs)
        self.suffix         = get_suffix(lag , suffixes)

        self.creations : list[PortCreateResult] = []

        self.set_build_on(self.build_on)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name=\'{self.full_name}\',kwargs={self.kwargs},'+\
            f'{len(self.portfolio)} fmps,'+'not '* (not hasattr(self , 'account')) + 'accounted)'

    @property
    def min_alpha_date(self) -> int:
        dates = self.alpha.available_dates()
        return dates.min if dates else 99991231

    @cached_property
    def resumed_portfolio_end_date(self) -> int:
        return -1

    @property
    def resume_path_portfolio(self):
        if self.resume_path is None:
            return None
        else:
            return Path(self.resume_path) / FMP_RESUME_VERSION / 'portfolio' / f'{self.full_name.lower()}.feather'

    @property
    def resume_path_account(self):
        if self.resume_path is None:
            return None
        else:
            return Path(self.resume_path) / FMP_RESUME_VERSION / 'account' / f'{self.full_name.lower()}.tar'

    def set_build_on(self , build_on : Portfolio | None = None , start : int = -1 , end : int = 99991231):
        if build_on is None:
            self.portfolio = Portfolio(self.full_name)
        else:
            dates = build_on.port_date[(build_on.port_date >= start) & (build_on.port_date <= end) & (build_on.port_date < self.min_alpha_date)]
            self.portfolio = build_on.filter_dates(dates = dates).rename(self.full_name)
            self.resumed_portfolio_end_date = -1 if self.portfolio.empty else self.portfolio.port_date.max()
        return self

    def load_portfolio(self , start : int = -1 , end : int = 99991231):
        if self.resume_path_portfolio is not None:
            port = Portfolio.load(self.resume_path_portfolio)
            dates = port.port_date[(port.port_date >= start) & (port.port_date <= end) & (port.port_date < self.min_alpha_date)]
            self.portfolio = port.filter_dates(dates = dates).rename(self.full_name)
            self.resumed_portfolio_end_date = -1 if self.portfolio.empty else self.portfolio.port_date.max()
            if Proj.vb.is_max_level:
                self.logger.success(f'Load portfolio from {self.resume_path_portfolio} at {Dates(self.portfolio.port_date)}')
        return self

    def save_portfolio(self , append = False):
        if self.resume_path_portfolio is None:
            return self
        self.portfolio.save(self.resume_path_portfolio , overwrite = True , append = append , indent = self.indent , vb_level = self.vb_level + 1)
        return self
    
    @property
    def full_name(self):
        return '.'.join([self.prefix , self.factor_name , self.benchmark_name , self.strategy , self.suffix])
    
    @property
    def port_index(self):
        return get_port_index(self.full_name)

    @property
    def account(self):
        return self.portfolio.account
    
    def setup(self):
        creator_class = PortCreator.select_creator(self.category)
        self.creator = creator_class(self.full_name , indent = self.indent , vb_level = self.vb_level + 1 , **self.kwargs)
        return self
        
    def build(self , date : int):
        assert hasattr(self , 'creator') , 'PortfolioBuilder not setup!'
        assert self.alpha.has(date) , f'{self.alpha.name} has no data at {date}'
        init_port = self.portfolio.get(date , closest = True)
        port_rslt = self.creator.create(date , self.alpha.get(date , lag = self.lag) , self.benchmark , init_port)
        self.creations.append(port_rslt)
        self.portfolio.append(port_rslt.port.with_name(self.portfolio.name))
        self.port = port_rslt.port
        return self
    
    def accounting(self , start : int = -1 , end : int = 99991231 ,
                   analytic = True , attribution = True , * ,
                   trade_engine : Base.lit.TradeEngine = 'default' ,
                   daily = False):
        """Accounting portfolio through date, require at least portfolio"""
        self.portfolio.accounting(
            self.benchmark , start , end , 
            analytic and self.lag == 0 , attribution and self.lag == 0 ,
            trade_engine = trade_engine , daily = daily , with_index = self.port_index ,
            resume_path = self.resume_path_account , resume_end = self.resumed_portfolio_end_date , 
            resume_drop_last = False , save_after = True ,
            indent = self.indent + 1 , vb_level = self.vb_level
        )
        return self

    @classmethod
    def from_full_name(cls , full_name : str , alpha : AlphaModel , build_on : Portfolio | None = None , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        elements = parse_full_name(full_name)
        assert alpha.name.lower() == elements['factor_name'].lower() , f'Alpha name mismatch: {alpha.name} != {elements["factor_name"]}'
        return cls(alpha = alpha , build_on = build_on , indent = indent , vb_level = vb_level , **elements , **kwargs)
    
    @staticmethod
    def get_full_name(
        category : str , alpha : AlphaModel | str , 
        benchmark : Base.alias.SingleBenchmark = None , 
        strategy : str = 'default' , suffixes : Base.alias.NamesType = None , lag : int = 0 , **kwargs
    ):
        return get_full_name(category , alpha , benchmark , strategy , suffixes , lag , **kwargs)

class PortfolioGroupBuilder(Base.BoundLogger):
    """
    parallel_kwargs:
        can have list of builder_kwargs' components, but cannot overlap with builder_kwargs
    builder_kwargs:
        optim accepted kwargs:
            prob_type : Base.PortOptimProblem | str = Base.PortOptimProblem.QUADPROG
            engine_type : Base.PortOptimEngine | str = Base.PortOptimEngine.MOSEK
            cvxpy_solver : Base.PortOptimCvxpySolver | str = Base.PortOptimCvxpySolver.MOSEK
            config_path : str | None = None
            opt_relax : bool = True
            opt_turn  : bool = True
            opt_qobj  : bool = True
            opt_qcon  : bool = True
            opt_short : bool = True
        top accepted kwargs:
            n_best : int = 50
            turn_control : float = 0.2
            buffer_zone : float = 0.8
            no_zone : float = 0.5
            indus_control : float = 0.1
        screen accepted kwargs:
            screen_ratio : float = 0.5
            sorting_alpha : tuple[str , str , str | None] = ('pred' , 'gru_day_V1' , None)
            n_best : int = 50
            turn_control : float = 0.2
            buffer_zone : float = 0.8
            no_zone : float = 0.5
            indus_control : float = 0.1
    acc_kwargs:
        daily : bool = False
        analytic : bool = True
        attribution : bool = True
    """
    def __init__(
        self , 
        category : str ,
        alpha_models : AlphaModel | list[AlphaModel] , 
        benchmarks : Base.alias.MultipleBenchmark = None , 
        add_lag : int = 0 , 
        param_groups : dict[Any,dict[str,Any]] = {} ,
        daily : bool = False ,
        analytic : bool = True ,
        attribution : bool = True ,
        trade_engine : Base.lit.TradeEngine = 'default' ,
        resume : bool = False ,
        resume_path : Base.strPath | None = None ,
        start : int = -1 ,
        end : int = 99991231 ,
        caller = None ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.category = category

        self.alpha_models = alpha_models if isinstance(alpha_models , list) else [alpha_models]
        self.relevant_dates = (np.unique(np.concatenate([amodel.available_dates() for amodel in self.alpha_models])) if self.alpha_models else np.array([] , dtype=int))
        self.relevant_dates = self.relevant_dates[(self.relevant_dates >= start) & (self.relevant_dates <= end)]
        self.benchmarks = Benchmark.to_benchmarks(benchmarks)

        assert add_lag >= 0 , add_lag
        self.lags = [0 , add_lag] if add_lag > 0 else [0]

        if param_groups:
            self.param_groups = {key:(kwargs | kwg) for key,kwg in param_groups.items()}
        else:
            self.param_groups = {'default':kwargs}
        self.acc_kwargs : dict = {
            'analytic' : analytic , 
            'attribution' : attribution , 
            'daily' : daily , 
            'trade_engine' : trade_engine}

        self.resume = resume
        self.resume_path = Path(resume_path) if resume_path is not None and resume else None
        self.caller = caller
        self.start = start
        self.end = end

        self.builders : list[PortfolioBuilder] = []
        self.accounted = False

    @property
    def n_builders(self):
        return len(self.alpha_models) * len(self.benchmarks) * len(self.lags) * len(self.param_groups)

    @property
    def n_builds(self):
        return self.n_builders * len(self.relevant_dates)

    @property
    def class_name(self):
        if self.caller is None:
            return self.__class__.__name__
        else:
            return f'{str(self.caller)}.{self.__class__.__name__}'

    def __repr__(self) -> str:
        return f'{self.class_name}({self.category_title}, {self.n_builders} builders[{len(self.alpha_models)}alpha,{len(self.benchmarks)}bm,' + \
               f'{len(self.lags)}lag,{len(self.param_groups)}kwgs] & {len(self.relevant_dates)} dates, totaling {self.n_builds} builds)'

    def builders_info(self):
        msg = ' '.join([
            f'{self.class_name} has {self.n_builders} builders' , 
            f'({len(self.alpha_models)} alphas x {len(self.benchmarks)} bms x {len(self.lags)} lags x {len(self.param_groups)} kwgs)' ,  
            f'{self.n_builds} builds (x {len(self.relevant_dates)} dates , {Dates(self.relevant_dates)})'])
        self.logger.stdout(msg)
    
    def builders_setup(self):
        with self.logger.timer('setup' , enter_vb=3):
            self.builders.clear()
            self.accounted = False
            for (alpha , lag , bench , strategy) in itertools.product(self.alpha_models , self.lags , self.benchmarks , self.param_groups):
                kwargs = self.param_groups[strategy] | {'strategy':strategy , 'indent':self.indent + 1 , 'vb_level':self.vb_level + 2 , 'resume_path':self.resume_path}
                builder = PortfolioBuilder(self.category , alpha , bench , lag , **kwargs).setup()
                self.builders.append(builder)
        return self

    def builders_resume(self):
        if self.resume_path is None:
            return
        with self.logger.timer('resume'):
            for builder in self.builders:
                builder.load_portfolio(start = self.start , end = self.end)
        return self

    def save_portfolios(self):
        if self.resume_path is None:
            return
        with self.logger.timer('export' , enter_vb=2):
            for builder in self.builders:
                builder.save_portfolio(append = True)
        return self
    
    @property
    def category_title(self):
        return category_title(self.category)
    
    @cached_property
    def port_name_nchar(self):
        return np.max([len(builder.full_name) for builder in self.builders])

    def build(self):
        self.builders_info()
        RISK_MODEL.load_models(self.relevant_dates)
        
        self.builders_setup()
        self.builders_resume()

        t0 = datetime.now()
 
        self.logger.stdout('build start...' , vb = 3)
        iter_date_builder = self.iter_date_builder()
        for opt_count , (date , builder) in enumerate(iter_date_builder):
            builder.build(date)
            if (opt_count + 1) % 100 == 0 or opt_count == len(iter_date_builder) - 1: 
                self.print_build_info(date , opt_count , builder)

        secs = (datetime.now() - t0).total_seconds()
        self.logger.stdout(f'build finished! Cost {Base.Elapsed(secs)}, {(secs/max(opt_count,1)/1000):.1f} ms per building')
        self.save_portfolios()
        return self

    def iter_date_builder(self):
        return [(date , builder) for date in self.relevant_dates for builder in self.builders if builder.alpha.has(date)]

    def print_build_info(self , date : int , opt_count : int , builder : PortfolioBuilder):
        time_cost = {k:float(np.round(v*1000,2)) for k,v in builder.creations[-1].timecost.items()}
        time_cost_str = ', '.join([f'{k}: {v:.1f}' for k,v in time_cost.items()])
        msg = (
            f'Building of {opt_count:4d}th [{builder.portfolio.name:{self.port_name_nchar}s}]'
            f' Finished at {date} , time costs (ms) {time_cost_str}')
        self.logger.stdout(msg , idt = 1 , vb = 3)
        return self
    
    def accounting(self):
        with self.logger.timer('accounting' , enter_vb=1):
            for builder in self.builders:
                with self.logger.timer(f'{builder.portfolio.name}.accounting' , idt = 1 , vb = 1 , enter_vb=2):
                    builder.accounting(self.start , self.end , **self.acc_kwargs)
        self.accounted = True
        return self
    
    def total_account(self):
        # assert self.builders , 'No builders to account!'
        if not self.accounted:
            self.accounting()
        df = PortfolioAccount.Total(*[builder.account for builder in self.builders])
        return df
