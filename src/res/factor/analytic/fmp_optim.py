"""
Optimized portfolio calculator for Factor Model Portfolio
"""

from __future__ import annotations
import pandas as pd

from typing import Literal , Any , TypeAlias

from src.proj import Base
from src.proj.bases import TestType
from src.res.portfolio import Benchmark
from src.res.factor.core import StockFactor
from src.res.factor.fmp import PortfolioGroupBuilder
from src.res.factor.core.plot.optim_pf import Plotter
from src.res.factor.core.stats import optim_pf as Stat

from .test_basics import BaseFactorAnalyticCalculator , BaseFactorAnalyticTest

test_type = TestType.OPTIM
plotter = Plotter(test_type.title())

__all__ = [
    'OptimCalc', 'FrontFace', 'Perf_Curve', 'Drawdown', 'Excess_Drawdown', 'Perf_Year', 'Perf_Month',
    'Perf_Lag', 'Exp_Style', 'Exp_Indus', 'Attrib_Source', 'Attrib_Style', 'OptimFMPTest', 'BenchAny',
    'OptimConfigType', 'test_type', 'plotter',
]

BenchAny : TypeAlias = Benchmark | Any
OptimConfigType : TypeAlias = str | Literal['default', 'custome'] | None

class OptimCalc(BaseFactorAnalyticCalculator):
    TEST_TYPE = test_type
    DEFAULT_BENCHMARKS = 'defaults'

    def calc(self , account_df : pd.DataFrame):
        with self.calc_manager(): 
            self.calc_rslt : pd.DataFrame = self.calculator()(account_df)
        return self
    
class FrontFace(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_frontface
    def plotter(self): return plotter.plot_frontface

class Perf_Curve(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_curve
    def plotter(self): return plotter.plot_perf_curve

class Drawdown(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_drawdown
    def plotter(self): return plotter.plot_perf_drawdown

class Excess_Drawdown(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_excess_drawdown
    def plotter(self): return plotter.plot_perf_excess_drawdown

class Perf_Lag(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_lag
    def plotter(self): return plotter.plot_perf_lag

class Perf_Year(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_year
    def plotter(self): return plotter.plot_perf_year

class Perf_Month(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_month
    def plotter(self): return plotter.plot_perf_month
class Exp_Style(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_exp_style
    def plotter(self): return plotter.plot_exp_style

class Exp_Indus(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_exp_indus
    def plotter(self): return plotter.plot_exp_indus

class Attrib_Source(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_attrib_source
    def plotter(self): return plotter.plot_attrib_source

class Attrib_Style(OptimCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_attrib_style
    def plotter(self): return plotter.plot_attrib_style

class OptimFMPTest(BaseFactorAnalyticTest):
    """
    Factor Model PortfolioPerformance Calculator Manager
    Parameters:
        Which tasks to run. Can be any of the following:
        'prefix' : Prefix
        'perf_curve' : Performance Curve
        'perf_drawdown' : Performance Drawdown
        'perf_year' : Performance Yearly Stats
        'perf_month' : Performance Monthly Stats
        'perf_lag' : Performance Lag Curve
        'exp_style' : Style Exposure
        'exp_indus' : Industry Deviation
        'attrib_source' : Attribution Source
        'attrib_style' : Attribution Style
    """
    TEST_TYPE = TestType.OPTIM
    TASK_LIST : list[type[OptimCalc]] = [
        FrontFace , 
        Perf_Curve ,
        Drawdown , 
        Excess_Drawdown , 
        Perf_Year ,
        Perf_Month ,
        Perf_Lag ,
        Exp_Style ,
        Exp_Indus ,
        Attrib_Source ,
        Attrib_Style ,
    ]

    def optim(self , factor: StockFactor , benchmarks: list[BenchAny] | BenchAny = 'defaults' , 
              add_lag = 1 , optim_config = None):
        alpha_models = factor.alpha_models()
        benchmarks = Benchmark.to_benchmarks(benchmarks)
        self.update_kwargs(add_lag = add_lag , optim_config = optim_config)
        self.portfolio_group = PortfolioGroupBuilder(
            'optim' , alpha_models , benchmarks , resume = self.resume , 
            resume_path = self.resume_path , caller = self , 
            start = self.start , end = self.end , **self.kwargs)
        self.total_account = self.portfolio_group.build().total_account()

    def calc(
        self , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' ,
        add_lag = 1 , optim_config : OptimConfigType = None , 
        **kwargs
    ):
        self.optim(factor , benchmarks , add_lag = add_lag ,optim_config = optim_config)
        if self.total_account.empty:
            self.logger.error(f'No accounts created for {self.test_name}!')
        else:
            super().calc(self.total_account , **kwargs)
        return self
    
    def update_kwargs(self , add_lag = 1 , **kwargs):
        self.kwargs.update({
            'add_lag': 1 if any([task in self.tasks for task in ['perf_lag']]) else add_lag ,
            'analytic':any([task in self.tasks for task in ['exp_style' , 'exp_indus']]) ,
            'attribution':any([task in self.tasks for task in ['attrib_source' , 'attrib_style']])})
        self.kwargs.update(kwargs)
        return self
