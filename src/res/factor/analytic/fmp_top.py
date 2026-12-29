"""
Top calculator for Factor Model Portfolio
"""

from __future__ import annotations

from src.proj import Base
from src.res.portfolio import Benchmark
from src.res.factor.core import StockFactor
from src.res.factor.fmp import PortfolioGroupBuilder
from src.res.portfolio.analytics.top import (
    TASK_LIST as _TASK_LIST,
    TopCalc,
    FrontFace,
    Perf_Curve,
    Perf_Excess,
    Drawdown,
    Excess_Drawdown,
    Perf_Year,
    Perf_Month,
    Exp_Style,
    Exp_Indus,
    Attrib_Source,
    Attrib_Style,
    test_type,
    plotter,
)
from .test_basics import BaseFactorAnalyticTest

__all__ = [
    'TopCalc', 'FrontFace', 'Perf_Curve', 'Perf_Excess', 'Drawdown', 'Excess_Drawdown', 'Perf_Year',
    'TopFMPTest', 'Perf_Month', 'Exp_Style', 'Exp_Indus', 'Attrib_Source', 'Attrib_Style', 'test_type',
    'plotter',
]

class TopFMPTest(BaseFactorAnalyticTest):
    """
    Factor Model PortfolioPerformance Calculator Manager
    Parameters:
        Which tasks to run. Can be any of the following:
        'prefix' : Prefix
        'perf_curve' : Performance Curve
        'perf_drawdown' : Performance Drawdown
        'perf_year' : Performance Yearly Stats
        'perf_month' : Performance Monthly Stats
        'exp_style' : Style Exposure
        'exp_indus' : Industry Deviation
        'attrib_source' : Attribution Source
        'attrib_style' : Attribution Style
    """
    TEST_TYPE = test_type
    TASK_LIST: list[type[TopCalc]] = _TASK_LIST

    def generate(self , factor: StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' , 
                 n_bests = [20,30,50,100]):
        alpha_models = factor.alpha_models()
        benchmarks = Benchmark.to_benchmarks(benchmarks)
        self.update_kwargs(n_bests = n_bests)
        self.portfolio_group = PortfolioGroupBuilder(
            'top' , alpha_models , benchmarks , resume = self.resume , resume_path = self.resume_path , 
            caller = self , start = self.start , end = self.end , **self.kwargs)
        self.total_account = self.portfolio_group.build().total_account()

    def calc(self , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' ,
             n_bests = [20,30,50,100] , **kwargs):
        self.generate(factor , benchmarks , n_bests = n_bests)
        if self.total_account.empty:
            self.logger.error(f'No accounts created for {self.test_name}!')
        else:
            super().calc(self.total_account , **kwargs)
        return self
    
    def update_kwargs(self , n_bests = [20,30,50,100] , **kwargs):
        self.kwargs.update({
            'add_lag': 0 ,# 1 if any([task in self.tasks for task in ['perf_lag']]) else 0 ,
            'analytic':any([task in self.tasks for task in ['exp_style' , 'exp_indus']]) ,
            'attribution':any([task in self.tasks for task in ['attrib_source' , 'attrib_style']]) ,
        })
        self.kwargs['param_groups'] = {f'Top{n:3d}':{'n_best':n} for n in n_bests}
        self.kwargs.update(kwargs)
        return self