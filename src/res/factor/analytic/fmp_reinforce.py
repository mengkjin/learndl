"""
Reinforce calculator for Factor Model Portfolio
"""
from __future__ import annotations
import pandas as pd

from src.proj import Base
from src.proj.bases import TestType
from src.res.factor.core.classes.stock_factor import StockFactor
from src.res.factor.core.classes.alpha_source import AlphaComponent
from src.res.portfolio.construction import PortfolioGroupBuilder
from src.res.portfolio.analytics.plot.top_pf import Plotter
from src.res.portfolio.analytics import top_pf as Stat

from src.res.portfolio.analytics.calculator import AnalyticCalculator
from .test_basics import BaseFactorAnalyticTest

test_type = TestType.REINFORCE
plotter = Plotter(test_type.title())

__all__ = [
    'ReinforceCalc', 'FrontFace', 'Perf_Curve', 'Perf_Excess', 'Drawdown', 'Excess_Drawdown',
    'Perf_Year', 'ReinforceFMPTest', 'test_type', 'plotter',
]

class ReinforceCalc(AnalyticCalculator):
    TEST_TYPE = test_type
    DEFAULT_BENCHMARKS = 'defaults'

    def calc(self , account_df : pd.DataFrame):
        with self.calc_manager(): 
            self.calc_rslt : pd.DataFrame = self.calculator()(account_df)
        return self
    
class FrontFace(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_frontface
    def plotter(self): return plotter.plot_frontface

class Perf_Curve(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_curve
    def plotter(self): return plotter.plot_perf_curve

class Perf_Excess(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_excess
    def plotter(self): return plotter.plot_perf_excess

class Perf_Year(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_year
    def plotter(self): return plotter.plot_perf_year

class Drawdown(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_drawdown
    def plotter(self): return plotter.plot_perf_drawdown

class Excess_Drawdown(ReinforceCalc):
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_perf_excess_drawdown
    def plotter(self): return plotter.plot_perf_excess_drawdown

class ReinforceFMPTest(BaseFactorAnalyticTest):
    """
    Factor Model PortfolioPerformance Calculator Manager
    Parameters:
        Which tasks to run. Can be any of the following:
        'front_face' : Front Face
        'perf_curve' : Performance Curve
        'perf_excess' : Performance Excess
        'perf_drawdown' : Performance Drawdown
        'perf_year' : Performance Yearly Stats
    """
    TEST_TYPE = test_type
    TASK_LIST : list[type[ReinforceCalc]] = [
        FrontFace , 
        Perf_Curve ,
        Perf_Excess ,
        Drawdown , 
        Perf_Year ,
    ]

    def generate(self , factor: StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults'):
        alpha_models = factor.alpha_models()
        universe_portfolio = self.kwargs.pop('universe_portfolio', None)
        if universe_portfolio is None:
            from src.res.portfolio import Universe
            universe_portfolio = Universe('top-1000').get(factor.date).rename('univ')
        benchmarks = [universe_portfolio]
        self.update_kwargs()
        backend = self.kwargs.pop('generator_backend', 'auto')
        prepared_root = self.kwargs.pop('prepared_market_root', None)
        self.kwargs.setdefault('alpha_source', AlphaComponent)
        self.portfolio_group = PortfolioGroupBuilder(
            'reinforce' , alpha_models , benchmarks , analytic = False , attribution = False , trade_engine = 'yale' , 
            resume = self.resume , resume_path = self.resume_path , caller = self , 
            start = self.start , end = self.end , **self.kwargs)
        from src.res.portfolio.construction.generator_array import run_generator
        self.total_account = run_generator(self.portfolio_group, backend, prepared_root=prepared_root)

    def calc(self , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' , **kwargs):
        self.generate(factor , benchmarks)
        if self.total_account.empty:
            self.logger.error(f'No accounts created for {self.test_name}!')
        else:
            super().calc(self.total_account , **kwargs)
        return self
    
    def update_kwargs(self , **kwargs):
        self.kwargs.setdefault('n_best', 50)
        self.kwargs.update(kwargs)
        return self
