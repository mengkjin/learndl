"""Calculate and plot optim portfolio account results."""
from __future__ import annotations

import pandas as pd

from src.proj.bases import TestType
from . import optim_pf as Stat
from .calculator import AnalyticCalculator
from .plot.optim_pf import Plotter

test_type = TestType.OPTIM
plotter = Plotter(test_type.title())

__all__ = [
    'OptimCalc',
    'FrontFace',
    'Perf_Curve',
    'Drawdown',
    'Excess_Drawdown',
    'Perf_Year',
    'Perf_Month',
    'Perf_Lag',
    'Exp_Style',
    'Exp_Indus',
    'Attrib_Source',
    'Attrib_Style',
    'test_type',
    'plotter',
    'TASK_LIST',
]

class OptimCalc(AnalyticCalculator):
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


TASK_LIST: list[type[OptimCalc]] = [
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
