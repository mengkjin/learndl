"""
Factor performance calculator for StockFactor
"""

from __future__ import annotations
import pandas as pd

from typing import Any , Literal , TypeAlias

from src.proj import Const , Base
from src.proj.bases import TestType
from src.res.portfolio import Benchmark
from src.res.factor.core import StockFactor
from src.res.factor.core.plot.factor import Plotter
from src.res.factor.core.stats import factor as Stat

from .test_basics import BaseFactorAnalyticCalculator , BaseFactorAnalyticTest

test_type = TestType.FACTOR
plotter = Plotter(test_type.title())

__all__ = [
    'FactorPerfCalc', 'FrontFace', 'Coverage', 'IC_Curve', 'IC_Decay', 'IC_Indus', 'IC_Year',
    'IC_Benchmark', 'IC_Monotony', 'PnL_Curve', 'Style_Corr', 'Style_Corr_Distrib', 'Group_Return',
    'Group_Percentile', 'Group_Curve', 'Group_Decay', 'Group_IR_Decay', 'Group_Year', 'Distrib_Curve',
    'Distrib_Qtile', 'FactorPerfTest', 'BenchAny', 'Direction', 'test_type', 'plotter',
]

BenchAny : TypeAlias = Benchmark | Any
Direction : TypeAlias = Literal[1,0,-1]

class FactorPerfCalc(BaseFactorAnalyticCalculator):
    TEST_TYPE = test_type
    DEFAULT_BENCHMARKS : list[BenchAny] | BenchAny = [None]
    COMPULSORY_BENCHMARKS : Any = None
        
    def calc(self , factor : StockFactor, benchmarks : Base.alias.MultipleBenchmark = None):
        with self.calc_manager():
            func = self.calculator()
            frames = []
            for bm in self.use_benchmarks(benchmarks):
                df = func(factor , bm , **self.params)
                if df.empty:
                    continue
                frames.append(df.assign(benchmark = bm.name))
            if not frames:
                self.calc_rslt = pd.DataFrame()
                return self
            rslt = pd.concat(frames)
            self.calc_rslt = rslt.assign(benchmark = Benchmark.as_category(rslt['benchmark'])).set_index(['factor_name', 'benchmark']).sort_index()
        return self
    
    def use_benchmarks(self , benchmarks : Base.alias.MultipleBenchmark = None):
        if self.COMPULSORY_BENCHMARKS is None:
            benchmarks = Benchmark.to_benchmarks([benchmarks if benchmarks is not None else self.DEFAULT_BENCHMARKS])
        else:
            benchmarks = Benchmark.to_benchmarks(self.COMPULSORY_BENCHMARKS)
        return benchmarks
    
class FrontFace(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(
        self , nday : int = 10 , lag : int = 2 , ic_type : Base.lit.ICType = 'spearman' ,
        ret_type : Base.lit.ReturnType = 'close' , **kwargs
    ) -> None:
        super().__init__(params = {'nday' : nday , 'lag' : lag , 'ic_type' : ic_type , 'ret_type' : ret_type} , **kwargs)
    def calculator(self): return Stat.calc_frontface
    def plotter(self): return plotter.plot_frontface

class Coverage(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_coverage
    def plotter(self): return plotter.plot_coverage

class IC_Curve(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(
        self , nday : int = 10 , lag : int = 2 , ma_windows : Base.intNums = [10,20] ,
        ic_type  : Base.lit.ICType = 'spearman' , ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {
            'nday' : nday , 'lag' : lag , 'ma_windows' : ma_windows , 
            'ic_type' : ic_type , 'ret_type' : ret_type
        }
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_curve
    def plotter(self): return plotter.plot_ic_curve

class IC_Decay(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag_init : int = 2 , lag_num : int = 5 ,
                 ic_type : Base.lit.ICType = 'spearman' , 
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {
            'nday' : nday , 'lag_init' : lag_init , 'lag_num' : lag_num , 
            'ic_type' : ic_type , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_decay
    def plotter(self): return plotter.plot_ic_decay

class IC_Indus(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , nday : int = 10 , lag : int = 2 , 
                 ic_type  : Base.lit.ICType = 'spearman' ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'ic_type' : ic_type , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_indus
    def plotter(self): return plotter.plot_ic_indus

class IC_Year(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'ic_type' : ic_type , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_year
    def plotter(self): return plotter.plot_ic_year

class IC_Benchmark(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'ic_type' : ic_type , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_benchmark
    def plotter(self): return plotter.plot_ic_benchmark

class IC_Monotony(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , nday : int = 10 , lag_init : int = 2 , 
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag_init' : lag_init , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_ic_monotony
    def plotter(self): return plotter.plot_ic_monotony

class PnL_Curve(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
                 ret_type : Base.lit.ReturnType = 'close' , direction : Direction = 0 , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'group_num' : group_num , 'ret_type' : ret_type ,
                  'direction' : direction}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_pnl_curve
    def plotter(self): return plotter.plot_pnl_curve

class Style_Corr(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_style_corr
    def plotter(self): return plotter.plot_style_corr

class Style_Corr_Distrib(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , **kwargs) -> None:
        super().__init__(params = {} , **kwargs)
    def calculator(self): return Stat.calc_style_corr
    def plotter(self): return plotter.plot_style_corr_distrib

class Group_Return(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , group_num : int = 20 ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'group_num' : group_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_return
    def plotter(self): return plotter.plot_group_return

class Group_Percentile(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , group_num : int = 20 ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'group_num' : group_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_percentile
    def plotter(self): return plotter.plot_group_percentile

class Group_Curve(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'group_num' : group_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_curve
    def plotter(self): return plotter.plot_group_curve

class Group_Decay(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag_init : int = 2 , group_num : int = 10 ,
                 lag_num : int = 5 , ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag_init' : lag_init , 'group_num' : group_num , 
                  'lag_num' : lag_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_decay
    def plotter(self): return plotter.plot_group_decay

class Group_IR_Decay(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag_init : int = 2 , group_num : int = 10 ,
                 lag_num : int = 5 , ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag_init' : lag_init , 'group_num' : group_num , 
                  'lag_num' : lag_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_decay
    def plotter(self): return plotter.plot_group_ir_decay

class Group_Year(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = Benchmark.TESTS
    def __init__(self , nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
                 ret_type : Base.lit.ReturnType = 'close' , **kwargs) -> None:
        params = {'nday' : nday , 'lag' : lag , 'group_num' : group_num , 'ret_type' : ret_type}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_group_year
    def plotter(self): return plotter.plot_group_year

class Distrib_Curve(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , sampling_date_num : int = 12 , hist_bins : int = 50 , **kwargs) -> None:
        params = {'sampling_date_num' : sampling_date_num , 'hist_bins' : hist_bins}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_distrib_curve
    def plotter(self): return plotter.plot_distrib_curve

class Distrib_Qtile(FactorPerfCalc):
    COMPULSORY_BENCHMARKS = 'market'
    def __init__(self , scaling : bool = True , **kwargs) -> None:
        params = {'scaling' : scaling}
        super().__init__(params = params , **kwargs)
    def calculator(self): return Stat.calc_distrib_qtile
    def plotter(self): return plotter.plot_distrib_qtile

class FactorPerfTest(BaseFactorAnalyticTest):
    """
    Factor Performance Calculator Manager
    Parameters:
        which : Base.alias.NamesType | ALL
            Which tasks to run. Can be any of the following:
            'frontface' : Factor Front Face
            'coverage' : Factor Coverage
            'ic_curve' : IC Cumulative Curve
            'ic_decay' : IC Decay
            'ic_indus' : IC Industry
            'ic_year' : IC Year Stats
            'ic_benchmark' : IC Benchmark
            'ic_mono' : IC Monotony
            'pnl_curve' : PnL Cumulative Curve
            'style_corr' : Factor Style Correlation
            'group_return' : Group Excess Return
            'group_percentile' : Group Realized Return Percentile
            'grp_curve' : Group Return Cumulative Curve
            'grp_decay_ir' : Group Return Decay
            'grp_year' : Group Return Yearly Top
            'distr_curve' : Distribution Curve
        deprecated : 
            'grp_decay_ret' : Group Return Decay
            'distr_qtile' : Distribution Quantile
    """
    TEST_TYPE = test_type
    TASK_LIST : list[type[FactorPerfCalc]] = [
        FrontFace ,
        Coverage ,
        IC_Curve , 
        # IC_Decay ,
        IC_Indus ,
        IC_Year ,
        IC_Benchmark ,
        IC_Monotony ,
        Group_Return ,
        Group_Percentile ,
        # PnL_Curve ,
        Style_Corr ,
        # Style_Corr_Distrib ,
        # Group_Curve ,
        # Group_Decay ,
        # Group_IR_Decay ,
        # Group_Year ,
        # Distrib_Curve ,
        # Distrib_Qtile ,
    ]

    @classmethod
    def required_group_stats(cls) -> list[dict[str, Any]]:
        """Derive resume requirements from the same calculators and benchmarks."""
        from src.res.factor.core.classes.stock_factor import FactorStats
        required = []
        for task_type in cls.TASK_LIST:
            if task_type not in (IC_Monotony, Group_Return, Group_Percentile):
                continue
            task = task_type()
            params = task.params
            for benchmark in task.use_benchmarks():
                # StockFactor.within keeps the unfiltered prediction factor for market.
                subset_name = benchmark.name if benchmark else None
                required.append(FactorStats.group_perf_params(
                    subset_name, nday=params['nday'],
                    lag=params['lag_init'] if task_type is IC_Monotony else params['lag'],
                    group_num=params.get('group_num', 100),
                    excess=task_type is not Group_Percentile,
                    ret_type=params['ret_type'], as_rank=task_type is Group_Percentile))
        return required

    def calc(self , factor : StockFactor , benchmarks: list[BenchAny] | BenchAny = None , **kwargs):
        factor = factor.filter_dates_between(self.start , self.end)
        if Const.Model.resume_factor_perf:
            factor.cache_factor_stats.load(
                self.factor_stats_resume_path,
                refresh_legacy_returns_on=factor.data_date if 'style_corr' in self.tasks else None,
                through=self.kwargs.get('retrained_after'))
        super().calc(factor , benchmarks , **kwargs)
        factor.cache_factor_stats.save(self.factor_stats_resume_path)
        return self