"""Run selected factor performance calculators and manage resume data."""
from __future__ import annotations

from typing import Any

from src.proj import Base, Const
from src.res.factor.core.classes.stock_factor import FactorStats, StockFactor
from src.res.factor.core.stats import calculators
from .test_basics import BaseFactorAnalyticTest

__all__ = ['FactorPerfTest']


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
    TEST_TYPE = Base.TestType.FACTOR
    TASK_LIST: list[type[calculators.FactorPerfCalc]] = calculators.TASK_LIST

    @classmethod
    def required_group_stats(cls) -> list[dict[str, Any]]:
        """Derive resume requirements from the same calculators and benchmarks."""
        required = []
        for task_type in cls.TASK_LIST:
            if task_type not in (calculators.IC_Monotony, calculators.Group_Return, calculators.Group_Percentile):
                continue
            task = task_type()
            params = task.params
            for benchmark in task.use_benchmarks():
                # StockFactor.within keeps the unfiltered prediction factor for market.
                subset_name = benchmark.name if benchmark else None
                required.append(FactorStats.group_perf_params(
                    subset_name, nday=params['nday'],
                    lag=params['lag_init'] if task_type is calculators.IC_Monotony else params['lag'],
                    group_num=params.get('group_num', 100),
                    excess=task_type is not calculators.Group_Percentile,
                    ret_type=params['ret_type'], as_rank=task_type is calculators.Group_Percentile))
        return required

    def calc(self , factor : StockFactor , benchmarks: Base.alias.MultipleBenchmark = None , **kwargs):
        factor = factor.filter_dates_between(self.start , self.end)
        if Const.Model.resume_factor_perf:
            factor.cache_factor_stats.load(
                self.factor_stats_resume_path,
                refresh_legacy_returns_on=factor.data_date if 'style_corr' in self.tasks else None,
                through=self.kwargs.get('retrained_after'))
        super().calc(factor , benchmarks , **kwargs)
        factor.cache_factor_stats.save(self.factor_stats_resume_path)
        return self
