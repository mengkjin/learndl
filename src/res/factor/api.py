"""
Factor related API for the project
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.proj import Base
from src.res.factor.util import StockFactor
from src.res.factor.risk import TuShareCNE5_Calculator
from src.res.factor.analytic import (
    FactorPerfTest , OptimFMPTest , BaseFactorAnalyticTest , TopFMPTest)
from src.res.factor.calculator import (
    StockFactorHierarchy , StockFactorUpdater , MarketFactorUpdater , 
    AffiliateFactorUpdater , PoolingFactorUpdater , FactorStatsUpdater
)
from src.res.factor.calculator.updater import BaseFactorUpdater

__all__ = [
    'RiskModelUpdater' , 'FactorUpdaterAPI' , 'FactorTestAPI' , 'StockFactorHierarchy'
]

class RiskModelUpdater(Base.SelectiveUpdateSupport):
    SELECTION_PREFIX = 'risk'
    SELECTION_KEY = 'risk.cne5'

    @classmethod
    def selection_tree(cls) -> Base.UpdateMenuNode:
        return Base.UpdateMenuNode(
            label = 'Risk' ,
            help = 'Risk model updaters' ,
            children = [
                Base.UpdateMenuNode(
                    label = 'TuShareCNE5' ,
                    key = cls.SELECTION_KEY ,
                    help = 'Tushare CNE5 exposure / risk model' ,
                ) ,
            ] ,
        )

    @classmethod
    def selective_update(
        cls ,
        selection : Sequence[str] ,
        * ,
        force : bool = False ,
        start : int | None = None ,
        end : int | None = None ,
        **kwargs : Any ,
    ) -> Base.UpdateFlag:
        if cls.SELECTION_KEY not in selection:
            return Base.UpdateFlag.SKIPPED
        force , start , end = Base.resolve_force_range(force , start , end)
        if force:
            assert start is not None and end is not None
            return TuShareCNE5_Calculator.recalculate(start , end)
        return TuShareCNE5_Calculator.update()

    @classmethod
    def update(cls) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        flags += TuShareCNE5_Calculator.update()
        return flags

    @classmethod
    def rollback(cls , rollback_date : int) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        flags += TuShareCNE5_Calculator.rollback(rollback_date)
        return flags

class FactorUpdaterAPI:
    Stock = StockFactorUpdater()
    Market = MarketFactorUpdater()
    Affiliate = AffiliateFactorUpdater()
    Pooling = PoolingFactorUpdater()
    Stats = FactorStatsUpdater()

    @classmethod
    def updaters(cls) -> list[BaseFactorUpdater]:
        return [cls.Market , cls.Stock , cls.Affiliate , cls.Pooling , cls.Stats]

    @classmethod
    def update(cls , **kwargs) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        for updater in cls.updaters():
            flags += updater.update(**kwargs)
        flags += cls.export()
        return flags

    @classmethod
    def rollback(cls , rollback_date : int , **kwargs) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        for updater in cls.updaters():
            flags += updater.rollback(rollback_date , **kwargs)
        flags += cls.export()   
        return flags

    @classmethod
    def recalculate(cls , **kwargs) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        for updater in cls.updaters():
            flags += updater.recalculate(**kwargs)
        flags += cls.export()
        return flags

    @classmethod
    def fix(cls , factors : Base.alias.NamesType , **kwargs) -> Base.UpdateFlagList:
        flags = Base.UpdateFlagList()
        for updater in cls.updaters():
            flags += updater.fix(factors , **kwargs)
        flags += cls.export()
        return flags

    @classmethod
    def export(cls):
        return StockFactorHierarchy.export_factor_table()

class FactorTestAPI:
    Hierarchy = StockFactorHierarchy

    @classmethod
    def get_test_class(cls , test_type : Base.TestType):
        """
        get the test class for the given test type , test type
        """
        return BaseFactorAnalyticTest.get_test_class(test_type)

    @classmethod
    def FastAnalyze(cls , factor_name : str , start : int | None = 20170101 , end : int | None = None , step : int = 10 , lag = 2):
        calc = cls.Hierarchy.get_factor(factor_name)
        factor = calc.Factor(calc.FactorDates(start,end,step))
        factor.fast_analyze()
        return factor

    @classmethod
    def FullAnalyze(cls , factor_name : str , start : int | None = 20170101 , end : int | None = None , step : int = 1 , lag = 2):
        calc = cls.Hierarchy.get_factor(factor_name)
        factor = calc.Factor(calc.FactorDates(start,end,step))
        factor.full_analyze()
        return factor
        
    @classmethod
    def run_test(
        cls , test_type : Base.TestType | str , 
        factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' ,
        test_path : Base.strPath | None = None , 
        resume : bool = False , save_resumable : bool = False , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , start : int = -1 , end : int = 99991231 ,
        write_down = False , display_figs = False , plot = True , **kwargs
    ):
        test_type = Base.TestType(test_type)
        testor = cls.create(
            test_type , test_path , resume , save_resumable , start , end , 
            indent = indent , vb_level = vb_level , **kwargs
        )
        testor.proceed(factor , benchmarks, plot=plot)
        if not isinstance(testor, FactorPerfTest) and save_resumable and not resume and testor.resume_path is not None:
            # Keep old snapshots out of the calculation. Persist the finished
            # holdings and accounts for the next incremental test.
            for builder in testor.portfolio_group.builders:
                builder.resume_path = testor.resume_path
                builder.save_portfolio(append=False)
                builder.account.save(builder.resume_path_account, async_save=False)
        if write_down:   
            testor.write_down()
        if display_figs: 
            testor.display_figs()
        return testor

    @classmethod
    def create(
        cls , test_type : Base.TestType ,
        test_path : Base.strPath | None = None , 
        resume : bool = False , save_resumable : bool = False ,
        start : int = -1 , end : int = 99991231 , **kwargs
    ):
        testor_type = cls.get_test_class(test_type)
        testor = testor_type.create(test_path , resume , save_resumable , start , end , **kwargs)
        return testor

    @classmethod
    def last_portfolio_date(
        cls , test_path : Base.strPath , 
        test_types : Base.IterableLike[Base.TestType]):
        last_portfolio_dates = []
        for test_type in Base.TestType.ensure_list(test_types):
            last_portfolio_date = cls.get_test_class(test_type).last_portfolio_date(test_path)
            last_portfolio_dates.append(last_portfolio_date)
        return min(last_portfolio_dates) if len(last_portfolio_dates) else 19000101

    @classmethod
    def factor_stats_saved_dates(cls , test_path : Base.strPath):
        return cls.get_test_class(Base.TestType.FACTOR).factor_stats_saved_dates(test_path)

    @classmethod
    def FactorPerf(
        cls , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' ,
        test_path : Base.strPath | None = None , resume : bool = False , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , start : int = -1 , end : int = 99991231 ,
        write_down = False , display_figs = False , save_resumable : bool = False , **kwargs
    ):
        pm = cls.run_test('factor' , factor , benchmarks , test_path , resume , save_resumable , 
                          indent , vb_level , start , end , write_down , display_figs , **kwargs)
        assert isinstance(pm , FactorPerfTest) , 'FactorPerfTest is expected!'
        return pm
    
    @classmethod
    def FmpOptim(
        cls , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' , 
        test_path : Base.strPath | None = None , resume : bool = False , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , start : int = -1 , end : int = 99991231 ,
        write_down = False , display_figs = False , save_resumable : bool = False , **kwargs
    ):
        pm = cls.run_test('optim' , factor , benchmarks , test_path , resume , save_resumable , 
                          indent , vb_level , start , end , write_down , display_figs , **kwargs)
        assert isinstance(pm , OptimFMPTest) , 'OptimFMPTest is expected!'
        return pm


    @classmethod
    def FmpTop(
        cls , factor : StockFactor , benchmarks : Base.alias.MultipleBenchmark = 'defaults' , 
        test_path : Base.strPath | None = None , resume : bool = False , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , start : int = -1 , end : int = 99991231 ,
        write_down = False , display_figs = False , save_resumable : bool = False , **kwargs
    ):
        pm = cls.run_test('top' , factor , benchmarks , test_path , resume , save_resumable , 
                          indent , vb_level , start , end , write_down , display_figs , **kwargs)
        assert isinstance(pm , TopFMPTest) , 'TopFMPTest is expected!'
        return pm
