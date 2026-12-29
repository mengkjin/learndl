"""Common calculations and plotting for analytic tasks."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeAlias
import warnings

from matplotlib.figure import Figure
import pandas as pd

from src.proj import Base
from src.proj.bases import TestType
from src.res.portfolio import Benchmark

__all__ = ['AnalyticCalculator', 'BenchAny', 'CalcWarningsManager']

BenchAny: TypeAlias = Benchmark | Any


class CalcWarningsManager(Base.BoundLogger):
    def __init__(self , *args , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.timer = self.logger.timer(*args , **kwargs)
    def __enter__(self):
        self.timer.__enter__()
        warnings.filterwarnings('ignore', message='Degrees of freedom <= 0 for slice', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='divide by zero encountered in divide', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='invalid value encountered in multiply', category=RuntimeWarning)
    def __exit__(self , *args):
        warnings.resetwarnings()
        self.timer.__exit__(*args)

class AnalyticCalculator(ABC, Base.BoundLogger):
    """
    Common calculator and plotting contract for analysis tasks.
    """
    TEST_TYPE : TestType
    DEFAULT_BENCHMARKS : list[BenchAny] | BenchAny = [None]

    def __init__(self , params : dict[str, Any] | None = None , **kwargs) -> None:
        super().__init__(**kwargs)
        self.params : dict[str,Any] = params or {}
        self.kwargs = kwargs
    def __repr__(self):
        return f'{self.__class__.__name__} of task {self.TEST_TYPE}(params={self.params})'
    @classmethod
    def task_name(cls):
        return cls.__name__.lower().removeprefix(f'{cls.TEST_TYPE}_')

    @classmethod
    def match_name(cls , name : str):
        return name.lower() in [cls.__name__.lower() , cls.task_name()]

    def calc_manager(self):
        return CalcWarningsManager(f'{self.__class__.__name__} calc' , indent = self.indent , vb_level = self.vb_level)

    @abstractmethod
    def calculator(self) -> Callable[...,pd.DataFrame]:
        """Define calculator"""
    @abstractmethod
    def plotter(self) -> Callable:
        """Define plotter"""
    @abstractmethod
    def calc(self , *args , **kwargs):
        self.calc_rslt = self.calculator()(*args , **kwargs)
        return self
    def plot(self , show = False):
        with self.logger.timer('plot'):
            if self.calc_rslt.empty:
                self.figs = {}
                return self
            try:
                figs = self.plotter()(self.calc_rslt , show = show , title_prefix = self.title_prefix)
                self.figs = {'all':figs} if isinstance(figs , Figure) else figs
            except Exception as e:
                self.logger.error(f"Error when plotting {self.__class__.__name__}: {e}")
                self.logger.print_exc(e)
                self.figs = {}
        return self
    @property
    def title_prefix(self) -> str:
        if title_prefix := self.kwargs.get('title_prefix' , None):
            return f'{title_prefix} {self.TEST_TYPE.title()}'
        return self.TEST_TYPE.title()
