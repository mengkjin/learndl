"""Default trading report tasks, loaded when portfolio analysis is requested."""
from __future__ import annotations

from src.res.portfolio.analytics.top import Drawdown, FrontFace, Perf_Curve, Perf_Excess, Perf_Year, TopCalc

__all__ = ['TASK_LIST']

TASK_LIST: list[type[TopCalc]] = [FrontFace, Perf_Curve, Perf_Excess, Drawdown, Perf_Year]
