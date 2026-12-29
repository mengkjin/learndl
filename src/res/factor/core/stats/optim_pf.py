"""Compatibility import for src.res.portfolio.analytics.optim_pf."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.analytics import optim_pf as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.analytics.optim_pf import (
        calc_frontface,
        calc_perf_curve,
        calc_perf_drawdown,
        calc_perf_excess_drawdown,
        calc_perf_lag,
        calc_perf_period,
        calc_perf_year,
        calc_perf_month,
        calc_exp_style,
        calc_exp_indus,
        calc_attrib_source,
        calc_attrib_style,
        PerfPeriodType,
    )

__all__ = [
    'calc_frontface',
    'calc_perf_curve',
    'calc_perf_drawdown',
    'calc_perf_excess_drawdown',
    'calc_perf_lag',
    'calc_perf_period',
    'calc_perf_year',
    'calc_perf_month',
    'calc_exp_style',
    'calc_exp_indus',
    'calc_attrib_source',
    'calc_attrib_style',
    'PerfPeriodType',
]

sys.modules[__name__] = _implementation
