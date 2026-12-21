"""
Analyst recognition factors for stock level1
"""
from __future__ import annotations
import pandas as pd

from src.shared.numeric.transform import winsorize , standard_normal

from src.res.factor.calculator import CoverageFactor
from src.res.factor.defs.stock.level0.analyst.coverage import (
    cov_inst_3m , cov_inst_12m , cov_report_3m , cov_report_12m
)

__all__ = ['analyst_recognition']

class analyst_recognition(CoverageFactor):
    update_step = 1
    init_date = 20110101
    description = '分析师覆盖4因子复合'
    
    def calc_factor(self, date: int):
        inst_3m = cov_inst_3m.EvalSeries(date)
        inst_12m = cov_inst_12m.EvalSeries(date)
        report_3m = cov_report_3m.EvalSeries(date)
        report_12m = cov_report_12m.EvalSeries(date)
        covs = [inst_3m , inst_12m , report_3m , report_12m]
        v : pd.DataFrame = pd.concat([standard_normal(winsorize(cov)) for cov in covs] , axis = 1).mean(axis = 1)
        return standard_normal(winsorize(v))