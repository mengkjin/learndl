"""Stock factors derived from point-in-time mutual fund holdings."""
from __future__ import annotations

from src.res.factor.calculator import HoldingFactor
from src.res.factor.calculator.factor_families import FactorFamily, register_factor_family

from ._holding_inputs import holding_inputs, shared_holding_inputs

__all__ = [
    'holding_act_weight', 'holding_median', 'holding_mv', 'holding_num',
    'holding_mv_ratio', 'holding_rel_weight', 'holding_rel_median',
    'holding_top_median', 'holding_top_mv', 'holding_top_num',
    'holding_top_addnum', 'holding_top_addmv',
]

register_factor_family(FactorFamily('holding', tuple(__all__), prepare=shared_holding_inputs))


class holding_act_weight(HoldingFactor):
    init_date = 20110101
    description = '基金持股市值占比-市场市值占比'

    def calc_factor(self, date: int):
        inputs = holding_inputs(date)
        return (inputs.full.fund_weight - inputs.market_weight).dropna()


class holding_median(HoldingFactor):
    init_date = 20110101
    description = '基金内个股权重中位数'

    def calc_factor(self, date: int):
        return holding_inputs(date).full.median_weight / 100


class holding_mv(HoldingFactor):
    init_date = 20110101
    description = '持有个股市值'

    def calc_factor(self, date: int):
        return holding_inputs(date).full.market_value / 10**8


class holding_num(HoldingFactor):
    init_date = 20110101
    description = '持有个股基金数量'

    def calc_factor(self, date: int):
        return holding_inputs(date).full.fund_count


class holding_mv_ratio(HoldingFactor):
    init_date = 20110101
    description = '持有个股股数占股本比例'

    def calc_factor(self, date: int):
        return holding_inputs(date).full.float_ratio


class holding_rel_weight(HoldingFactor):
    init_date = 20110101
    description = '基金持股市值占比/市场市值占比'

    def calc_factor(self, date: int):
        inputs = holding_inputs(date)
        return (inputs.full.fund_weight / inputs.market_weight).dropna()


class holding_rel_median(HoldingFactor):
    init_date = 20110101
    description = '基金内个股主动权重中位数'

    def calc_factor(self, date: int):
        return holding_inputs(date).relative_median()


class holding_top_median(HoldingFactor):
    init_date = 20110101
    description = '重仓股基金个股权重中位数'

    def calc_factor(self, date: int):
        return holding_inputs(date).top.median_weight / 100


class holding_top_mv(HoldingFactor):
    init_date = 20110101
    description = '重仓股持有个股市值'

    def calc_factor(self, date: int):
        return holding_inputs(date).top.market_value / 10**8


class holding_top_num(HoldingFactor):
    init_date = 20110101
    description = '重仓股持有个股基金数量'

    def calc_factor(self, date: int):
        return holding_inputs(date).top.fund_count


class holding_top_addnum(HoldingFactor):
    init_date = 20110101
    description = '重仓股持有个股基金数量增量'

    def calc_factor(self, date: int):
        inputs = holding_inputs(date)
        return inputs.top.fund_count - inputs.previous_top.fund_count


class holding_top_addmv(HoldingFactor):
    init_date = 20110101
    description = '重仓股持有个股市值增量'

    def calc_factor(self, date: int):
        inputs = holding_inputs(date)
        return (inputs.top.market_value - inputs.previous_top.market_value) / 10**8
