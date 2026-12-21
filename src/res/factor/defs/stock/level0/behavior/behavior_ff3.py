"""
Fama-French 3-Factor Model factors for stock level0
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import polars as pl

from collections import defaultdict
from dataclasses import dataclass , field
from threading import Lock

from src.data import DATAVENDOR
from src.res.factor.calculator import MomentumFactor , CorrelationFactor , VolatilityFactor

from src.shared.numeric.transform import time_weight

__all__ = [
    'ff_mom_1m' , 'ff_mom_2m' , 'ff_mom_3m' , 'ff_mom_6m' , 'ff_mom_12m' , 
    'ff_r2_1m' , 'ff_r2_2m' , 'ff_r2_3m' , 'ff_r2_6m' , 'ff_r2_12m' , 
    'ff_alpha_1m' , 'ff_alpha_2m' , 'ff_alpha_3m' , 'ff_alpha_6m' , 'ff_alpha_12m' , 
    'ff_resvol_1m' , 'ff_resvol_2m' , 'ff_resvol_3m' , 'ff_resvol_6m' , 'ff_resvol_12m' , 
    'ff_resskew_1m' , 'ff_resskew_2m' , 'ff_resskew_3m' , 'ff_resskew_6m' , 'ff_resskew_12m' , 
    'ff_reskurt_1m' , 'ff_reskurt_2m' , 'ff_reskurt_3m' , 'ff_reskurt_6m' , 'ff_reskurt_12m'
]

# Guard creation of per-(n_months, date) locks so two threads never get different
# Lock instances for the same cache key (defaultdict is not thread-safe alone).
FF3_fit_lock_keeper : Lock = Lock()
FF3_fit_locks : dict[tuple[int,int],Lock] = defaultdict(Lock)


def _portfolio_returns(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Compute the market, value and size portfolio returns for the aligned panel."""
    bars = pl.from_pandas(panel[['mv', 'bp', 'mv_add']].reset_index(level='date')).drop_nulls('date')
    cap, book_to_price, weighted_return = pl.col('mv'), pl.col('bp'), pl.col('mv_add')
    bars = bars.with_columns(
        (cap.rank('average').over('date') / cap.count().over('date')).alias('size_rank'),
        (book_to_price.rank('average').over('date') / book_to_price.count().over('date')).alias('value_rank'),
    )
    size, value = pl.col('size_rank'), pl.col('value_rank')
    small, big = size < 0.5, size >= 0.9
    high, low = value >= 2 / 3, value < 1 / 3

    def portfolio_return(members: pl.Expr) -> pl.Expr:
        return weighted_return.filter(members).sum() / cap.filter(members).sum()

    daily = bars.group_by('date').agg(
        (weighted_return.sum() / cap.sum()).alias('mkt'),
        (portfolio_return(high) - portfolio_return(low)).alias('hml'),
        (portfolio_return(small) - portfolio_return(big)).alias('smb'),
        (high | low).any().alias('has_value'),
        (small | big).any().alias('has_size'),
    ).sort('date').to_pandas().set_index('date')
    # The original spread keeps the union of its two legs' dates, including one-sided NaNs.
    return daily[['mkt']], daily.loc[daily['has_value'], 'hml'], daily.loc[daily['has_size'], 'smb']


@dataclass
class FF3_Model:
    stk : pd.DataFrame
    mkt : pd.DataFrame | pd.Series
    hml : pd.DataFrame | pd.Series
    smb : pd.DataFrame | pd.Series
    lock : Lock = field(default_factory=Lock)

    def __post_init__(self):
        ...

    def fit(self):
        ff3_x = self.mkt.merge(self.hml , on = 'date').merge(self.smb , on = 'date')
        ff3_x.columns = ['mkt' , 'hml' , 'smb']
        ff3_x['intercept'] = 1.
        self.ff3_x = ff3_x.loc[:,['intercept' , 'mkt' , 'hml' , 'smb']]

        self.stk = self.stk.reindex(self.ff3_x.index)
        x = self.ff3_x.to_numpy(dtype=float)
        y = self.stk.to_numpy(dtype=float)
        self.coef = np.full((x.shape[1], y.shape[1]), np.nan)
        residual = np.full_like(y, np.nan)
        scores = np.full(y.shape[1], np.nan)
        observations = np.zeros(y.shape[1], dtype=int)
        reasons = []
        for col in range(y.shape[1]):
            valid = np.isfinite(x).all(axis=1) & np.isfinite(y[:, col])
            observations[col] = valid.sum()
            xx, yy = x[valid], y[valid, col]
            if len(yy) < x.shape[1] + 1:
                reasons.append('insufficient_observations')
                continue
            if np.linalg.matrix_rank(xx) != x.shape[1]:
                reasons.append('rank_deficient')
                continue
            denominator = float(yy @ yy)
            if denominator <= 0:
                reasons.append('zero_denominator')
                continue
            coef = np.linalg.lstsq(xx, yy, rcond=None)[0]
            resid = yy - xx @ coef
            self.coef[:, col] = coef
            residual[valid, col] = resid
            scores[col] = 1 - float(resid @ resid) / denominator
            reasons.append('valid')
        self.pred = x @ self.coef
        self.resid = pd.DataFrame(residual, index=self.stk.index, columns=self.stk.columns)
        self.r2 = pd.Series(scores, index=self.stk.columns)
        self.fit_observations = pd.Series(observations, index=self.stk.columns)
        self.fit_reason = pd.Series(reasons, index=self.stk.columns)
        return self

    def resid_mom(self , half_life_ratio = 0.5):
        with self.lock:
            return (self.resid * time_weight(len(self.resid) , int(half_life_ratio * len(self.resid)))[:,None]).sum(min_count=1)

    def alpha(self):
        with self.lock:
            return pd.Series(self.coef[0] , index = self.stk.columns)
    
    def resid_vol(self):
        with self.lock:
            return self.resid.std()
    
    def resid_skew(self):
        with self.lock:
            return self.resid.skew()
    
    def resid_kurt(self):
        with self.lock:
            return self.resid.kurt()
    
class FamaFrench3:
    """
    thread safe Fama-French 3-Factor Model
    """
    _cache_models : dict[tuple[int,int],FF3_Model] = {}
    
    def __init__(self , n_months : int , date : int):
        assert n_months in [1, 2, 3, 6, 12], f'n_months must be in [1, 2, 3, 6, 12] , got {n_months}'
        assert date > 0 , f'date must be greater than 0 , got {date}'
        self.n_months = n_months
        self.date = date
        self.fit()

    def fit(self):
        start , end = DATAVENDOR.CALENDAR.td_start_end(self.date , self.n_months , 'm')

        rets = DATAVENDOR.TRADE.get_returns(start , end , mask = False , pivot = False).rename(columns={'pctchange':'ret'})
        mv   = DATAVENDOR.TRADE.get_mv(start , end , mv_type = 'circ_mv' , pivot = False , prev=True).rename(columns={'circ_mv':'mv'})
        btop = 1 / DATAVENDOR.TRADE.get_val_data(start , end , 'pb' , pivot = False , prev = True).rename(columns={'pb':'bp'})
        rets = rets.merge(mv , on = ['date' , 'secid']).merge(btop , on = ['date' , 'secid'])
        rets['mv_add']= rets['mv'] * rets['ret']
        stk = rets.pivot_table('ret' , 'date' , 'secid')
        mkt, hml, smb = _portfolio_returns(rets)

        self.model = FF3_Model(stk , mkt , hml , smb).fit()
        return self
    
    @classmethod
    def get_ff3_model(cls , n_months : int , date : int) -> FF3_Model:
        key = (n_months, date)
        # Fast path: model is immutable after fit; concurrent reads need no lock.
        if key in cls._cache_models:
            return cls._cache_models[key]
        with FF3_fit_lock_keeper:
            lock = FF3_fit_locks[key]
        with lock:
            # Must re-check inside lock: Factor.Factor / updater run many ff_* factors
            # on the same date in a thread pool; an outer "not in cache" lets every
            # waiter repeat the expensive fit() unless we guard the dict here.
            if key not in cls._cache_models:
                cls._cache_models[key] = FamaFrench3(n_months, date).model
            return cls._cache_models[key]

class ff_mom_1m(MomentumFactor):
    init_date = 20110101
    description = '1个月ff3残差动量'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.resid_mom()
    
class ff_mom_2m(MomentumFactor):
    init_date = 20110101
    description = '2个月ff3残差动量'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.resid_mom()
    
class ff_mom_3m(MomentumFactor):
    init_date = 20110101
    description = '3个月ff3残差动量'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.resid_mom()
    
class ff_mom_6m(MomentumFactor):
    init_date = 20110101
    description = '6个月ff3残差动量'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.resid_mom()
    
class ff_mom_12m(MomentumFactor):
    init_date = 20110101
    description = '12个月ff3残差动量'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.resid_mom()
    
class ff_r2_1m(CorrelationFactor):
    update_step = 1
    init_date = 20110101
    description = '1个月ff3模型R2'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.r2
    
class ff_r2_2m(CorrelationFactor):
    init_date = 20110101
    description = '2个月ff3模型R2'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.r2
    
class ff_r2_3m(CorrelationFactor):
    init_date = 20110101
    description = '3个月ff3模型R2'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.r2
    
class ff_r2_6m(CorrelationFactor):
    init_date = 20110101
    description = '6个月ff3模型R2'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.r2
    
class ff_r2_12m(CorrelationFactor):
    init_date = 20110101
    description = '12个月ff3模型R2'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.r2
    
class ff_alpha_1m(MomentumFactor):
    init_date = 20110101
    description = '1个月ff3模型alpha'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.alpha()
    
class ff_alpha_2m(MomentumFactor):
    init_date = 20110101
    description = '2个月ff3模型alpha'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.alpha()
    
class ff_alpha_3m(MomentumFactor):
    init_date = 20110101
    description = '3个月ff3模型alpha'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.alpha()
    
class ff_alpha_6m(MomentumFactor):
    init_date = 20110101
    description = '6个月ff3模型alpha'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.alpha()
    
class ff_alpha_12m(MomentumFactor):
    init_date = 20110101
    description = '12个月ff3模型alpha'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.alpha()
    
class ff_resvol_1m(VolatilityFactor):
    init_date = 20110101
    description = '1个月ff3模型残差波动率'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.resid_vol()
    
class ff_resvol_2m(VolatilityFactor):
    init_date = 20110101
    description = '2个月ff3模型残差波动率'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.resid_vol()
    
class ff_resvol_3m(VolatilityFactor):
    init_date = 20110101
    description = '3个月ff3模型残差波动率'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.resid_vol()
    
class ff_resvol_6m(VolatilityFactor):
    init_date = 20110101
    description = '6个月ff3模型残差波动率'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.resid_vol()
    
class ff_resvol_12m(VolatilityFactor):
    init_date = 20110101
    description = '12个月ff3模型残差波动率'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.resid_vol()

class ff_resskew_1m(VolatilityFactor):
    init_date = 20110101
    description = '1个月ff3模型残差偏度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.resid_skew()

class ff_resskew_2m(VolatilityFactor):
    init_date = 20110101
    description = '2个月ff3模型残差偏度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.resid_skew()
    
class ff_resskew_3m(VolatilityFactor):
    init_date = 20110101
    description = '3个月ff3模型残差偏度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.resid_skew()
    
class ff_resskew_6m(VolatilityFactor):
    init_date = 20110101
    description = '6个月ff3模型残差偏度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.resid_skew()
    
class ff_resskew_12m(VolatilityFactor):
    init_date = 20110101
    description = '12个月ff3模型残差偏度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.resid_skew()
    
class ff_reskurt_1m(VolatilityFactor):
    init_date = 20110101
    description = '1个月ff3模型残差峰度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(1, date)
        return ff3.resid_kurt()
    
class ff_reskurt_2m(VolatilityFactor):
    init_date = 20110101
    description = '2个月ff3模型残差峰度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(2, date)
        return ff3.resid_kurt()
    
class ff_reskurt_3m(VolatilityFactor):
    init_date = 20110101
    description = '3个月ff3模型残差峰度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(3, date)
        return ff3.resid_kurt()
    
class ff_reskurt_6m(VolatilityFactor):
    init_date = 20110101
    description = '6个月ff3模型残差峰度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(6, date)
        return ff3.resid_kurt()
    
class ff_reskurt_12m(VolatilityFactor):
    init_date = 20110101
    description = '12个月ff3模型残差峰度'

    def calc_factor(self , date : int):
        ff3 = FamaFrench3.get_ff3_model(12, date)
        return ff3.resid_kurt()
