"""
CNE5 risk model calculator
"""

from __future__ import annotations
from collections.abc import Callable
import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Any , Literal , TypeAlias

from src.proj import CALENDAR , DB , Const , Base , Dates
from src.proj.util.catcher import WarningCatcher
from src.data import DATAVENDOR
from src.data.loader.financial_data import financial_conflict_context
from src.shared.numeric.transform import (time_weight , descriptor , apply_ols , lm_resid , ewma_cov , ewma_sd)

__all__ = [
    'TuShareCNE5_Calculator', 'ModelJobType', 'DateDfs', 'DateSeriesDict',
    'parse_ts_input', 'parse_cov_output', 'parse_sd_output',
]

ModelJobType : TypeAlias = Literal['exposure' , 'risk']

def parse_ts_input(
    ts : pd.DataFrame ,
    value_cols = ['value'] ,
    date_cols = ['date' , 'end_date'] ,
    feat_cols = ['secid' , 'factor_name']
) -> tuple[np.ndarray , np.ndarray]:
    """parse dataframe input of time series to numpy array and feature names"""
    ts_cols = np.array([*ts.index.names , *ts.columns]).astype(str)
    value_cols = np.intersect1d(value_cols , ts_cols)
    date_cols  = np.intersect1d(date_cols  , ts_cols)
    feat_cols  = np.intersect1d(feat_cols  , ts_cols)
    assert len(value_cols) == 1 and len(date_cols) == 1 and len(feat_cols) == 1 , (value_cols , date_cols , feat_cols)
    ts = ts.pivot_table(value_cols[0] , date_cols[0] , feat_cols[0])
    return ts.to_numpy() , ts.columns.to_numpy()

def parse_cov_output(cov : np.ndarray , feat : np.ndarray) -> pd.DataFrame:
    """parse covariance matrix output to dataframe"""
    return pd.DataFrame(cov , index=pd.Index(feat, name='factor_name') , columns=feat).reset_index()

def parse_sd_output(sd : np.ndarray , feat : np.ndarray , feat_name = 'sd') -> pd.DataFrame:
    """parse standard deviation output to dataframe"""
    return pd.DataFrame(sd , index=feat , columns=pd.Index([feat_name]))

class DateDfs:
    """date-indexed dataframe cache"""
    def __init__(self , max_len = 50) -> None:
        self.max_len = max_len
        self.D : dict[int , pd.DataFrame] = {}

    def trim(self , date : int | None = None) -> None:
        """trim cache to keep the latest max_len entries"""
        if date and date in self.D:
            self.D.pop(date)
        if len(self.D) >= self.max_len:
            self.D.pop(list(self.D.keys())[0])

    def add(self , v , date : int) -> None:
        """add a new dataframe to cache"""
        self.trim(date)
        self.D[date] = v

    def get(self , date : int) -> pd.DataFrame | None:
        """get a dataframe from cache"""
        if date in self.D:
            return self.D[date]
        else:
            return None

class DateSeriesDict:
    """date-indexed multi-series dictionary cache"""
    def __init__(self , max_len = 50) -> None:
        self.max_len = max_len
        self.D : dict[int , dict[str , pd.Series]] = {}

    def trim(self , date : int | None = None) -> None:
        """trim cache to keep the latest max_len entries"""
        if len(self.D) >= self.max_len:
            self.D.pop(list(self.D.keys())[0])
        if date not in self.D and date is not None:
            self.D[date] = {}

    def add(self , v , date : int ,  name : str) -> None:
        """add a new series to cache"""
        self.trim(date)
        self.D[date][name] = v

    def get(self , date : int , name : str) -> pd.Series | None:
        """get a series from cache"""
        if date in self.D and name in self.D[date]:
            return self.D[date][name]
        else:
            return None

class TuShareCNE5_Calculator(Base.BasicUpdater):
    """calculator for CNE5 risk model"""
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE, Base.UpdateType.ROLLBACK, Base.UpdateType.RECALC)
    START_DATE = 20050101
    RISK_WINDOW = 504

    def __init__(
        self, *, indent: int = 0, vb_level: Base.lit.VerbosityLevel = 1, strict_history: bool = False, **kwargs,
    ) -> None:
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.strict_history = strict_history

        self.estuniv = DateDfs(50)
        self.ind_grp = DateDfs(50)
        self.ind_exp = DateDfs(50)
        self.style   = DateSeriesDict(50)
        self.exposure = DateDfs(50)

        self.coef = DateDfs(756)
        self.resid = DateDfs(756)

        self.common_risk   = DateDfs(50)
        self.specific_risk = DateDfs(50)

        for key in ['exp' , 'coef' , 'res' , 'cov' , 'spec']:
            DB.path('models' , f'tushare_cne5_{key}' , 20241231).parent.parent.mkdir(parents=True , exist_ok=True)

    def descriptor(self , v , date : int , name : str , fillna : Any = 0) -> pd.Series:
        """calculate descriptor of a given series"""
        assert isinstance(v , pd.Series) , v
        univ = self.get_estuniv(date)
        indus = self.ind_grp.get(date)
        if indus is None or indus.empty:
            self.calc_indus(date)
            indus = self.ind_grp.get(date)
        v = descriptor(v.reindex(univ.index) , univ['weight'] , fillna , indus)
        v.name = name
        self.style.add(v , date , name)
        return v

    def get_exposure(self , date : int , read = False) -> pd.DataFrame:
        """get exposure of a given date"""
        df = self.exposure.get(date)
        if (df is None or df.empty) and read:
            df = DB.load('models' , 'tushare_cne5_exp' , date)
            if df.empty and self.strict_history:
                raise ValueError(f'Missing historical CNE5 exposure at {date}')
            if 'secid' in df.columns:
                df = df.set_index('secid')
        if df is None or df.empty:
            df = pd.concat([self.get_estuniv(date).loc[:,['estuniv','weight','market']] ,
                            self.get_industry(date) ,
                            *[self.get_style(date , name) for name in Const.Factor.RISK.style]] , axis=1)
        df = df.loc[:,['estuniv' , 'weight'] + Const.Factor.RISK.common]
        self.exposure.add(df , date)
        return df

    def get_estuniv(self , date : int) -> pd.DataFrame:
        """get estuniv of a given date"""
        df = self.estuniv.get(date)
        if df is None or df.empty:
            df = self.calc_estuniv(date)
        return df

    def get_industry(self , date : int) -> pd.DataFrame:
        """get industry of a given date"""
        df = self.ind_exp.get(date)
        if df is None or df.empty:
            df = self.calc_indus(date)
        return df

    def get_style(self , date : int , name : str) -> pd.Series:
        """get style of a given date"""
        assert name in Const.Factor.RISK.style , name
        df = self.style.get(date , name)
        if df is None or df.empty:
            with financial_conflict_context(f'cne5_{name}', factor_day=int(date)):
                df = getattr(self , f'calc_{name}')(date)
        df = df.fillna(0)
        return df

    def get_coef(self , date : int , read = False) -> pd.DataFrame:
        """get coef of a given date"""
        coef = self.coef.get(date)
        if (coef is None or coef.empty) and read:
            coef = DB.load('models' , 'tushare_cne5_coef' , date)
            if coef.empty and self.strict_history:
                raise ValueError(f'Missing historical CNE5 coefficients at {date}')
            if coef is not None and not coef.empty:
                if 'factor_name' in coef.index.names:
                    coef = coef.reset_index(['factor_name'] , drop = False)
                if 'factor_name' not in coef.columns:
                    coef[f'factor_name'] = Const.Factor.RISK.common
                    if not self.strict_history:
                        DB.save(coef , 'models' , 'tushare_cne5_coef' , date)
                self.coef.add(coef , date)
        if coef is None or coef.empty:
            coef , resid = self.calc_model(date)
        return coef

    def _stored_residual(self, date: int) -> pd.DataFrame:
        """Prefer this calculation's residuals, then the bound historical partition."""
        resid = self.resid.get(date)
        if resid is None:
            resid = DB.load('models', 'tushare_cne5_res', date)
            if 'secid' in resid.columns:
                resid = resid.set_index('secid')
            if not resid.index.is_unique or resid.index.hasnans:
                raise ValueError(f'Invalid CNE5 residual keys at {date}')
            if not resid.empty:
                self.resid.add(resid, date)
        if resid.empty and self.strict_history:
            raise ValueError(f'Missing historical CNE5 residuals at {date}')
        return resid

    def get_resid(self , date : int , read = False) -> pd.DataFrame:
        """get resid of a given date"""
        resid = self._stored_residual(date) if read else self.resid.get(date)
        if resid is None or resid.empty:
            _, resid = self.calc_model(date)
        return resid

    def calc_estuniv(self , date : int) -> pd.DataFrame:
        """calculate estuniv of a given date"""
        list_days = int(Const.Factor.RISK.list_days)
        redempt_tmv_pct = 0.8

        dates = CALENDAR.trailing(date , 63 , 'td')

        new_desc = DATAVENDOR.INFO.get_desc(date)
        # Duplicate secids in desc break Series boolean alignment (index product).
        if new_desc.index.has_duplicates:
            new_desc = new_desc[~new_desc.index.duplicated(keep = 'last')]

        st_secid = DATAVENDOR.INFO.get_data_exclusions(date)['secid'].to_numpy()
        new_list_dt = DATAVENDOR.INFO.get_list_dt(date , list_days)['list_dt']
        if new_list_dt.index.has_duplicates:
            new_list_dt = new_list_dt[~new_list_dt.index.duplicated(keep = 'last')]
        new_list_dt = new_list_dt.reindex(new_desc.index)

        # DB.load already maps physical IDs to the current security ID. Reject
        # ambiguous same-session valuations before the rolling last observation.
        observations = pd.concat([
            DATAVENDOR.TRADE.get_val(d, ['secid', 'circ_mv', 'total_mv']) for d in dates
        ]).reset_index()
        if observations.duplicated(['secid', 'date']).any():
            raise ValueError(f'Duplicate CNE5 valuations in window ending at {date}')
        val = observations.sort_values('date').groupby('secid')[['circ_mv', 'total_mv']].last().reindex(new_desc.index)

        # Trading status was positive at least once in the trailing quarter.
        status : pd.Series | Any = pd.concat([DATAVENDOR.TRADE.get_trd(d , ['secid','status']) for d in dates]).\
            groupby('secid')['status'].sum()
        rule0 = status.reindex(new_desc.index).fillna(0) > 0

        # list date 1 year earlier and not delisted or total mv in the top 20%
        rule1 = ((new_desc['delist_dt'] > date) & (new_list_dt <= date).fillna(False)) | \
            (val['total_mv'].rank(pct = True , na_option = 'bottom') >= redempt_tmv_pct)
        # not st (Series, not ndarray — keeps index alignment under &)
        rule2 = pd.Series(~new_desc.index.isin(st_secid) , index = new_desc.index)
        # total_mv not nan / positive
        rule3 = val['total_mv'].fillna(0) > 0

        new_desc = new_desc.copy()
        new_desc['estuniv'] = (rule0 & rule1 & rule2 & rule3).astype(int)
        new_desc['weight'] = val['circ_mv'].fillna(0) / 1e8
        new_desc['market'] = 1.0
        self.estuniv.add(new_desc , date)
        return new_desc

    def calc_indus(self , date : int) -> pd.DataFrame:
        """calculate industry of a given date"""
        univ = self.get_estuniv(date)
        df = DATAVENDOR.INFO.get_indus(date)
        industries = Const.Factor.RISK.indus
        if not df.index.is_unique or not df['indus'].isin(industries).all():
            raise ValueError(f'Invalid CNE5 industry membership at {date}')
        self.ind_grp.add(df, date)
        df = pd.get_dummies(df['indus'], dtype=float).reindex(
            index=univ.index, columns=industries, fill_value=0.,
        ).rename_axis(columns=None)
        self.ind_exp.add(df , date)

        return df

    def calc_style(self , date : int) -> None:
        """calculate style of a given date"""
        for style_name in Const.Factor.RISK.style:
            self.get_style(date, style_name)

    def calc_size(self , date : int) -> pd.Series:
        """calculate size of a given date"""
        v = np.log(DATAVENDOR.TRADE.get_val(date).set_index('secid')['total_mv'] / 10**8)
        return self.descriptor(v , date , 'size' , 'min')

    def calc_beta(self , date : int) -> pd.Series:
        """calculate beta of a given date"""
        n_window = 252
        half_life = 63
        min_finite_ratio = 0.25

        dates = CALENDAR.trailing(date , n_window , 'td')

        stk_ret = DATAVENDOR.TRADE.get_returns(dates[0], dates[-1], mask=False).reindex(dates)
        mkt_ret = DATAVENDOR.TRADE.get_market_return(dates[0], dates[-1]).reindex(dates)

        wgt = time_weight(n_window , half_life)

        b = apply_ols(mkt_ret.values.flatten() , stk_ret.values , wgt)[1]
        b[np.isfinite(stk_ret).sum() < n_window * min_finite_ratio] = np.nan
        v = pd.Series(b , index = stk_ret.columns)

        return self.descriptor(v , date , 'beta' , 0)

    def calc_momentum(self , date : int) -> pd.Series:
        """calculate momentum of a given date"""
        dates = CALENDAR.trailing(date , 525 , 'td')[:504]
        wgt_df = pd.DataFrame({'date':dates , 'weight':time_weight(504,126)})

        df = pd.concat([DATAVENDOR.TRADE.get_trd(d , ['secid','pctchange']) for d in dates]).merge(wgt_df , on = 'date')
        df['lnret'] = np.log(1 + df['pctchange'] / 100) * df['weight']
        v = df.groupby('secid')['lnret'].sum()

        return self.descriptor(v , date , 'momentum' , 0)

    def calc_residual_volatility(self , date : int) -> pd.Series:
        """calculate residual volatility of a given date"""
        # 0.74 * dastd + 0.16 * cmra + 0.10 * hsigma
        # orthogonalize over size and beta
        # dsastd : annualized daily standard deviation of 252 trade_days with half_life 42
        # cmra : cumulative log range , (zmax - zmin) over the last 12 months
        # hsigma : annualized daily standard deviation of daily residual return (same parameters as beta calculation)

        dates = CALENDAR.trailing(date , 253 , 'td')[:-1]
        wgt = time_weight(252 , 42)

        df_trd = pd.concat([DATAVENDOR.TRADE.get_trd(d,['secid','pctchange']) for d in dates])
        df_trd = df_trd.pivot_table('pctchange','date','secid').reindex(dates) / 100
        dsastd = self.descriptor((df_trd * wgt.reshape(-1,1)).std() , date , 'dsastd' , 'median')

        df_cum = (df_trd.fillna(0) + 1).cumprod()
        cmra = self.descriptor(df_cum.max() - df_cum.min() , date , 'cmra' , 'median')

        wgt = time_weight(252 , 63)

        # The first exposure and its seed have no prior model returns.
        # Never read a pre-start residual or reuse the process-wide RISK cache.
        history: dict[int, pd.Series] = {}
        for day in dates[dates >= self.START_DATE]:
            residual = self._stored_residual(int(day))
            if not residual.empty:
                history[int(day)] = residual['resid']
        if len(history) >= 63:
            df_res = pd.DataFrame(history).T.reindex(dates)
            hsigma = self.descriptor((df_res * wgt.reshape(-1,1)).std() , date , 'hsigma' , 'median')
        else:
            hsigma = 0

        resvol = (0.74 * dsastd +  0.16 * cmra + 0.10 * hsigma).rename('resvol')

        x = pd.concat([self.get_style(date , 'size') , self.get_style(date , 'beta')] , axis=1)
        model = np.linalg.lstsq(x , resvol.reindex(x.index).fillna(resvol.median()) , rcond=None)
        v = (resvol - x @ model[0])

        return self.descriptor(v , date , 'residual_volatility' , 'median')

    def calc_non_linear_size(self , date : int) -> pd.Series:
        """calculate non-linear size of a given date"""
        size = self.get_style(date , 'size')
        v = lm_resid(size ** 3 , size , np.sqrt(self.get_estuniv(date)['weight']))
        return self.descriptor(v , date , 'non_linear_size' , 'min')

    def calc_book_to_price(self , date : int) -> pd.Series:
        """calculate book to price of a given date"""
        v = (1 / DATAVENDOR.TRADE.get_val(date).reset_index().set_index('secid')['pb']).fillna(0)
        return self.descriptor(v , date , 'book_to_price' , 'median')

    def calc_liquidity(self , date : int) -> pd.Series:
        """calculate liquidity of a given date"""

        cols = ['secid','turnover_rate']
        stom = pd.concat([DATAVENDOR.TRADE.get_val(d , cols) for d in CALENDAR.trailing(date , 21 , 'td')]).\
            groupby('secid')['turnover_rate'].sum()
        stom = self.descriptor(stom.fillna(0) , date , 'stom' , 'min')

        stoq = pd.concat([DATAVENDOR.TRADE.get_val(d , cols) for d in CALENDAR.trailing(date , 63 , 'td')]).\
            groupby('secid')['turnover_rate'].sum()
        stoq = self.descriptor(stoq.fillna(0) , date , 'stoq' , 'min')

        stoa = pd.concat([DATAVENDOR.TRADE.get_val(d , cols) for d in CALENDAR.trailing(date ,252 , 'td')]).\
            groupby('secid')['turnover_rate'].sum()
        stoa = self.descriptor(stoa.fillna(0) , date , 'stoa' , 'min')

        v = 0.35 * stom + 0.35 * stoq + 0.3 * stoa

        return self.descriptor(v , date , 'liquidity' , 'median')

    def calc_earnings_yield(self , date : int) -> pd.Series:
        """calculate earnings yield of a given date"""
        cp = DATAVENDOR.TRADE.get_trd(date , ['secid' , 'close']).set_index('secid')['close']
        cetop = DATAVENDOR.INDI.ttm_latest('ocfps' , date) / cp
        cetop = self.descriptor(cetop.fillna(0) , date , 'cetop' , 'median')

        etop  = 1 / DATAVENDOR.TRADE.get_val(date , ['secid' , 'pe']).set_index('secid')['pe']
        etop = self.descriptor(etop.fillna(0) , date , 'etop' , 'median')

        v = 0.21 * cetop + 0.79 * etop

        return self.descriptor(v , date , 'earnings_yield' , 'median')

    def calc_growth(self , date : int) -> pd.Series:
        """calculate growth of a given date"""

        val = 'diluted2_eps'
        df = DATAVENDOR.INDI.acc(val , date , 5 , pivot = False , year_only=True)
        df = df.assign(idx = df.groupby('secid').cumcount()).pivot_table(val , 'idx' , 'secid')
        df = pd.DataFrame({'secid':df.columns,'value':apply_ols(df.index.to_numpy(),df.values)[1],'na':np.isnan(df.values).sum(axis=0)})
        egro = df.query('na <= 1').set_index('secid')['value']
        egro = self.descriptor(egro.fillna(0) , date , 'egro' , 'median')

        val = 'revenue_ps'
        df = DATAVENDOR.INDI.acc(val , date , 5 , pivot = False , year_only=True)
        df = df.assign(idx = df.groupby('secid').cumcount()).pivot_table(val , 'idx' , 'secid')
        df = pd.DataFrame({'secid':df.columns,'value':apply_ols(df.index.to_numpy(),df.values)[1],'na':np.isnan(df.values).sum(axis=0)})
        sgro = df.query('na <= 1').set_index('secid')['value']
        sgro = self.descriptor(sgro.fillna(0) , date , 'sgro' , 'median')

        v = 0.53 * egro + 0.47 * sgro
        return self.descriptor(v , date , 'growth' , 'median')

    def calc_leverage(self , date : int) -> pd.Series:
        """calculate leverage of a given date"""

        cp = DATAVENDOR.TRADE.get_trd(date , ['secid' , 'close']).set_index('secid')['close']
        long_debt_share = DATAVENDOR.INDI.acc_latest('longdeb_to_debt', date) / 100
        debt_to_equity = DATAVENDOR.INDI.acc_latest('debt_to_eqt', date)
        long_debt_to_equity = (long_debt_share * debt_to_equity).mask(debt_to_equity.eq(0), 0.)
        mlev = long_debt_to_equity * DATAVENDOR.INDI.acc_latest('bps', date) / cp
        mlev = self.descriptor(mlev , date , 'mlev' , 'median')

        dtoa = DATAVENDOR.INDI.acc_latest('debt_to_assets' , date)
        dtoa = self.descriptor(dtoa , date , 'dtoa' , 'median')

        blev = DATAVENDOR.INDI.acc_latest('assets_to_eqt' , date)
        blev = self.descriptor(blev , date , 'blev' , 'median')

        v = 0.38 * mlev + 0.35 * dtoa + 0.27 * blev

        return self.descriptor(v , date , 'leverage' , 'median')

    @staticmethod
    def regression_sample(frame: pd.DataFrame, traded: pd.Series) -> pd.Index:
        """Only positive-weight traded names with a known industry enter WLS."""
        industry = frame[Const.Factor.RISK.indus]
        assigned = industry.sum(axis=1)
        if (not frame.index.is_unique or frame.index.hasnans or not frame.index.equals(traded.index)
                or not frame.estuniv.isin([0, 1]).all()
                or not industry.isin([0., 1.]).to_numpy().all() or assigned.gt(1).any()
                or not np.isfinite(frame.weight).all() or frame.weight.lt(0).any()):
            raise ValueError('Invalid CNE5 regression inputs')
        return frame.index[frame.estuniv.eq(1) & traded & assigned.eq(1) & frame.weight.gt(0)]

    def calc_model(
        self, date: int, *,
        audit_sample: Callable[[pd.DataFrame, pd.Series, pd.Index], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Estimate CNE5 factor returns and stock residual returns for ``date``.

        ``estuniv`` is used **only** as the WLS estimation sample for factor
        returns. Within that universe WLS requires a known industry,
        positive weight and positive trading volume.

        Residual returns are applied to **every** name with previous-day
        exposure.  Names with no trade row / zero volume use ``ret=0``
        (flat price) so residual is still ``-X @ f``.
        """
        exp_date = CALENDAR.td(date , -1).as_int()
        # Bootstrap the first regression from source inputs, without publishing
        # a seed or reading a stale partition outside the replay interval.
        exp_all = self.get_exposure(exp_date, read=exp_date >= self.START_DATE)
        if 'secid' in exp_all.columns:
            exp_all = exp_all.set_index('secid')

        trd = DATAVENDOR.TRADE.get_trd(date , ['secid' , 'pctchange' , 'volume']).set_index('secid')
        ret_obs = (trd['pctchange'] / 100.0).rename('ret')
        # Positive volume ⇒ observed trade; missing row or volume<=0 ⇒ flat return.
        has_volume = trd['volume'].reindex(exp_all.index).fillna(0) > 0
        ret_all = ret_obs.reindex(exp_all.index).where(has_volume, 0.0)
        if not np.isfinite(ret_all).all():
            raise ValueError(f'Non-finite traded CNE5 return at {date}')

        est_idx = self.regression_sample(exp_all, has_volume)
        if est_idx.empty:
            raise ValueError(f'Empty CNE5 regression sample at {date}')
        if audit_sample is not None:
            audit_sample(exp_all, has_volume, est_idx)
        exp_est = exp_all.loc[est_idx]
        ret_est = ret_all.loc[est_idx]

        wgt : Any = exp_est['weight'].copy()
        mkt_est = exp_est['market'].rename('market')
        rsk_est = exp_est.drop(columns = ['estuniv' , 'weight' , 'market'])

        mask : pd.Series | Any = rsk_est.notna().any(axis = 1)
        wgt.loc[~mask] = 0
        rsk_est.loc[~mask , :] = 0
        rsk_fill = rsk_est.mean()
        rsk_est = rsk_est.fillna(rsk_fill)

        mkt_model = sm.WLS(ret_est.to_frame() , mkt_est , weights = wgt).fit()
        rsk_model = sm.WLS(mkt_model.resid , rsk_est , weights = wgt).fit()

        coef : pd.DataFrame = pd.concat([
            pd.concat([getattr(mkt_model , 'params' , pd.Series()) , getattr(rsk_model , 'params' , pd.Series())]) ,
            pd.concat([getattr(mkt_model , 'tvalues' , pd.Series()) , getattr(rsk_model , 'tvalues' , pd.Series())])] , axis = 1)
        coef.index.name = 'factor_name'
        coef = coef.rename(columns = {0: 'coef' , 1: 'tvalue'}).reset_index(drop = False)

        # Residuals for the full exposure universe (incl. zero-volume / halted).
        mkt_all = exp_all['market'].rename('market')
        rsk_all = exp_all.drop(columns = ['estuniv' , 'weight' , 'market']).fillna(rsk_fill)
        mkt_hat = mkt_all * float(mkt_model.params['market'])
        rsk_hat = rsk_all.mul(rsk_model.params.reindex(rsk_all.columns).fillna(0) , axis = 1).sum(axis = 1)
        resid = (ret_all - mkt_hat - rsk_hat).rename('resid').to_frame()

        self.coef.add(coef , date)
        self.resid.add(resid , date)
        return coef , resid

    def calc_common_risk(self , date : int) -> pd.DataFrame:
        """calculate common risk of a given date"""
        assert date >= self.START_DATE , (date , self.START_DATE)
        dates = CALENDAR.trailing(date , self.RISK_WINDOW , 'td')
        dates = dates[dates >= self.START_DATE]
        if dates.size < (504 // 4):
            factors = self.get_coef(date,True)['factor_name'].to_numpy()
            return pd.DataFrame(None , index=pd.Index(factors, name='factor_name') , columns=factors).reset_index()

        coefs = pd.concat([self.get_coef(d,True).assign(date = d) for d in dates])
        coefs = coefs.rename(columns={'coef':'value'})
        ts , feat = parse_ts_input(coefs)
        with WarningCatcher(['invalid value encountered in divide'] , highlight_varibles = {'coefs':coefs}):
            corr = ewma_cov(ts , 504 , 180 , 0.33 , True)
            sd   = ewma_sd(ts , 504 , 90)
        cov  = parse_cov_output(sd[:,None].dot(sd[None]) * corr , feat)
        self.common_risk.add(cov , date)
        return cov

    def calc_specific_risk(self , date : int) -> pd.DataFrame:
        """calculate specific risk of a given date"""
        assert date >= self.START_DATE , (date , self.START_DATE)
        dates = CALENDAR.trailing(date , self.RISK_WINDOW , 'td')
        dates = dates[dates >= self.START_DATE]
        if dates.size < (504 // 4):
            secids = self.get_resid(date,True).index.to_numpy()
            sd = pd.DataFrame(None , index=secids , columns=pd.Index(['spec_risk'])).reset_index().rename(columns={'index':'secid'})
            return sd

        resids = pd.concat([self.get_resid(d,True).assign(date = d) for d in dates]).reset_index().\
            rename(columns={'resid':'value'})
        ts , feat = parse_ts_input(resids)
        sd = parse_sd_output(ewma_sd(ts , 504 , 90) , feat , 'spec_risk')
        sd = sd.reset_index().rename(columns={'index':'secid'})
        self.specific_risk.add(sd , date)
        return sd

    @classmethod
    def updatable_dates(cls , job : ModelJobType) -> Dates:
        """get updatable dates of a given job of 'exposure' or 'risk'"""
        end = np.min([DB.max_date('trade' , 'day'), DB.max_date('trade' , 'day_val')])
        dates = Dates(cls.START_DATE , end).diff(cls.updated_dates(job))
        return dates

    @classmethod
    def updated_dates(cls , job : ModelJobType) -> Dates:
        """get updated dates of a given job of 'exposure' or 'risk'"""
        all_updated : Dates | Any = None
        if job == 'exposure':
            check_list = ['tushare_cne5_exp','tushare_cne5_coef','tushare_cne5_res']
        elif job == 'risk':
            check_list = ['tushare_cne5_cov','tushare_cne5_spec']
        else:
            raise KeyError(job)

        for x in check_list:
            updated = DB.dates('models' , x)
            all_updated = updated if all_updated is None else all_updated.intersect(updated)
        return all_updated

    def calculate_outputs(self, date: int, job: ModelJobType) -> dict[str, pd.DataFrame]:
        """Calculate the tables for one CNE5 job before publication."""
        if job == 'exposure':
            return {'tushare_cne5_exp': self.get_exposure(date),
                    'tushare_cne5_coef': self.get_coef(date),
                    'tushare_cne5_res': self.get_resid(date)}
        if job == 'risk':
            return {'tushare_cne5_cov': self.calc_common_risk(date),
                    'tushare_cne5_spec': self.calc_specific_risk(date)}
        raise KeyError(job)

    def update_date(self, date: int, job: ModelJobType) -> Base.UpdateFlag:
        """Publish the outputs of one CNE5 job."""
        assert DATAVENDOR.CALENDAR.is_trade_date(date), f'{date} is not a trade_date'
        for key, frame in self.calculate_outputs(date, job).items():
            DB.save(frame, 'models', key, date, indent=2, vb_level=3)
        if job == 'exposure':
            DB.path('models', 'tushare_cne5_cov', date).unlink(missing_ok=True)
            DB.path('models', 'tushare_cne5_spec', date).unlink(missing_ok=True)

        self.logger.success(f'Update tushare_cne5.{job} at {date}', idt=1, vb=1)
        return Base.UpdateFlag.SUCCESS

    @classmethod
    def parse_update_input(
        cls , update_type : Base.UpdateType , rollback_date : int | None = None ,
        start : int | None = None , end : int | None = None , **kwargs
    ) -> dict[str , Any]:
        if update_type == Base.UpdateType.UPDATE:
            dates = cls.updatable_dates('exposure')
        elif update_type == Base.UpdateType.ROLLBACK:
            assert rollback_date is not None , 'rollback_date is required for rollback'
            rb_start = CALENDAR.td(rollback_date , 1)
            rb_end = np.min([DB.max_date('trade' , 'day'), DB.max_date('trade' , 'day_val')])
            dates = CALENDAR.range(rb_start , rb_end , 'td')
        elif update_type == Base.UpdateType.RECALC:
            assert start is not None and end is not None , 'start and end are required for recalculate'
            recalc_start , recalc_end = CALENDAR.update_schedule(max(start , cls.START_DATE) , end)
            dates = CALENDAR.range(recalc_start , recalc_end , 'td')
        else:
            raise ValueError(f'Invalid update type: {update_type}')

        return {'exposure_dates' : dates}

    @classmethod
    def proceed_update(cls , exposure_dates : Base.intDates , **kwargs) -> Base.UpdateFlag:
        """proceed the update"""
        updater = cls()
        flags = Base.UpdateFlagList()
        for date in Dates(exposure_dates):
            flags += updater.update_date(date , 'exposure')
        for date in updater.updatable_dates('risk'):
            flags += updater.update_date(date , 'risk')
        return flags.summarize()
