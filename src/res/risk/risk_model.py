"""
Risk model class for the project
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING , Any , ClassVar , Literal , TypeAlias

from src.proj import DB , Const , Proj , Dates , Base
from src.data import BlockLoader , FrameLoader , DATAVENDOR

from src.res.core.dated import DatedModel

if TYPE_CHECKING:
    from src.res.portfolio.port import Port

__all__ = [
    'Rmodel', 'PortType', 'RiskAnalyticType', 'FillNanType', 'RiskModel', 'RiskProfile', 'RiskAnalytic',
    'Attribution', 'RISK_MODEL', 'get_unique_date',
]

_style = Const.Factor.RISK.style
_indus = Const.Factor.RISK.indus

PortType : TypeAlias = Literal['portfolio' , 'initial' , 'benchmark' , 'active']
RiskAnalyticType : TypeAlias = Literal['industry' , 'style' , 'risk']
FillNanType : TypeAlias = Literal['max' , 'min'] | float | None

@dataclass
class Rmodel:
    """
    risk model instance for one day
    """
    date : int
    F : pd.DataFrame
    C : pd.DataFrame
    S : pd.DataFrame

    def __post_init__(self):
        comfac = self.common_factors
        self.F.fillna(0 , inplace=True)
        self.C = self.C.loc[comfac , comfac]
        self.S.fillna(self.S.quantile(0.95) , inplace=True)
        self.regressed : int | None = None
        self.next_date = DATAVENDOR.td(self.date , 1)

    def assert_valid(self):
        assert self.F.shape[-1] == self.C.shape[0] == self.S.shape[0] == self.C.shape[1], (self.F.shape , self.C.shape , self.S.shape)
        assert self.S.shape[1] == 1 , self.S.shape

    @property
    def secid(self):
        return self.F.index.values
    @property
    def universe(self):
        return self.F.query('estuniv == 1').index.values
    def ffmv(self , secid : Base.alias.SecidType = None):
        return self.weight(secid) * 1e8
    def weight(self , secid : Base.alias.SecidType = None):
        df = self.F.loc[: , 'weight'] * 1e8
        df = self.loc_secid(df , secid , 0.)
        return df.to_numpy(float).flatten()
    @property
    def common_factors(self):
        return Const.Factor.RISK.common
    def FCS_aligned(self , secid : Base.alias.SecidType = None):
        C = self.C
        F = self.loc_secid(self.F.loc[: , Const.Factor.RISK.common] , secid , 0.)
        S = self.loc_secid(self.S , secid , 'max')
        return F.values.T , C.values , S.values.flatten()
    def industry(self , secid : Base.alias.SecidType = None):
        df = self.F.loc[: , _indus].idxmax(axis=1)
        df = self.loc_secid(df , secid , 0.)
        return df.to_numpy()
    def style(self , secid : Base.alias.SecidType = None , style : Base.alias.NamesType = None):
        if style is None:
            style = _style
        df = self.F.loc[: , style]
        df = self.loc_secid(df , secid , 0.)
        return df
    def is_pos_def(self):
        return np.all(np.linalg.eigvals(self.C.values) > 0)
    def _exposure(self , port : Port):
        rmodel_f = self.loc_secid(self.F.loc[: , self.common_factors] , port.secid)
        return port.weight.dot(rmodel_f)
    def _specific_risk(self , port : Port):
        rmodel_s = self.loc_secid(self.S , port.secid).values.flatten()
        return (port.weight * rmodel_s).dot(port.weight)
    def _analysis(self , port : Port | None = None):
        if not port:
            return RiskProfile()
        common_exp = self._exposure(port)
        variance = common_exp.dot(self.C).dot(common_exp.T) + self._specific_risk(port)
        return RiskProfile(self.common_factors , common_exp , variance)
    def analyze(self , port : Port , bench : Port | None = None , init : Port | None = None):
        """Analyze day end risk profile"""
        rslt = RiskAnalytic(self.date)
        rslt.append('portfolio' , self._analysis(port))
        rslt.append('initial'   , self._analysis(init))
        rslt.append('benchmark' , self._analysis(bench))
        rslt.append('active'    , self._analysis(None if bench is None else port - bench))
        return rslt
    def attribute(self , port : Port , bench : Port | None = None , target_date : int | None = None , other_cost : float = 0.):
        """Attribute the portfolio of the next day (trading day)"""
        rslt = Attribution.create(self , port , bench , target_date=target_date , other_cost = other_cost)
        return rslt
    def regress_fut_ret(self , target_date : int | None = None):
        """regress future day return , most likely daily , but can given any target date"""
        if target_date is None:
            target_date = self.next_date
        futret = DATAVENDOR.get_quote_ret(self.date , target_date)
        if futret is None:
            self.params : pd.DataFrame | None = None
            self.futret : pd.DataFrame | None = None
            self.regressed = None
        else:
            futret = futret.rename(columns={'ret':'tot'})[['tot']].astype(float)
            F = self.F.join(futret).fillna(0)

            model = sm.WLS(F['tot'] , F['market'].fillna(0), weights=F['weight']).fit()   # type: ignore
            market_ret , excess_ret = model.params , model.resid.rename('excess')

            model = sm.WLS(excess_ret , F[_indus + _style], weights=F['weight']).fit()   # type: ignore
            self.params = pd.concat([market_ret , model.params])
            self.futret = futret.loc[:,['tot']].join(excess_ret).join(model.resid.rename('specific'))
            self.regressed = target_date
        return self

    def get_model(self , *args , **kwargs):
        return self

    @staticmethod
    def loc_secid(df : pd.DataFrame | Any , secid : Base.alias.SecidType , fillna : FillNanType = None):
        secid = Base.ensure_secid(secid)
        if secid is None:
            return df
        try:
            new_df = df.loc[secid]
        except KeyError:
            new_df = df.reindex(secid).loc[secid]
        if fillna is not None:
            if fillna == 'max':
                new_df = new_df.fillna(new_df.max())
            elif fillna == 'min':
                new_df = new_df.fillna(new_df.min())
            else:
                new_df = new_df.fillna(new_df)
        return new_df

class RiskModel(DatedModel[Rmodel]):
    """
    risk model instance for multiple days
    """
    # F, C and S can cost several MB per date. Bound the process-wide working set.
    CACHE_DAYS = 32
    _lock = RLock()
    _instance_dict : dict = {}
    _singleton_names = ['cne5']

    def __new__(cls , name : str | Any = 'cne5' , *args , **kwargs):
        if name in cls._instance_dict:
            return cls._instance_dict[name]
        elif name in cls._singleton_names:
            instance = super().__new__(cls , *args , **kwargs)
            cls._instance_dict[name] = instance
            return instance
        else:
            raise ValueError(f'{cls.__name__} does not have {name} as a riskmodel name!')

    def __init__(self , model_name = 'cne5') -> None:
        self.name = model_name
        if not hasattr(self, 'models'):
            super().__init__(model_name)
            self.init_loaders()

    def init_loaders(self):
        for key in ['exp' , 'coef' , 'res' , 'cov' , 'spec']:
            DB.path('models' , f'tushare_cne5_{key}' , 20241231).parent.parent.mkdir(parents=True , exist_ok=True)

        self.F_loader = BlockLoader('models' , 'tushare_cne5_exp')
        self.C_loader = FrameLoader('models' , 'tushare_cne5_cov')
        self.S_loader = BlockLoader('models' , 'tushare_cne5_spec')

    def append(self , model : Rmodel , override = False):
        with self._lock:
            super().append(model, override)
            while len(self.models) > self.CACHE_DAYS:
                del self.models[next(iter(self.models))]
        return self

    def load_models(self, dates: Base.alias.DateType = None, start: int = -1, end: int = -1):
        """Warm at most one cache window. Further dates load on demand."""
        with self._lock:
            selected = self._preload_dates(dates, start, end)
            for date in selected[:self.CACHE_DAYS]:
                if date in self.models:
                    self.models[date] = self.models.pop(date)
                else:
                    self._load(date)
        return self

    def available_dates(self) -> Dates:
        return DB.dates('models' , 'tushare_cne5_exp')
    def get(self , date : int , closest = True) -> Rmodel:
        with self._lock:
            model = super().get(date, closest)
            assert isinstance(model, Rmodel), f'rmodel at {date} does not exist!'
            # Keep recently used dates when multiple portfolios share the cache.
            self.models[model.date] = self.models.pop(model.date)
            return model

    def get_model(self, date: int, closest=True) -> Rmodel:
        return self.get(date, closest)
    def load_day_model(self , date : int):
        with Proj.silence:
            F = self.F_loader.load(date , date)
            C = self.C_loader.load(date , date)
            S = self.S_loader.load(date , date)
        F = F.to_dataframe().assign(market=1.).reset_index(['date'],drop=True).astype(float)
        C = C.drop(columns='date').set_index('factor_name').astype(float)
        S = S.to_dataframe().reset_index(['date'],drop=True).astype(float)
        return Rmodel(date , F , C , S)

    @staticmethod
    def Analytics_to_dfs(analytics : dict[Any , RiskAnalytic | None]) -> dict[str,pd.DataFrame]:
        return RiskAnalytic.to_dfs_multi(analytics)

    @staticmethod
    def Attributions_to_dfs(attributions : dict[Any , Attribution | None]) -> dict[str,pd.DataFrame]:
        return Attribution.to_dfs_multi(attributions)

    @staticmethod
    def Analytics_from_dfs(dfs : dict[str,pd.DataFrame]) -> dict[int,RiskAnalytic]:
        return RiskAnalytic.from_dfs_multi(dfs)

    @staticmethod
    def Attributions_from_dfs(dfs : dict[str,pd.DataFrame]) -> dict[int,Attribution]:
        return Attribution.from_dfs_multi(dfs)

@dataclass
class RiskProfile:
    """
    basic risk profile of a portfolio / benchmark / active , i.e. risk exposure / standard deviation / variance
    """
    factors  : Base.ArrayLike[str] | None = None
    exposure : np.ndarray | None = None
    variance : float | None = None

    variance_measure : ClassVar[list[str]] = ['variance','std_dev']

    def __bool__(self):
        return self.factors is not None
    @property
    def standard_deviation(self):
        return np.sqrt(self.variance) if self.variance is not None else None
    def to_dataframe(self):
        if not self:
            return None
        assert self.factors is not None and self.exposure is not None and self.variance is not None
        df0 = pd.DataFrame({'factor_name':self.factors,'value':self.exposure})
        df1 = pd.DataFrame({'factor_name':self.variance_measure,'value':[self.variance,self.standard_deviation]})
        return pd.concat([df0,df1]).set_index('factor_name')


def get_unique_date(dfs : dict[str,pd.DataFrame] , col : str = 'date') -> int:
    candidates = []
    for df in dfs.values():
        if col in df.columns:
            assert df[col].nunique() == 1 , df[col].unique()
            candidates.append(df[col].iloc[0])
    if not candidates:
        return 0
    if len(candidates) == 1:
        return candidates[0]
    else:
        assert all(c == candidates[0] for c in candidates) , candidates
        return candidates[0]

@dataclass
class RiskAnalytic:
    """
    portfolio risk analysis result
    """
    date     : int = 0
    industry : pd.DataFrame | None = None
    style    : pd.DataFrame | None = None
    risk     : pd.DataFrame | None = None

    def __post_init__(self):
        if self.industry is not None and 'industry' in self.industry.columns:
            self.industry = self.industry.set_index('industry')
        if self.style is not None and 'style' in self.style.columns:
            self.style = self.style.set_index('style')
        if self.risk is not None and 'measure' in self.risk.columns:
            self.risk = self.risk.set_index('measure')

    def __bool__(self):
        return bool(self.date > 0)
    def __repr__(self):
        return f'{self.__class__.__name__}({self.date})'

    def append(self , port_type : PortType , risk_profile : RiskProfile):
        df = risk_profile.to_dataframe()
        if df is None:
            return
        industry = df.loc[_indus].rename(columns={'value':port_type}).rename_axis('industry',axis='index')
        style    = df.loc[_style].rename(columns={'value':port_type}).rename_axis('style',axis='index')
        risk     = df.loc[RiskProfile.variance_measure].rename(columns={'value':port_type}).rename_axis('measure',axis='index')

        if self:
            self.industry = pd.concat([self.industry , industry] , axis = 1)
            self.style    = pd.concat([self.style    , style   ] , axis = 1)
            self.risk     = pd.concat([self.risk     , risk    ] , axis = 1)
        else:
            self.industry = industry
            self.style    = style
            self.risk     = risk

    def rounding(self):
        if self.industry is not None:
            self.industry = self.industry.round(Const.Factor.ROUNDING.exposure)
        if self.style    is not None:
            self.style    = self.style.round(Const.Factor.ROUNDING.exposure)
        if self.risk     is not None:
            self.risk     = self.risk.round(Const.Factor.ROUNDING.exposure)
        return self

    def styler(self , which : RiskAnalyticType = 'style'):
        if which == 'industry':
            assert self.industry is not None
            return self.industry.style.format(lambda x:f'{x:.2%}')
        elif which == 'style':
            assert self.style is not None
            return self.style.style.format(lambda x:f'{x:.4f}')
        else:
            assert self.risk is not None
            return self.risk.style.format(lambda x:f'{x:.4%}')

    def to_dfs(self , **kwargs) -> dict[str,pd.DataFrame]:
        dfs : dict[str,pd.DataFrame] = {}
        if self.industry is not None:
            dfs['analytic_industry'] = self.industry.assign(date=self.date , **kwargs).reset_index(drop=False)
        if self.style is not None:
            dfs['analytic_style'] = self.style.assign(date=self.date , **kwargs).reset_index(drop=False)
        if self.risk is not None:
            dfs['analytic_risk'] = self.risk.assign(date=self.date , **kwargs).reset_index(drop=False)
        assert all(isinstance(df.index , pd.RangeIndex) for df in dfs.values()), [df.index for df in dfs.values()]
        return dfs

    @classmethod
    def from_dfs(cls , dfs : dict[str,pd.DataFrame] , drop_columns = ['model_date' , 'date']) -> RiskAnalytic:
        date = get_unique_date(dfs , 'date')
        if 'analytic_industry' in dfs:
            industry = dfs['analytic_industry'].drop(columns=drop_columns , errors='ignore').set_index('industry')
        else:
            industry = None
        if 'analytic_style' in dfs:
            style = dfs['analytic_style'].drop(columns=drop_columns , errors='ignore')
        else:
            style = None
        if 'analytic_risk' in dfs:
            risk = dfs['analytic_risk'].drop(columns=drop_columns , errors='ignore')
        else:
            risk = None
        return cls(date , industry , style , risk)

    @classmethod
    def to_dfs_multi(cls , analytics : dict[Any , RiskAnalytic | None]) -> dict[str,pd.DataFrame]:
        dfs_multi : dict[str,list[pd.DataFrame]] = {}
        for key , value in analytics.items():
            if value is None:
                continue
            sub_dfs = value.to_dfs(model_date = key)
            for k , v in sub_dfs.items():
                if k not in dfs_multi:
                    dfs_multi[k] = [v]
                else:
                    dfs_multi[k].append(v)
        dfs_combine = {key : pd.concat(values , axis = 0).reset_index(drop=True) for key , values in dfs_multi.items()}
        return dfs_combine

    @classmethod
    def from_dfs_multi(cls , dfs : dict[str,pd.DataFrame] , key_col : str = 'model_date'):
        if not dfs or all(df.empty for df in dfs.values()):
            return {}
        dfs_multi : dict[int,dict[str,pd.DataFrame]] = {}
        for key , df in dfs.items():
            for k , v in df.groupby(key_col):
                assert isinstance(k , int) , k
                if k not in dfs_multi:
                    dfs_multi[k] = {}
                dfs_multi[k][key] = v
        analytics = {key : cls.from_dfs(sub_dfs) for key , sub_dfs in dfs_multi.items()}
        return analytics

@dataclass
class Attribution:
    """
    portfolio risk attribution result
    """
    start    : int = 0
    end      : int = 0
    source   : pd.DataFrame | None = None
    industry : pd.DataFrame | None = None
    style    : pd.DataFrame | None = None
    specific : pd.DataFrame | None = None
    aggregated : pd.DataFrame | None = None

    order_list : ClassVar[list[str]] = ['tot','market','industry','style','excess','specific','cost']

    def __post_init__(self):
        if isinstance(self.source , pd.DataFrame) and 'source' in self.source.columns:
            self.source = self.source.set_index('source')
        if isinstance(self.industry , pd.DataFrame) and 'industry' in self.industry.columns:
            self.industry = self.industry.set_index('industry')
        if isinstance(self.style , pd.DataFrame) and 'style' in self.style.columns:
            self.style = self.style.set_index('style')
        if isinstance(self.specific , pd.DataFrame) and 'secid' in self.specific.columns:
            self.specific = self.specific.set_index('secid')
        if isinstance(self.aggregated , pd.DataFrame) and 'source' in self.aggregated.columns:
            self.aggregated = self.aggregated.set_index('source')

    def __bool__(self): return self.start > 0 and self.end > 0
    def __repr__(self):
        return f'{self.__class__.__name__}({self.start}-{self.end})'

    @classmethod
    def create(cls , risk_model : Rmodel , port : Port , bench : Port | None = None ,
               target_date : int | None = None , other_cost : float = 0.):

        if target_date is None:
            target_date = risk_model.next_date
        if risk_model.regressed != target_date:
            risk_model = risk_model.regress_fut_ret(target_date)
        if risk_model.futret is None:
            assert risk_model.regressed is not None
            return cls(risk_model.next_date , risk_model.regressed)

        benchport = port.none_port(risk_model.date).port if bench is None else bench.port
        weight = port.port.merge(benchport , on='secid' , how='outer').set_index('secid').fillna(0)
        weight.columns = ['portfolio' , 'benchmark']
        weight['active'] = weight['portfolio'] - weight['benchmark']

        futret = risk_model.futret
        F = risk_model.F.drop(columns=['estuniv','weight'])
        coef = risk_model.params

        specific = weight.join(futret).join(F).drop(columns = weight.columns)
        exp_list : list[pd.DataFrame] = []
        for col in weight.columns:
            exp = (specific * weight[col].to_numpy().reshape(-1,1)).sum().rename(col).to_frame()
            exp.loc[futret.columns.values] = weight[col].sum()
            exp_list.append(exp)

        specific *= weight['active'].to_numpy().reshape(-1,1)
        if coef is not None:
            specific.loc[:,coef.index.values] *= coef.to_numpy().reshape(1,-1)
        exp_list.append(specific.sum().rename('contribution').to_frame())
        aggregated = pd.concat(exp_list , axis = 1)

        agg_cost = pd.DataFrame([[0,0,0,-other_cost]], columns = aggregated.columns,index=pd.Index(['cost']))
        aggregated = pd.concat([aggregated , agg_cost]).rename_axis('source' , axis = 'index')
        aggregated.loc[['tot'],['contribution']] = aggregated.loc[['tot'],['contribution']] - other_cost

        source , industry , style = cls.aggregated_to_others(aggregated)

        specific['industry'] = specific.loc[:,_indus].sum(axis=1)
        specific['style']    = specific.loc[:,_style].sum(axis=1)
        specific = specific.drop(columns = _indus + _style).loc[:,cls.order_list[:-1]]
        assert risk_model.regressed is not None
        return cls(risk_model.next_date , risk_model.regressed , source , industry , style , specific , aggregated)

    @classmethod
    def aggregated_to_others(cls , aggregated : pd.DataFrame | None = None):
        if aggregated is None or aggregated.empty:
            return None , None , None
        if 'source' in aggregated.columns:
            aggregated = aggregated.set_index('source')
        industry = aggregated.loc[_indus]
        style    = aggregated.loc[_style]

        source   = pd.concat([aggregated.loc[['tot','market','excess','specific','cost']] ,
                              industry.sum().rename('industry').to_frame().T ,
                              style.sum().rename('style').to_frame().T])
        source.loc[['industry','style'] , ['portfolio' , 'benchmark' , 'active']] = 0.
        source = source.loc[cls.order_list].rename_axis('source' , axis = 'index')

        return source , industry , style

    def rounding(self):
        decimals : dict[Any, int] = {
            'portfolio' : Const.Factor.ROUNDING.exposure ,
            'benchmark' : Const.Factor.ROUNDING.exposure ,
            'active'    : Const.Factor.ROUNDING.exposure ,
            'contribution' : Const.Factor.ROUNDING.contribution}
        if self.source is not None:
            self.source   = self.source.round(decimals)
        if self.industry is not None:
            self.industry = self.industry.round(decimals)
        if self.style    is not None:
            self.style    = self.style.round(decimals)
        if self.aggregated is not None:
            self.aggregated = self.aggregated.round(decimals)
        return self

    def to_dfs(self , **kwargs) -> dict[str,pd.DataFrame]:
        dfs : dict[str,pd.DataFrame] = {}
        if self.specific is not None:
            dfs['attribution_specific'] = self.specific.assign(start=self.start , end=self.end , **kwargs).reset_index(drop=False)
        if self.aggregated is not None:
            dfs['attribution_aggregated'] = self.aggregated.assign(start=self.start , end=self.end , **kwargs).reset_index(drop=False)
        assert all(isinstance(df.index , pd.RangeIndex) for df in dfs.values()), [df.index for df in dfs.values()]
        return dfs

    @classmethod
    def from_dfs(cls , dfs : dict[str,pd.DataFrame] , drop_columns = ['model_date' , 'start' , 'end']) -> Attribution:
        start = get_unique_date(dfs , 'start')
        end = get_unique_date(dfs , 'end')
        if 'attribution_specific' in dfs:
            specific = dfs['attribution_specific'].drop(columns=drop_columns , errors='ignore')
        else:
            specific = None
        if 'attribution_aggregated' in dfs:
            aggregated = dfs['attribution_aggregated'].drop(columns=drop_columns , errors='ignore')
        else:
            aggregated = None
        source , industry , style = cls.aggregated_to_others(aggregated)
        return cls(start , end , source , industry , style , specific , aggregated)

    @classmethod
    def to_dfs_multi(cls , attributions : dict[Any , Attribution | None]) -> dict[str,pd.DataFrame]:
        dfs_multi : dict[str,list[pd.DataFrame]] = {}
        for key , value in attributions.items():
            if value is None:
                continue
            sub_dfs = value.to_dfs(model_date = key)
            for k , v in sub_dfs.items():
                if k not in dfs_multi:
                    dfs_multi[k] = [v]
                else:
                    dfs_multi[k].append(v)
        dfs_combine = {key : pd.concat(values , axis = 0).reset_index(drop=True) for key , values in dfs_multi.items()}
        return dfs_combine

    @classmethod
    def from_dfs_multi(cls , dfs : dict[str,pd.DataFrame] , key_col : str = 'model_date'):
        if not dfs or all(df.empty for df in dfs.values()):
            return {}
        dfs_multi : dict[int,dict[str,pd.DataFrame]] = {}
        for key , df in dfs.items():
            for k , v in df.groupby(key_col):
                assert isinstance(k , int) , k
                if k not in dfs_multi:
                    dfs_multi[k] = {}
                dfs_multi[k][key] = v
        analytics = {key : cls.from_dfs(sub_dfs) for key , sub_dfs in dfs_multi.items()}
        return analytics

RISK_MODEL = RiskModel()
