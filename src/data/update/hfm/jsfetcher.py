"""Read JinMeng risk model and longcl data from the Windows R terminal."""
from __future__ import annotations
import pyreadr
import pandas as pd
import numpy as np

from dataclasses import dataclass , field
from pathlib import Path
from typing import Any
from collections.abc import Callable

from src.proj import PATH, DB, Dates
from src.data.util import secid_adjust, adjust_precision

__all__ = ['FailedData', 'JSFetcher']


@dataclass
class FailedData:
    """Container for a failed fetch operation, holding the type and optional date."""
    type: str
    date: int | None = None
    def add_attr(self , key , value): 
        self.__dict__[key] = value
        return self
    
@dataclass
class JSFetcher:
    """
    Callable fetcher for a single ``(db_src, db_key)`` combination.

    On construction, ``fetcher`` is resolved via ``default_fetcher`` to the
    appropriate reader classmethod.  Calling ``jsfetcher(date)`` returns
    ``(result, target_path)`` where ``result`` is a DataFrame (or None on failure)
    and ``target_path`` is the canonical DB path for that date.
    """
    db_src      : str
    db_key      : str
    args        : list = field(default_factory=list)
    fetcher     : Callable | str = 'default'

    def __post_init__(self):
        """Resolve the ``'default'`` fetcher string to the actual reader classmethod."""
        if self.fetcher == 'default':
            self.fetcher = self.default_fetcher(self.db_src , self.db_key)

    def __call__(self , date = None , **kwargs) -> Any:
        """Evaluate the fetcher for ``date`` and return ``(result, target_path)``."""
        return self.eval(date , **kwargs) , self.target_path(date)

    @classmethod
    def default_fetcher(cls , db_src , db_key):
        """Map ``(db_src, db_key)`` to the appropriate reader classmethod."""
        if db_src == 'models':
            fetcher = {
                'risk_exp': cls.risk_exp,
                'risk_cov': cls.risk_cov,
                'risk_spec': cls.risk_spec,
                'longcl_exp': cls.alpha_longcl,
            }.get(db_key)
            if fetcher is not None:
                return fetcher
        raise Exception('Unknown default_fetcher')

    def eval(self , date = None , **kwargs) -> Any:
        assert callable(self.fetcher) , f'{self.fetcher} is not callable'
        if DB.DBPath.ByName(self.db_src):
            v = self.fetcher(self.db_key , *self.args , **kwargs)
        elif DB.DBPath.ByDate(self.db_src):
            v = self.fetcher(date , *self.args , **kwargs)  
        return v
    
    def target_path(self , date = None):
        return DB.path(self.db_src , self.db_key , date)
    
    def source_dates(self) -> Dates:
        assert DB.DBPath.ByDate(self.db_src) , f'{self.db_src} is not by date'
        return self.R_source_dates(self.db_src , self.db_key)

    @classmethod
    def R_dir_dates(cls , directory):
        """get all path dates in a dir from R environment"""
        return DB.file_dates(PATH.list_files(directory , recur = True))
        
    @classmethod
    def R_source_dates(cls , db_src , db_key):
        source_key = '/'.join([db_src , db_key])
        date_source = {
            'models/risk_exp'   : 'D:/Coding/ChinaShareModel/ModelData/6_risk_model/2_factor_exposure/jm2018_model' ,
            'models/risk_cov'   : 'D:/Coding/ChinaShareModel/ModelData/6_risk_model/6_factor_return_covariance/jm2018_model' ,
            'models/risk_spec'  : 'D:/Coding/ChinaShareModel/ModelData/6_risk_model/C_specific_risk/jm2018_model' ,
            'models/longcl_exp' : 'D:/Coding/ChinaShareModel/ModelData/H_Other_Alphas/longcl/A1_Analyst',
        }[source_key]

        source_dates = cls.R_dir_dates(date_source)
        return Dates(source_dates)

    def target_dates(self) -> Dates:
        return DB.dates(self.db_src , self.db_key)
    
    def get_update_dates(self , start = None , end = None , trace = 0 , incremental = True , force = False):
        source_dates = self.source_dates()
        target_dates = self.target_dates()
        if force:
            if start is None or end is None:
                raise ValueError(f'start and end must not be None with force update!')
            target_dates = Dates()
        if incremental: 
            if target_dates:
                source_dates = source_dates.slice(start = target_dates.min)
        if trace > 0 and target_dates: 
            target_dates = target_dates[:-trace]
        new_dates = Dates(source_dates).diff(target_dates).slice(start , end)
        return new_dates   

    @classmethod
    def risk_exp(cls , date : int , with_date = False , **kwargs) -> pd.DataFrame | FailedData | None:
        """get risk model from R environment , risk_exp(20240325)"""
        path = Path(f'D:/Coding/ChinaShareModel/ModelData/6_risk_model/2_factor_exposure/jm2018_model/jm2018_model_{date}.csv')
        if not path.exists(): 
            return FailedData('risk_exp' , date)
        with np.errstate(invalid='ignore' , divide = 'ignore'):
            df = pd.read_csv(path)
            df = adjust_precision(secid_adjust(df , 'wind_id' , drop_old=True))
        if with_date: 
            df['date'] = date
        return df
    
    @classmethod
    def risk_cov(cls , date : int , with_date = False , **kwargs) -> pd.DataFrame | FailedData | None:
        """get risk model from R environment , risk_cov(20240325)"""
        path = Path(f'D:/Coding/ChinaShareModel/ModelData/6_risk_model/6_factor_return_covariance/jm2018_model/jm2018_model_{date}.Rdata')
        if not path.exists(): 
            return FailedData('risk_cov' , date)
        with np.errstate(invalid='ignore' , divide = 'ignore'):
            df = pyreadr.read_r(path)['data'] * 252
            df = adjust_precision(df.reset_index().rename(columns={'index' :'factor_name'}))
        if with_date: 
            df['date'] = date
        return df
    
    @classmethod
    def risk_spec(cls , date : int , with_date = False , **kwargs) -> pd.DataFrame | FailedData | None:
        """get risk model from R environment , risk_spec(20240325)"""
        path = Path(f'D:/Coding/ChinaShareModel/ModelData/6_risk_model/2_factor_exposure/jm2018_model/jm2018_model_{date}.csv')
        if not path.exists(): 
            return FailedData('risk_spec' , date)

        paths = {'wind_id':Path(f'D:/Coding/ChinaShareModel/ModelData/4_cross_sectional/1_basic_info/wind_id/wind_id_{date}.Rdata') , 
                 'spec_risk':Path(f'D:/Coding/ChinaShareModel/ModelData/6_risk_model/C_specific_risk/jm2018_model/jm2018_model_{date}.Rdata')}
        with np.errstate(invalid='ignore' , divide = 'ignore'):
            df = pd.concat([pyreadr.read_r(paths[k])['data'].rename(columns={'data':k}) for k in paths.keys()] , axis = 1)
            df = adjust_precision(secid_adjust(df , 'wind_id' , drop_old=True)).reset_index(drop=True)
            df['spec_risk'] = df['spec_risk'] * np.sqrt(252)
        if with_date: 
            df['date'] = date
        return df

    @classmethod
    def alpha_longcl(cls , date : int , with_date = False , **kwargs) -> pd.DataFrame | FailedData | None:
        """get alpha longcl model from R environment , alpha_longcl(20240325)"""
        a_names = {
            'value'       : 'A7_Value' ,
            'analyst'     : 'A1_Analyst' ,
            'momentum'    : 'A5_Momentum' ,
            'correlation' : 'A2_Corr' ,
            'growth'      : 'A3_Growth' ,
            'volatility'  : 'A8_Volatility' ,
            'liquidity'   : 'A4_Liquidity' ,
            'quality'     : 'A6_Quality' ,
            'industrymom' : 'IndustryFactor' ,
            'riskindex'   : 'RiskIndex' ,
            'pred_fundamental' : 'Fundamental' ,
            'pred_behavioral'  : 'Behavior' ,
            'pred_final'  : 'Final'  ,
            'pred_multi'  : 'MultiFactorAll'
        }
        with np.errstate(invalid='ignore' , divide = 'ignore'):
            df = pd.DataFrame(columns=pd.Index(['secid']) , dtype = int).set_index('secid')
            for k,v in a_names.items():
                colnames = ['secid',v]
                path = Path(f'D:/Coding/ChinaShareModel/ModelData/H_Other_Alphas/longcl/{v}/{v}_{date}.txt')
                if not path.exists():
                    return FailedData('longcl_exp' , date)
                
                df_new = pd.read_csv(path, header=None , delimiter='\t',dtype=float).astype({'secid':int})
                df_new.columns = colnames
                df = pd.merge(df , df_new.set_index('secid') , how='outer' , on='secid')
            df = adjust_precision(df).reset_index()
        if with_date: 
            df['date'] = date
        return df
