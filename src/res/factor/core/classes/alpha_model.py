"""
Alpha model class for the project
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from typing import Any , Literal , TypeAlias  , cast
from collections.abc import Callable, Sequence, Mapping

from src.proj import Const , DB , Base , Dates 
from src.data import DATAVENDOR
from src.shared.numeric.transform import fill_na_as_const , winsorize_by_dist , standard_normal
from src.shared.numeric.linear import weighted_components

from src.res.general_model import GeneralModel

__all__ = [
    'AlphaModel', 'Amodel', 'AlphaComposite', 'AlphaScreener', 'CombineWorstMethod', 'AmodelsType',
    'ComponentInputType', 'CompositeInputType', 'SELLSIDE_MAX_AGE_MONTHS', 'AlphaComponent',
    'AlphaCombination',
]

CombineWorstMethod : TypeAlias = Literal['worst' , 'worst2']
AmodelsType : TypeAlias = 'Amodel | list[Amodel] | Mapping[int, Amodel] | AlphaModel | None'
ComponentInputType : TypeAlias = 'str | AlphaModel | Amodel'
CompositeInputType : TypeAlias = 'str | ComponentInputType | Sequence[ComponentInputType]'
SELLSIDE_MAX_AGE_MONTHS = 1

@dataclass
class Amodel:
    """Alpha model of one day instance"""
    date  : int
    alpha : np.ndarray
    secid : np.ndarray
    name  : str = 'alpha0'

    def __post_init__(self):
        assert self.alpha.ndim == self.secid.ndim == 1 , (self.alpha.shape , self.secid.shape)
        assert self.alpha.shape == self.secid.shape , (self.alpha.shape , self.secid.shape)
    def __len__(self): 
        return len(self.alpha)
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},date={self.date},length={len(self)})'
    def __bool__(self):
        return True
    def __neg__(self):
        return self * -1
    def __mul__(self , other : int | float):
        assert other != 0 , 'multiplication by 0 is not allowed'
        direction = 1 if other > 0 else -1
        scale = abs(other)
        new_name = self.name
        if direction == -1:
            new_name = new_name.removeprefix('-') if new_name.startswith('-') else f'-{new_name}'
        if scale != 1 and '.rescaled' not in new_name:
            new_name = f'{new_name}.rescaled'
        return Amodel(self.date , self.alpha * other , self.secid , new_name)
    def reverse(self) -> Amodel:
        """inplace version of -Amodel"""
        self.alpha = -self.alpha
        self.name = self.name.removeprefix('-') if self.name.startswith('-') else f'-{self.name}'
        return self
    @property
    def empty(self) -> bool:
        return len(self) == 0
    def get_model(self , *args , **kwargs) -> Amodel: 
        return self
    def copy(self) -> Amodel: 
        return deepcopy(self)
    def align(self , secid : Base.alias.SecidType = None , inplace = False , nan = np.nan) -> Amodel:
        new_alpha = self if inplace else self.copy()
        secid = Base.ensure_secid(secid)
        if secid is None: 
            return self
        if self.empty:
            self.secid = secid
            self.alpha = np.full(len(secid) , nan , dtype=float)
            return self
       
        value = np.full(len(secid) , nan , dtype=float)
        _ , p0s , p1s = np.intersect1d(secid , self.secid , return_indices=True)
        value[p0s] = new_alpha.alpha[p1s]
        new_alpha.alpha = value
        new_alpha.secid = secid
        return new_alpha
    def assign(self , date : int | None = None , name : str | None = None) -> Amodel:
        if date is not None: 
            self.date = date
        if name is not None: 
            self.name = name
        return self
    def zscore(self , inplace = False) -> Amodel:
        new = self if inplace else self.copy()
        new.alpha = standard_normal(new.alpha)
        return new
    def pre_process(self , pre_fill = None , after_fill = 0 , inplace = False) -> Amodel:
        # nan_as_num for pre_fill , winsor , normal , nan_as_num for after_fill
        new = self if inplace else self.copy()
        alpha = new.alpha
        alpha = fill_na_as_const(alpha , pre_fill)
        alpha = winsorize_by_dist(alpha , winsor_rng=0.5)
        alpha = standard_normal(alpha)
        alpha = fill_na_as_const(alpha , after_fill)
        new.alpha = alpha
        return new

    def alpha_of(self , secid : Base.alias.SecidType = None , nan : float = np.nan , rank = False) -> np.ndarray:
        secid = Base.ensure_secid(secid)
        if self.empty:
            return self.alpha if secid is None else np.full(len(secid) , nan , dtype=float)
        value = self.alpha if not rank else pd.Series(self.alpha).rank(pct=True).to_numpy()
        if secid is None: 
            return value
        new_value = np.full(len(secid) , nan , dtype=float)
        _ , p0s , p1s = np.intersect1d(secid , self.secid , return_indices=True)
        new_value[p0s] = value[p1s]
        return new_value

    def to_dataframe(self , indus = False , na_indus_as : Any = None) -> pd.DataFrame:
        df = pd.DataFrame({'secid' : self.secid , 'alpha' : self.alpha})
        if indus: 
            df = DATAVENDOR.INFO.add_indus(df , self.date , na_indus_as)
        return df

    def to_alpha_model(self) -> AlphaModel:
        return AlphaModel(self.name , self)

    @classmethod
    def create_random(cls , date : int , secid : Base.alias.SecidType = [1,2,600001]) -> Amodel:
        secid = Base.ensure_secid(secid)
        assert secid is not None , 'When create random Amodel, secid must be submitted too!'
        return cls(date , np.random.randn(len(secid)) , secid , 'random_alpha')

    @classmethod
    def from_array(
        cls , date : int , data : np.ndarray , 
        secid : Base.alias.SecidType , name : str = 'given_alpha'
    ) -> Amodel:
        secid = Base.ensure_secid(secid)
        assert secid is not None , 'When create Amodel from array, secid must be submitted too!'
        assert len(data) == len(data) , f'alpha must match secid, but get <{len(data)}> and <{len(data)}>'
        return cls(date , data , secid , name)

    @classmethod
    def from_dataframe(
        cls , date : int , data : pd.DataFrame , 
        secid : Base.alias.SecidType = None , name : str | None = None , filter_date = False
    ) -> Amodel:
        """data must include ['date' , 'secid' , name_of_alpha] 3 columns"""
        value_col = np.setdiff1d(data.columns.values , ['date' , 'secid'])
        assert len(value_col) == 1 , f'When submit alpha as pd.DataFrame, there must be only one possible column :{data.columns} but got {value_col}'
        if filter_date:
            data = data.query('date == @date')
        data = data.reset_index().set_index('secid')[value_col[0]].dropna()
        secid = Base.ensure_secid(secid)
        if secid is not None: 
            data = data.reindex(secid).fillna(0)

        return cls(date , data.to_numpy() , data.index.values , name or value_col[0])

    @classmethod
    def create(
        cls , date : int , data: np.ndarray | pd.DataFrame | pd.Series | Base.RANDOM , 
        secid : Base.alias.SecidType = None
    ) -> Amodel:
        if isinstance(data , str) and data == 'random':
            return cls.create_random(date , secid)
        elif isinstance(data , np.ndarray):
            assert secid is not None , 'When submit alpha as np.ndarray, secid must be submitted too!'
            return cls.from_array(date , data , secid)
        else:
            if isinstance(data , pd.Series):
                data = data.to_frame()
            return cls.from_dataframe(date , data , secid , filter_date=True)
        
    @classmethod
    def combine_linear(
        cls , alphas : list[Amodel] , weights : Base.alias.npValueType = None , 
        date : int | None = None , name : str = 'combined_alpha' , * , normalize = True
    ) -> Amodel:
        assert any(not alpha.empty for alpha in alphas) , \
            f'alphas must have at least one non-empty alpha: {alphas}'
        if len(alphas) == 1:
            return alphas[0].zscore(inplace=False) if normalize else alphas[0]
 
        weights = Base.ensure_npvalue(weights , none_as = np.ones(len(alphas) , dtype=float))
        assert len(alphas) == len(weights) , f'alphas and weights must have the same length, but got {len(alphas)} and {len(weights)}'

        if date is None:
            date = alphas[0].date

        secid = np.unique(np.concatenate([alpha.secid for alpha in alphas]))
        all_alphas = np.stack([alpha.alpha_of(secid , nan = 0) for alpha in alphas] , axis = 0)
        alpha = weighted_components(all_alphas, weights, axis=0, normalize_weights=True).sum(axis=0)
        amodel = cls(date , alpha , secid , name)
        if normalize: 
            amodel = amodel.zscore(inplace=True)
        return amodel

    @classmethod
    def combine_worst(
        cls , alphas : list[Amodel] , method : CombineWorstMethod , 
        date : int | None = None , name : str = 'combined_alpha' , normalize = False
    ) -> Amodel:
        assert any(not alpha.empty for alpha in alphas) , \
            f'alphas must have at least one non-empty alpha: {alphas}'
        if len(alphas) == 1:
            return alphas[0].zscore(inplace=False) if normalize else alphas[0]

        if date is None:
            date = alphas[0].date

        secid = np.unique(np.concatenate([alpha.secid for alpha in alphas]))
        all_alphas = np.stack([alpha.alpha_of(secid , rank = True) for alpha in alphas] , axis = 0)
        
        if method == 'worst':
            has_data = np.any(~np.isnan(all_alphas), axis=0)
            alpha = np.nan_to_num(all_alphas,nan=np.inf).min(axis = 0)
            alpha[~has_data] = np.nan
        elif method == 'worst2':
            if all_alphas.shape[0] <= 2:
                partitioned = all_alphas
            else:
                partitioned = np.partition(all_alphas, kth=2, axis=0)
            has_data = np.any(~np.isnan(partitioned[:2]), axis=0)
            alpha = np.full(partitioned.shape[1], np.nan)
            alpha[has_data] = np.nanmean(partitioned[:2][:,has_data], axis=0)
        else:
            raise ValueError(f'method must be "worst" or "worst2": {method}')
        amodel = cls(date , alpha , secid , name)
        if normalize: 
            amodel = amodel.zscore(inplace=True)
        return amodel

    @classmethod
    def empty_model(cls , date : int , name : str = 'empty_alpha') -> Amodel:
        return cls(date , np.array([]) , np.array([]) , name)

class AlphaModel(GeneralModel):
    """Alpha model instance, contains alpha for multiple days"""
    def __init__(
        self , name : str = 'Alpha0' , models : AmodelsType = None
    ) -> None:
        self.name = name
        self.models : dict[int,Amodel] = {}
        self.append(models)
    def rename(self , name : str) -> AlphaModel:
        self.name = name
        for model in self.models.values():
            model.name = name
        return self
    def load_day_model(self, date: int) -> Any:
        """load alpha model for a specific date , is not implemented in this class"""
        ...
    def get_model(self , date : int , closest = True) -> Amodel:
        return self.get(date , closest)
    @property
    def empty(self) -> bool:
        return len(self.models) == 0 or (len(self.models) == 1 and self.item().empty)
    def item(self) -> Amodel:
        return super().item()
    def last_model(self) -> Amodel:
        assert not self.empty , 'empty AlphaModel has no last model'
        return self.models[max(self.models.keys())]
    def alpha(self) -> np.ndarray:
        return self.item().alpha
    def __repr__(self):
        return f'{self.__class__.__name__} (name={self.name})({len(self.models)} days loaded)'
    def __neg__(self):
        return self * -1
    def __mul__(self , other : int | float):
        assert other != 0 , 'multiplication by 0 is not allowed'
        if not self.empty:
            self = self.copy()
            for date in self.models.keys():
                self.models[date] = self.models[date] * other
            self.name = self.last_model().name
        return self
    def reverse(self) -> AlphaModel:
        """inplace version of AlphaModel * -1"""
        for date in self.models.keys():
            self.models[date] = self.models[date].reverse()
        self.name = self.name.removeprefix('-') if self.name.startswith('-') else f'-{self.name}'
        return self
    @classmethod
    def from_dataframe(cls , data: pd.DataFrame | pd.Series , name : str | None = None) -> AlphaModel:
        if isinstance(data , pd.Series): 
            data = data.to_frame()
        if not isinstance(data.index , pd.RangeIndex): 
            data = data.reset_index()
        assert 'secid' in data and 'date' in data , data.columns
        models = [Amodel.from_dataframe(cast(int, date) , sub_data) for date , sub_data in data.groupby('date')]
        assert models or name , f'no models created, name must be submitted too!'
        if name is None:
            name = models[0].name
        return cls(name , models)

    def append(
        self , model : AmodelsType = None , override = True
    ) -> AlphaModel:
        if model is None:
            ...
        elif isinstance(model , Amodel):
            assert override or (model.date not in self.models.keys()) , model.date
            self.models[model.date] = model
        elif isinstance(model , list):
            for am in model: 
                self.append(am , override=override)
        elif isinstance(model , dict):
            for am in model.values():
                self.append(am , override=override)
        elif isinstance(model , AlphaModel):
            assert model.name == self.name , f'model name must be the same as self.name: {model.name} != {self.name}'
            for am in model.models.values():
                self.append(am , override=override)
        else:
            raise ValueError(f'model must be a Amodel, list of Amodel, dict of Amodel, or AlphaModel: {type(model)}')
        return self
    
    def subset(self , dates : Base.intDates , closest = False) -> AlphaModel:
        dates = Dates(dates)
        if closest:
            dates = Dates([self.closest_avail_date(d) for d in dates])
        models = {d : self.models.get(d) for d in dates if d in self.models}
        models = {d : model for d , model in models.items() if model is not None}
        return self.__class__(name = self.name , models = models)

    def get(self , date : int , closest = True , lag : int = 0) -> Amodel:
        if lag:
            assert lag > 0 , lag
            avail_dates = np.sort(self.available_dates())
            avail_dates = avail_dates[avail_dates < date]
            if len(avail_dates): 
                date = avail_dates[-min(lag , len(avail_dates))]
        model = super().get(date , closest)
        if model is None:
            model = Amodel.empty_model(date , name = self.name)
        return model
    
    def lag_all_models(self , lag_period : int = 0 , inplace = False , rename = True) -> AlphaModel:
        new = self if inplace else self.copy()
        if rename: 
            new.name = f'{new.name}.lag{lag_period}'
        if lag_period == 0: 
            return new
        dates = np.sort(new.available_dates())[::-1]
        for i , date in enumerate(dates):
            tar_date = dates[min(i+lag_period,len(dates)-1)]
            new.models[date] = new.models[tar_date].assign(date = date , name = new.name)
        return new

class AlphaComponent:
    _cache_normalized : dict[str , AlphaModel] = {}
    _cache_unnormalized : dict[str , AlphaModel] = {}

    def __init__(self , input : ComponentInputType , normalize : bool = True):
        self.input = input
        self.normalize = normalize
        if isinstance(input , (AlphaModel , Amodel)):
            self.name = input.name
        else:
            assert not input.startswith('--') , f'alpha name cannot start with --: {input}'
            if input.startswith('-'):
                direction = -1
                input = input.removeprefix('-')
            else:
                direction = 1
            if input in Const.Model.strategies['prediction']:
                src , key , col = 'pred' , input , None
            elif '@' in input:
                exprs = input.split('@')
                src , key = exprs[:2]
                col = exprs[2] if len(exprs) > 2 else None
            else:
                raise Exception(f'{input} is not a valid alpha')

            source_name = f'{src}@{key}'
            self.name = f'-{source_name}' if direction < 0 else source_name
            if src in ['sellside' , 'pred']:
                alpha = (src , key , col)
                self.loads = self.db_loads(alpha , name = source_name , normalize = normalize , direction = direction)
            elif src == 'factor':
                alpha = key
                self.loads = self.factor_loads(alpha , name = source_name , normalize = normalize , direction = direction)
            else:
                raise Exception(f'{src} is not a valid alpha type')

    def __repr__(self) -> str:
        return self.name

    def get_alpha_model(self , dates : Base.intDates) -> AlphaModel:
        if isinstance(self.input , AlphaModel):
            return self.input
        elif isinstance(self.input , Amodel):
            return self.input.to_alpha_model()

        dates = Dates(dates)
        cached_alpha_model = self.get_cache(self.name , normalize = self.normalize , key = self.input)
        cached_dates = [date for date , model in cached_alpha_model.models.items() if not model.empty]
        new_dates = dates.diff(cached_dates , inplace = False)
        if new_dates.empty:
            return cached_alpha_model.subset(dates , closest = True)
            
        alpha_model = self.loads(new_dates)
        new_alpha_model = cached_alpha_model.append(alpha_model)
        self.set_cache(new_alpha_model , self.name , normalize = self.normalize , key = self.input)
        return new_alpha_model.subset(dates , closest = True)

    @classmethod
    def get_cache(cls , name : str , normalize : bool = True , *, key : str | None = None) -> AlphaModel:
        if normalize:
            alpha_model = cls._cache_normalized.get(key or name)
        else:
            alpha_model = cls._cache_unnormalized.get(key or name)
        if alpha_model is None:
            alpha_model = AlphaModel(name = name)
        return alpha_model

    @classmethod
    def set_cache(cls , alpha_model : AlphaModel , name : str , normalize : bool = True , *,
                  key : str | None = None) -> None:
        if normalize:
            cls._cache_normalized[key or name] = alpha_model
        else:
            cls._cache_unnormalized[key or name] = alpha_model

    @staticmethod
    def _mark_missing_sellside_dates(model : AlphaModel , dates : Base.intDates) -> AlphaModel:
        # An explicit empty day aligns to NaN and prevents closest-date lookup from filling it.
        for date in Dates(dates):
            if date not in model.models:
                model.append(Amodel.empty_model(date , name = model.name))
        return model
    
    @classmethod
    def db_loads(
        cls , alpha : tuple[str,str,str | None] , name : str = 'alpha0' , 
        normalize : bool = True , closest = True , direction : int = 1
    ) -> Callable[[Base.intDates], AlphaModel]:
        from src.res.factor.core import StockFactor
        src , key , col = alpha
        col = col or key

        def load_frame(dates : Base.intDates , use_closest : bool) -> pd.DataFrame:
            df = DB.loads(src , key , dates , override_existing_key = True , closest = use_closest , vb_level = 'never')
            assert df.empty or col in df.columns , f'{col} not in {df.columns} at date {dates}'
            columns = ['secid' , 'date' , col]
            return pd.DataFrame(columns = columns) if df.empty else df.loc[:, columns]

        def wrapper(dates : Base.intDates) -> AlphaModel:
            if src != 'sellside':
                return StockFactor(load_frame(dates , closest)).alpha_model(normalize , name , direction)

            from src.data.quality.valid_dates import load_asof_cross_sections

            dates = Dates(dates)
            stored = DB.dates(src , key , end = dates.max)
            frame = load_asof_cross_sections(
                dates.dates , [stored.dates] , lambda _, source_dates: load_frame(source_dates , False) ,
                col , max_age_months = SELLSIDE_MAX_AGE_MONTHS,
            )
            model = StockFactor(frame).alpha_model(normalize , name , direction)
            return cls._mark_missing_sellside_dates(model , dates)
        return wrapper

    @classmethod
    def factor_loads(
        cls , factor_name : str , name : str = 'alpha0' , 
        normalize : bool = True , closest = True , direction : int = 1
    ) -> Callable[[Base.intDates], AlphaModel]:
        from src.res.factor.calculator import SellsideFactor , StockFactorHierarchy
        from src.res.factor.core import StockFactor
        def wrapper(dates : Base.intDates) -> AlphaModel:
            factor = StockFactorHierarchy.get_factor(factor_name)
            if issubclass(factor , SellsideFactor):
                frame = factor.Loads(dates , closest = closest , max_age_months = SELLSIDE_MAX_AGE_MONTHS)
                model = StockFactor(frame).alpha_model(normalize , name , direction)
                return cls._mark_missing_sellside_dates(model , dates)
            return StockFactor(factor.Loads(dates , closest = closest)).alpha_model(normalize , name , direction)
        return wrapper

class AlphaCombination:
    def __init__(self , alpha : CompositeInputType , components : Base.alias.NamesType = None):
        if isinstance(alpha , str):
            if ',' in alpha:
                self.name = 'combined_alpha'
                assert not components , f'components are not allowed when alpha name suggest a composite alpha , {alpha} {components}'
                self.components : list[ComponentInputType] = list(alpha.split(','))
            else:
                self.name = alpha
                self.components = list(Base.ensure_name_list(components , list([alpha])))
        else:
            assert components is None , f'components are not allowed when alpha is Amodel / AlphaModel / list , {alpha} {components}'
            self.name = 'combined_alpha'
            self.components = [*alpha] if isinstance(alpha , Sequence) else [alpha]

    @cached_property
    def alpha_components(self) -> list[AlphaComponent]:
        return [AlphaComponent(component) for component in self.components]

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components})'

    def __len__(self) -> int:
        return len(self.components)

    def get_alpha_models(
        self , dates : Base.intDates , 
        other_models : CompositeInputType | None = None
    ) -> list[AlphaModel]:
        alpha_models = [comp.get_alpha_model(dates) for comp in self.alpha_components]

        if other_models:
            other_combination = AlphaCombination(other_models)
            alpha_models.extend([comp.get_alpha_model(dates) for comp in other_combination.alpha_components])

        return alpha_models

class AlphaComposite(AlphaCombination):
    def __init__(
        self , alpha : CompositeInputType , 
        components : Base.alias.NamesType = None , 
        weights : Base.alias.npValueType | Base.EQUAL = None
    ) -> None:
        super().__init__(alpha , components)
        if weights is None or (isinstance(weights , str) and weights == 'equal'):
            self.weights = np.ones(len(self.components) + 1)
        else:
            self.weights = np.atleast_1d(np.asarray(weights)).astype(float)
            assert (len(self.weights) - len(self.components)) in [0 , 1], f'components {self.components} and weights {self.weights} must have the same length or the difference is 1'
            
    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components},weights={self.weights})'

    def get(
        self , dates : Base.intDates , other_models : CompositeInputType | None = None
    ) -> AlphaModel:
        dates = Dates(dates)
        alpha_models = self.get_alpha_models(dates , other_models)
        assert alpha_models , f'no alpha models created, if AlphaComposite is empty, please submit a final alpha or components'

        models : list[Amodel] = []
        missing : list[int] = []
        for d in dates:
            alphas = [alpha.get(d , closest=True) for alpha in alpha_models]
            if not any(not alpha.empty for alpha in alphas):
                missing.append(d)
                models.append(Amodel.empty_model(d , name = self.name))
            else:
                amodel = Amodel.combine_linear(alphas , self.weights[:len(alpha_models)] , date = d)
                models.append(amodel.assign(date = d))
        if missing:
            from src.proj.log import Logger
            Logger.warning(f'{self.name}: no usable alpha at {Dates(missing)}')
        return AlphaModel(self.name , models)

class AlphaScreener(AlphaCombination):
    def __init__(
        self , alpha : CompositeInputType , components : Base.alias.NamesType = None ,
        method : CombineWorstMethod = 'worst2' , ratio : float = 0.5
    ) -> None:
        super().__init__(alpha , components)
        self.method : CombineWorstMethod = method
        self.ratio = ratio

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components},method={self.method})'

    def get(
        self , dates : Base.intDates , other_models : CompositeInputType | None = None
    ) -> AlphaModel | None:
        dates = Dates(dates)
        alpha_models = self.get_alpha_models(dates , other_models)
        if not alpha_models:
            return None

        models : list[Amodel] = []
        for d in dates:
            alphas = [alpha.get(d , closest=True) for alpha in alpha_models]
            if any(not alpha.empty for alpha in alphas):
                models.append(Amodel.combine_worst(alphas , self.method , date = d))
            else:
                models.append(Amodel.empty_model(d , name = self.name))
        return AlphaModel(self.name , models)

    def screened_pool(
        self , date : int , secid : Base.alias.SecidType = None , 
        ratio : float | None = None , other_models : CompositeInputType | None = None
    ) -> np.ndarray:
        alpha = self.get(date , other_models)
        if alpha is None or alpha.empty:
            return np.array([] , dtype = int)

        alpha = alpha.get(date).to_dataframe().dropna()
        if alpha.empty:
            return np.array([] , dtype = int)
        
        secid = Base.ensure_secid(secid)
        if secid is not None and len(secid) > 0:
            alpha = alpha.query('secid in @secid').copy()
        alpha.loc[:, 'rankpct'] = alpha['alpha'].rank(pct = True , method = 'first' , ascending = True)
        ratio = ratio if ratio is not None else self.ratio
        return alpha.query('rankpct < @ratio')['secid'].to_numpy()
