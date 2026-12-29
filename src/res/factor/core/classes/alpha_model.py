"""
Alpha model class for the project
"""
from __future__ import annotations
import pandas as pd

from collections.abc import Callable

from src.proj import Const , DB , Base , Dates

from src.res.core.alpha import Amodel, AlphaModel, AmodelsType, CombineWorstMethod

from src.res.portfolio.construction import signals
from src.res.portfolio.construction.signals import ComponentInputType, CompositeInputType

__all__ = [
    'AlphaModel', 'Amodel', 'AlphaComposite', 'AlphaScreener', 'CombineWorstMethod', 'AmodelsType',
    'ComponentInputType', 'CompositeInputType', 'SELLSIDE_MAX_AGE_MONTHS', 'AlphaComponent',
    'AlphaCombination',
]

SELLSIDE_MAX_AGE_MONTHS = 1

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
        from .stock_factor import StockFactor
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
        from .stock_factor import StockFactor
        def wrapper(dates : Base.intDates) -> AlphaModel:
            factor = StockFactorHierarchy.get_factor(factor_name)
            if issubclass(factor , SellsideFactor):
                frame = factor.Loads(dates , closest = closest , max_age_months = SELLSIDE_MAX_AGE_MONTHS)
                model = StockFactor(frame).alpha_model(normalize , name , direction)
                return cls._mark_missing_sellside_dates(model , dates)
            return StockFactor(factor.Loads(dates , closest = closest)).alpha_model(normalize , name , direction)
        return wrapper


class AlphaCombination(signals.AlphaCombination):
    """Resolve configured factor, prediction and sellside names."""
    default_source = AlphaComponent


class AlphaComposite(signals.AlphaComposite, AlphaCombination):
    """Weighted combination with named factor inputs."""


class AlphaScreener(signals.AlphaScreener, AlphaCombination):
    """Screen a pool using named factor inputs."""
