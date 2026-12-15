"""
Base factor calculator class for the project
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .validation import validate_cross_section, validate_factor_dates, validate_pooling_weights
import numpy as np
import pandas as pd
import re

from importlib import import_module
from contextlib import contextmanager
from contextvars import ContextVar
from abc import abstractmethod
from functools import cached_property
from pathlib import Path
from typing import Any  , Literal , TypeAlias
from collections.abc import Callable, Generator, Sequence

from src.shared.class_property import class_property
from src.proj import PATH , CALENDAR , DB , Const , Base , Save , Load , Dates
from src.proj.db.io.output_lock import output_lock
from src.proj.util.functional.parallel import parallel
from src.data import DATAVENDOR
from src.res.factor.core import StockFactor

__all__ = [
    'FactorCalculator' , 'StockFactorCalculator' , 'MarketFactorCalculator' , 'AffiliateFactorCalculator' ,
    'QualityFactor' , 'GrowthFactor' , 'ValueFactor' , 'EarningFactor' , 'SurpriseFactor' , 'CoverageFactor' , 'ForecastFactor' , 'AdjustmentFactor' ,
    'HfMomentumFactor' , 'HfVolatilityFactor' , 'HfCorrelationFactor' , 'HfLiquidityFactor' ,
    'MomentumFactor' , 'VolatilityFactor' , 'CorrelationFactor' , 'LiquidityFactor' , 'HoldingFactor' , 'TradingFactor' ,
    'StyleFactor' , 'SellsideFactor' , 'MarketEventFactor' , 'WeightedPoolingCalculator' , 'NonlinearPoolingCalculator',
    'existing_factor_inputs',
]

FactorPropertyType : TypeAlias = Literal['is_pooling' , 'is_market']
FactorDBSrcType : TypeAlias = Literal['stock_factor' , 'market_factor']
FactorCalendarType : TypeAlias = Literal['update' , 'calendar']
FactorStoredDatesType : TypeAlias = Literal['min' , 'max']
AlternativeDBs : TypeAlias = Sequence[dict[Literal['src' , 'key' , 'col'] , str]]



_require_existing_inputs = ContextVar('require_existing_factor_inputs', default=False)


@contextmanager
def existing_factor_inputs():
    """Refuse fallback writes to factor dependencies during bounded recalculation."""
    token = _require_existing_inputs.set(True)
    try:
        yield
    finally:
        _require_existing_inputs.reset(token)


class _FactorProperty:
    """get any property of a factor calculator , cached"""
    def __init__(self , method : str):
        assert method in dir(self) , f'{method} is not in {dir(self)}'
        self.method = method
        self.cache_values = {}

    def __get__(self,instance,owner) -> Any:
        if owner not in self.cache_values:
            self.cache_values[owner] = getattr(self , self.method)(owner)
        return self.cache_values[owner]

    def __set__(self,instance,value):
        raise AttributeError(f'{instance.__class__.__name__}.{self.method} is read-only attributes')

class _FactorPropertyStr(_FactorProperty):
    """property of factor string"""
    def __get__(self,instance,owner) -> str:
        return super().__get__(instance,owner)

    def category0(self , owner) -> str:
        return Const.Factor.STOCK.cat1_to_cat0(owner.category1)

    def factor_name(self , owner) -> str:
        return owner.__qualname__

    def level(self , owner) -> str:
        """level of the factor"""
        module : str = owner.__module__
        module = re.sub(r'[/.\\]' , '.' , module)
        level = re.search(r'.(level\d+).' , module)
        assert level is not None , f'level not found in {module}'
        return level.group(1)
    
    def file_name(self , owner) -> str:
        """file name of the factor"""
        return '/'.join(Path(owner.__module__.split('level')[-1].replace('.' , '/')).parts[1:]).removesuffix('.py')
    
    def factor_string(self , owner) -> str:
        """full string of the factor"""
        return f'Factor {owner.level}/{owner.category0}/{owner.category1}/{owner.factor_name}'

class _FactorPropertyBool(_FactorProperty):
    """property of boolean"""
    def __init__(self , method : FactorPropertyType):
        self.method = method

    def __get__(self,instance,owner) -> bool:
        value = getattr(self , self.method)(owner)
        return value

    def is_pooling(self , owner) -> bool:
        return owner.meta_type == 'pooling'

    def is_market(self , owner) -> bool:
        return owner.meta_type == 'market'

class _FactorMetaType:
    """meta class of factor"""
    def __get__(self,instance,owner) -> Base.lit.FactorMetaType:
        return Const.Factor.STOCK.cat0_to_meta(owner.category0)

class _FactorDBSrc:
    """db source of factor"""
    def __get__(self,instance,owner) -> FactorDBSrcType:
        meta_type = getattr(owner, 'meta_type')
        if meta_type == 'market':
            return 'market_factor'
        elif meta_type in ['stock' , 'affiliate' , 'pooling']:
            return 'stock_factor'
        else:
            raise ValueError(f'undefined meta type: {meta_type} for factor {owner.__qualname__}')

class _FactorDBKey:
    """db source of factor"""
    def __get__(self,instance,owner) -> str:
        return getattr(owner, 'factor_name')

class _FactorCalendar:
    """calendar of factor"""

    def __init__(self , method : FactorCalendarType = 'calendar'):
        self.method = method
    
    def __get__(self,instance,owner) -> Dates:

        init_date = getattr(owner, 'init_date')
        final_date = getattr(owner, 'final_date')
        update_step = getattr(owner, 'update_step') if self.method == 'update' else 1
        
        assert update_step > 0 , f'update_step should be greater than 0 for {owner.__qualname__} , but got {update_step}'
        dates = Dates(CALENDAR.range(Const.Factor.UPDATE.init_date, None, 'td', step=update_step))
        dates = dates.slice(init_date , final_date)
        if self.method == 'update':
            dates = dates.intersect(Dates(Const.Factor.UPDATE.start , Const.Factor.UPDATE.end))
        return dates

class _FactorStoredDates:
    """min date of factor"""
    def __init__(self , method : FactorStoredDatesType = 'min'):
        self.method = method
    def __get__(self,instance,owner) -> int:
        return getattr(owner , f'get_{self.method}_date')()

def _calc_factor_wrapper(calc_factor : Callable[[FactorCalculator,int],pd.Series | pd.DataFrame]) -> Callable[[FactorCalculator,int], pd.DataFrame]:
    """
    check and modify before and after factor value calculation
    before:
        1. date should be >= init_date
    after:
        1. raw calc_factor must return a Series or DataFrame
        2. rename to factor_name
        3. replace infinite values to nan
        4. remove duplicate secid
        5. reindex to secid(date)
    """
    def wrapper(instance : FactorCalculator , date : int):
        date = int(date)
        
        if date < instance.init_date: 
            raise Exception(f'date should be >= {instance.init_date} for Factor {instance.factor_name} , but got {date}')
        
        df = calc_factor(instance , date)

        if not isinstance(df , (pd.Series , pd.DataFrame)):  
            raise TypeError(f'calc_factor must return a Series or DataFrame , but got {type(df)} for factor {instance.factor_name}')
        
        if isinstance(df , pd.Series): 
            if isinstance(df.index, pd.MultiIndex):
                df.index = df.index.get_level_values(-1)
            df = df.rename(instance.factor_name).to_frame()
            
        if len(df.index.names) > 1 or df.index.name:
            df = df.reset_index()
    
        assert instance.factor_name in df.columns , f'factor_name {instance.factor_name} not found in calc_factor result: {df.columns}'
        if instance.meta_type == 'market':
            assert 'date' in df.columns , f'date not found in calc_factor result for market factor: {df.columns}'
            df = df.drop_duplicates(subset = ['date'] , keep = 'first').sort_values('date')
        elif instance.meta_type in ['stock' , 'affiliate' , 'pooling']:
            assert 'secid' in df.columns , f'secid not found in calc_factor result for stock factor: {df.columns}'
            metadata = [c for c in df if str(c).startswith(instance.factor_name + '__source_')]
            df = df.drop_duplicates(subset = ['secid'] , keep = 'first').loc[:, ['secid' , instance.factor_name, *metadata]]
            df = df.set_index('secid').reindex(DATAVENDOR.secid(date)).reset_index(drop = False)
        else:
            raise ValueError(f'undefined meta type: {instance.meta_type}')

        for col in df.columns:
            if df[col].dtype != 'O':
                df[col] = df[col].mask(np.isinf(df[col]), np.nan)
        df = df.reset_index(drop = True)
        return df
    return wrapper

class _FactorCalculatorMeta(Base.SingletonABC):
    """meta class of StockFactorCalculator"""

    registry : dict[str,type[FactorCalculator] | Any] = {}
    definition_imported : bool = False

    def __new__(cls, name, bases, dct):
        """ 
        validate attribute of factor calculator (init_date , description , category0 , category1 , meta_type)
        only if all abstract methods are implemented , then add subclass to registry
        also wrap calc_factor with _calc_factor_wrapper
        """
        new_cls = super().__new__(cls, name, bases, dct)
        abstract_methods = getattr(new_cls , '__abstractmethods__' , None)
        registered = getattr(new_cls , 'registered' , True)
        if not abstract_methods and registered:
            assert name not in cls.registry or cls.registry[name].__module__ == new_cls.__module__ , \
                f'{name} in module {new_cls.__module__} is duplicated within {cls.registry[name].__module__}'

            if getattr(new_cls, "init_date" , -1) < Const.Factor.UPDATE.init_date: 
                raise AttributeError(f'class {name} init_date should be later than {Const.Factor.UPDATE.init_date} , but got {getattr(new_cls, "init_date" , -1)}')

            if not getattr(new_cls, "description" , -1):
                raise AttributeError(f'class {name} description is not set')

            if issubclass(new_cls , StockFactorCalculator):
                assert getattr(new_cls, 'meta_type') == 'stock' , f'{name} must be a stock factor'
            elif issubclass(new_cls , MarketFactorCalculator):
                assert getattr(new_cls, 'meta_type') == 'market' , f'{name} must be a market factor'
            elif issubclass(new_cls , AffiliateFactorCalculator):
                assert getattr(new_cls, 'meta_type') == 'affiliate' , f'{name} must be a affiliate factor'
            elif issubclass(new_cls , PoolingCalculator):
                assert getattr(new_cls, 'meta_type') == 'pooling' , f'{name} must be a pooling factor'
            else:
                raise ValueError(f'undefined factor type: {name}')

            assert 'category1' not in dct , f'cannot set category1 in {name} , use the corresponding Base in StockFactorCalculator'
            assert 'category0' not in dct , f'cannot set category0 in {name} , use the corresponding Base in StockFactorCalculator'

            category0 , category1 = getattr(new_cls, 'category0' , ''), getattr(new_cls, 'category1' , '')
            if not category1:
                raise AttributeError(f'class {name} category1 is not set')
            if not category0:
                raise AttributeError(f'class {name} category0 is not set')

            Const.Factor.STOCK.validate_categories(category0 , category1)
            
            setattr(new_cls , 'calc_factor' , _calc_factor_wrapper(getattr(new_cls , 'calc_factor')))
            setattr(new_cls , 'calc_history' , _calc_factor_wrapper(getattr(new_cls , 'calc_history')))

            cls.registry[name] = new_cls
        return new_cls

    def import_definitions(cls):
        if cls.definition_imported:
            return
        from .factor_families import validate_factor_families

        for path in sorted(PATH.fac_def.rglob('*.py')):
            module_name = '.'.join(PATH.relative(path).with_suffix('').parts)
            import_module(module_name)
        validate_factor_families(cls.registry)
        cls.definition_imported = True
        
class FactorCalculator(Base.BoundLogger , metaclass=_FactorCalculatorMeta):
    """base class of factor calculator"""
    init_date   : int = -1
    final_date  : int = 99991231
    if TYPE_CHECKING:
        update_step: int
    else:
        @class_property
        def update_step() -> int:
            return Const.Factor.UPDATE.step
    category1   : Base.lit.FactorCategory1 | Any = None
    description : str = ''
    updatable = True
    preprocess = True
    
    is_pooling = _FactorPropertyBool('is_pooling')
    is_market = _FactorPropertyBool('is_market')

    meta_type = _FactorMetaType()
    db_src    = _FactorDBSrc()
    db_key    = _FactorDBKey()
    category0 = _FactorPropertyStr('category0')
    factor_name = _FactorPropertyStr('factor_name')
    level = _FactorPropertyStr('level')
    file_name = _FactorPropertyStr('file_name')
    factor_string = _FactorPropertyStr('factor_string')

    factor_calendar = _FactorCalendar('calendar')
    update_calendar = _FactorCalendar('update')
    
    min_date = _FactorStoredDates('min')
    max_date = _FactorStoredDates('max')

    UPDATE_MIN_VALID_COUNT_RELAX : int = 20
    UPDATE_MIN_VALID_COUNT_STRICT : int = 100
    UPDATE_RELAX_DATES : list[int] = []

    def __init__(self , * , indent : int = 2 , vb_level : Base.lit.VerbosityLevel = 3 , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self._date : int | None = None
        self._df : pd.DataFrame | None = None

    def __repr__(self):
        return f'{self.factor_name.capitalize()} Calculator(init_date={self.init_date},category0={self.category0},category1={self.category1},description={self.description})'
    
    def __call__(self , date : int) -> pd.DataFrame:
        """return factor value of a given date , calculate if not exist"""
        df = self.calc_factor(date)
        return df.to_frame().reset_index() if isinstance(df , pd.Series) else df

    @abstractmethod
    def calc_factor(self , date : int) -> pd.Series | pd.DataFrame:
        """
        calculate factor value , must return a Series or DataFrame that contains at least secid and factor_value / factor_name columns
        FactorCalculator will wrap the result and return a DataFrame with secid and factor_value / factor_name columns
        """

    @abstractmethod
    def calc_history(self , date : int) -> pd.DataFrame:
        """update all factor history calculations, must be implemented for market factor"""
        if self.meta_type != 'market':
            raise NotImplementedError(f'{self.factor_name} is not a market factor')
        raise NotImplementedError(f'{self.factor_name} factor history is not implemented')

    @abstractmethod
    def calc_and_deploy(self , date : int , strict_validation = True , overwrite = False) -> bool:
        """store factor data after calculate"""
        raise NotImplementedError(f'{self.factor_name} calc_and_deploy is not implemented')

    @abstractmethod
    def validate_value(self , df : pd.DataFrame , date : int , strict = False) -> pd.DataFrame:
        """validate factor value of a given date"""
        raise NotImplementedError(f'{self.factor_name} validate_value is not implemented')

    def load_factor(self , date : int | None = None , closest = False) -> pd.DataFrame:
        """load full factor value of a given date"""
        df = DB.load(self.db_src , self.db_key , date , closest = closest , vb_level = 'never')
        return df

    def eval_factor(self , date : int) -> pd.DataFrame:
        """get factor value of a given date , load if exist , calculate if not exist"""
        try:
            df = self.load_factor(date)
        except Exception as e:
            self.logger.error(f'{self.factor_name} at {date} error : {e}')
            df = pd.DataFrame()
        if (df.empty or 
            (self.meta_type == 'market' and 'date' not in df.columns) or 
            (self.meta_type == 'stock' and 'secid' not in df.columns)): 
            if _require_existing_inputs.get():
                raise ValueError(f'Existing factor input {self.factor_name} is unavailable at {date}')
            self.calc_and_deploy(date , overwrite = True)
            assert self._df is not None and not self._df.empty , f'factor {self.factor_name} is not calculated at {date}'
            df = self._df
        return df

    def eval_factor_series(self ,  date : int) -> pd.Series:
        """get factor value of a given date , load if exist , calculate if not exist , return a Series"""
        df = self.eval_factor(date)
        if 'secid' in df.columns:
            return df.set_index('secid')[self.factor_name]
        elif 'date' in df.columns:
            return df.set_index('date').iloc[:,0]
        else:
            raise ValueError(f'factor {self.factor_name} at {date} has no secid or date column')
    
    def update_day_factor(self , date : int , overwrite = False , show_warning = False ,catch_errors : tuple[type[Exception],...] = ()) -> bool:
        """update factor data of a given date"""
        if show_warning and date not in Const.Factor.UPDATE.target_dates:
            self.logger.alert1(f'{self.factor_string} at {date} is not in CONST.Factor.UPDATE.target_dates')
        prefix = f'{self.factor_string} at {date}'
        try:
            done = self.calc_and_deploy(date , overwrite = overwrite)
        except catch_errors as e:
            self.logger.error(f'{prefix} failed: {e}')
            self.logger.print_exc(e)
            return False
        return done

    def update_periodic_stats(
        self , stats_type : Base.lit.FactorStatsPeriod , dates : Base.alias.DateType , 
        overwrite = False, *, save=None, log_success=True, require_complete=False
    ) -> Dates:
        """Publish daily or weekly stats and return the dates actually written."""
        if dates is None:
            dates = self.stats_target_dates()[stats_type]
        else:
            dates = Dates(dates)
            if not overwrite:
                dates = dates.intersect(self.stats_target_dates()[stats_type])
        if dates.empty:
            return Dates()

        from src.shared.numeric.factor_groups import GROUPING_VERSION
        new_df = getattr(self.Factor(dates) , f'{stats_type}_stats')()
        if new_df.empty and not require_complete:
            return Dates()
        validate_factor_dates(new_df, dates, f'{self.factor_name} {stats_type} stats',
                              allow_missing=not require_complete)
        new_df['grouping_version'] = GROUPING_VERSION
        with output_lock(DB.path(f'factor_stats_{stats_type}', self.db_key)):
            old_df = DB.load(f'factor_stats_{stats_type}', self.db_key, vb_level='never')
            df = pd.concat([old_df , new_df]).drop_duplicates(subset = ['date'] , keep = 'last').\
                sort_values('date').reset_index(drop = True)
            if save is None:
                if not DB.save(df, f'factor_stats_{stats_type}', self.db_key,
                               indent=self.indent + 1, vb_level=self.vb_level):
                    raise OSError(f'Could not publish {stats_type} stats for {self.factor_name}')
            else:
                save(df, f'factor_stats_{stats_type}', self.db_key)
        written = Dates(new_df['date'])
        if log_success:
            self.logger.stdout(f'Updated {stats_type} stats of {self.factor_name} at {written}', idt=1)
        return written

    def update_all_factors(self, start: int | None = None, end: int | None = None, overwrite=False) -> None:
        """Discover and publish factor values through the normal calculator entry point."""
        self.update_planned_factors(self.target_dates(start, end, overwrite), start=start, end=end, overwrite=overwrite)

    def update_planned_factors(
        self, dates: Dates, *, start: int | None = None, end: int | None = None, overwrite: bool = False,
    ) -> bool:
        """Execute the frozen dates and report whether each output was published or verified."""
        if dates:
            self._prepare_planned_factors(start, end, overwrite)
        complete = True
        for date in dates:
            if not self.update_day_factor(date, overwrite=overwrite):
                complete &= not overwrite and self.verify_publication(date)
        return complete

    def _prepare_planned_factors(self, start: int | None, end: int | None, overwrite: bool) -> None:
        """Prepare optional group-level inputs before executing the dated outputs."""

    def verify_publication(self, date: int) -> bool:
        """Check an existing result before counting a skipped write as complete."""
        frame = self.load_factor(date)
        label = f'{self.factor_name} at {date}'
        try:
            if self.is_market:
                validate_factor_dates(frame, (date,), label, exact=False)
                frame = frame.loc[frame['date'].eq(date)]
            else:
                validate_cross_section(frame, self.factor_name, date)
            self.validate_value(frame, date, strict=True)
        except (TypeError, ValueError, KeyError) as exc:
            self.logger.error(f'{label}: {exc}')
            return False
        return True

    def update_all_stats(self , start : int | None = None , end : int | None = None , overwrite = False) -> None:
        """update all factor stats until date"""
        target_dates = self.stats_target_dates(start = start , end = end , overwrite = overwrite)
        for stats_type , dates in target_dates.items():
            self.update_periodic_stats(stats_type , dates , overwrite = overwrite)

    def update_daily_stats(self , dates : Base.alias.DateType , overwrite = False) -> None:
        """update factor daily stats"""
        self.update_periodic_stats('daily' , dates , overwrite)

    def update_weekly_stats(self , dates : Base.alias.DateType , overwrite = False) -> None:
        """update factor weekly stats"""
        self.update_periodic_stats('weekly' , dates , overwrite)

    def stock_factor(
        self , dates : Base.intDates , normalize = True , 
        fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
        multi_thread = True , ignore_error = True
    ) -> StockFactor:
        """get factor values of a given date range , load if exist , calculate if not exist"""
        dates = Dates(dates)
        if dates.empty: 
            return StockFactor(factor_names = [self.factor_name])
        if _require_existing_inputs.get():
            multi_thread = False
            ignore_error = False
        func_calls = {date:(self.eval_factor_series , (date,)) for date in dates}
        dfs = parallel(func_calls , method = multi_thread , ignore_error = ignore_error)
        factor = StockFactor(dfs)
        if normalize: 
            factor.normalize(fill_method , inplace = True)
        return factor

    @classmethod
    def target_path(cls , date : int | None = None) -> Path:
        """full test of factor values of a given date range"""
        return DB.path(cls.db_src , cls.db_key , date)

    @classmethod
    def clear_stored_data(cls , date : int) -> bool:
        """clear stored data of factor"""
        path = cls.target_path(date)
        if not path.exists():
            return False
        else:
            path.unlink(missing_ok = True)
            return True

    @classmethod
    def missing_dates(cls , start : int | None = None , end : int | None = None , overwrite = False) -> Dates:
        """returntarget dates of factor updates"""
        dates = Dates(cls.update_calendar).slice(start , end)
        if not overwrite: 
            dates = dates.diff(cls.stored_dates())
        return dates

    @classmethod
    def target_dates(cls , start : int | None = None , end : int | None = None , overwrite = False) -> Dates:
        """returntarget dates of factor updates"""
        return cls.missing_dates(start , end , overwrite)
    
    @classmethod
    def stored_dates(cls , start : int | None = None , end : int | None = None , step : int = 1) -> Dates:
        """return stored dates of factor data"""
        return DB.dates(cls.db_src , cls.db_key).slice(start , end , step)

    @classmethod
    def get_min_date(cls) -> int:
        """return minimum date of stored factor data"""
        return DB.min_date(cls.db_src , cls.db_key)

    @classmethod
    def get_max_date(cls) -> int:
        """return maximum date of stored factor data"""
        return DB.max_date(cls.db_src , cls.db_key)
    
    @classmethod
    def has_date(cls , date : int) -> bool:
        """check if factor data exists for a given date"""
        return DB.path(cls.db_src , cls.db_key , date).exists()

    @classmethod
    def Calc(cls , date : int) -> pd.Series | pd.DataFrame:
        """calculate factor value of a given date"""
        return cls().calc_factor(date)
    
    @classmethod
    def Load(cls , date : int | None , closest = False) -> pd.DataFrame:
        """load factor value of a given date"""
        return cls().load_factor(date , closest = closest)

    @classmethod
    def Loads(cls , dates : Base.intDates , normalize = False , closest = False,
              fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
        ) -> pd.DataFrame:
        """load factor values of a given date range""" 
        def load_batch():
            return DB.loads(cls.db_src, cls.db_key, dates, override_existing_key=True,
                            closest=closest, vb_level='max')

        df = load_batch()
        if df.empty or cls.meta_type != 'stock' or not normalize:
            return df

        name = cls.factor_name
        if 'level_0' in df:
            if _require_existing_inputs.get():
                raise ValueError(f'Unexpected legacy factor index for {name} during rollback')
            from .snapshot_repair import repair_level_zero
            for date in df['date'].unique():
                repair_level_zero(cls.target_path(int(date)), name)
            df = load_batch()
        signal_columns = ['secid', 'date', name]
        unexpected = [col for col in df if col not in signal_columns and not str(col).startswith(name + '__source_')]
        if unexpected:
            raise ValueError(f'{name}: unexpected stored factor columns {unexpected}')
        if not pd.api.types.is_numeric_dtype(df[name]):
            raise TypeError(f'{name}: expected a numeric stored factor, got {df[name].dtype}')
        signal = df.loc[:, signal_columns].copy()
        return StockFactor.normalize_df(signal, fill_method=fill_method)

    @classmethod
    def Eval(cls , date : int) -> pd.DataFrame:
        """get factor value of a given date , load if exist , calculate if not exist"""
        return cls().eval_factor(date)

    @classmethod
    def EvalSeries(cls , date : int) -> pd.Series:
        """get factor value of a given date , load if exist , calculate if not exist , return a Series"""
        return cls().eval_factor_series(date)

    @classmethod
    def FactorDates(cls , start : int | None = 20170101 , end : int | None = None , step : int = 1) -> Dates:
        """get factor dates of a given date range"""
        possible_dates = Dates(cls.factor_calendar).union(cls.stored_dates())
        assert step < cls.update_step or step % cls.update_step == 0 , f'step {step} should be a multiple of or less than {cls.update_step}'
        dates = possible_dates.slice(start , end).slice(end = CALENDAR.updated())
        if step > cls.update_step:
            dates = dates.slice(step = int(step/cls.update_step))
        else:
            dates = dates.intersect(possible_dates)
        return dates

    @classmethod
    def Factor(cls , dates : Base.intDates , normalize = True , 
               fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
               multi_thread = True , ignore_error = True , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 'max') -> StockFactor:
        """get factor values of a given date range , load if exist , calculate if not exist"""
        calc = cls(indent = indent , vb_level = vb_level)
        return calc.stock_factor(dates , normalize = normalize , fill_method = fill_method , multi_thread = multi_thread , ignore_error = ignore_error)

    @classmethod
    def FastTest(cls , start : int | None = 20170101 , end : int | None = None , step : int = 10 , **kwargs) -> StockFactor:
        """fast test of factor values of a given date range"""
        dates = cls.FactorDates(start , end , step)
        factor = cls.Factor(dates , **kwargs)
        factor.fast_analyze(nday = step)
        return factor

    @classmethod
    def FullTest(cls , start : int | None = 20170101 , end : int | None = None , **kwargs):
        """full test of factor values of a given date range"""
        from src.res.model.model_module.application import ModelTrainer
        dates = cls.stored_dates().slice(start , end)
        ModelTrainer.test_factor(cls.factor_name , False , start = dates[0] , end = dates[-1] , **kwargs)

    @classmethod
    def update_all(cls , start : int | None = None , end : int | None = None , overwrite = False , * , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1) -> None:
        """update factor data and stats of a given date"""
        calc = cls(indent = indent , vb_level = vb_level)
        calc.update_all_factors(start , end , overwrite)
        calc.update_all_stats(start , end , overwrite)

    @classmethod
    def recalculate_all(cls , start : int | None = None , end : int | None = None , * , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1) -> None:
        calc = cls(indent = indent , vb_level = vb_level)
        calc.update_all_factors(start , end , True)
        calc.update_all_stats(start , end , True)

    @classmethod
    def daily_stats(cls) -> pd.DataFrame:
        """return stats DataFrame of a given stats type"""
        return DB.load('factor_stats_daily' , cls.db_key , vb_level = 'never')

    @classmethod
    def weekly_stats(cls) -> pd.DataFrame:
        """return stats DataFrame of a given stats type"""
        return DB.load('factor_stats_weekly' , cls.db_key , vb_level = 'never')

    @classmethod
    def stats_stored_dates(cls) -> dict[str , Dates]:
        """return dates of factor stats"""
        stats_types = ['daily' , 'weekly']
        dates : dict[str , Dates] = {}
        for stats_type in stats_types:
            df = DB.load(f'factor_stats_{stats_type}' , cls.db_key , vb_level = 'never')
            dates[stats_type] = Dates(None if df.empty else df['date'].to_numpy(int))
        return dates

    def stats_target_dates(
        self , start : int | None = None , end : int | None = None , overwrite = False
    ) -> dict[Base.lit.FactorStatsPeriod , Dates]:
        """return dates of factor stats"""
        factor_stored_dates = self.stored_dates(start , end)
        stats_stored_dates = self.stats_stored_dates()
        target_dates = {}
        skip_days = {
            'daily' : 1,
            'weekly' : 5,
        }
        for key , dates in stats_stored_dates.items():
            max_date = CALENDAR.td(CALENDAR.updated() , -skip_days[key]).as_int()
            target = factor_stored_dates.slice(end = max_date)
            target_dates[key] = target if overwrite else target.diff(dates)
        return target_dates

    @classmethod
    def iter(cls , all = True , selected_factors : Base.alias.NamesType = None , **kwargs) -> Generator[FactorCalculator , None , None]:
        """
        iterate over calculators
        return a list of factor instances with given attributes
        is_pooling : bool | None = None
        is_market : bool | None = None
        factor_name : str | None = None
        level : str | None = None 
        file_name : str | None = None
        meta_type : Base.lit.FactorMetaType | None = None
        category0 : str | None = None 
        category1 : str | None = None 
        updatable : bool | None = None
        """
        cls.import_definitions()
        selected_factors = Base.ensure_name_list(selected_factors)
        for name , calculator in cls.registry.items():
            if ((name in selected_factors) if selected_factors else all) and \
                calculator.match_attrs(**kwargs):
                yield calculator()

    @classmethod
    def all_factors(cls) -> list[str]:
        """return all factors"""
        cls.import_definitions()
        return list(cls.registry.keys())

    @classmethod
    def match_attrs(cls , **kwargs) -> bool:
        """check if the factor matches the given attributes"""
        kwargs = {k : v for k , v in kwargs.items() if v is not None}
        if len(kwargs) == 0:
            return True
        conditions : list[bool] = []
        for k , v in kwargs.items():
            attr = getattr(cls , k , None)
            if isinstance(v , str): 
                v = v.replace('\\' , '/')
            if isinstance(attr , str):
                attr = attr.replace('\\' , '/')
            conditions.append(attr == v)
        return not conditions or all(conditions)

    @classmethod
    def get(cls , factor_name : str) -> FactorCalculator:
        """get a factor calculator by factor name"""
        cls.import_definitions()
        return cls.registry[factor_name]()

class StockFactorCalculator(FactorCalculator):
    """base class of factor calculator"""
    def calc_history(self , date : int) -> pd.DataFrame:
        """update all factor history calculations, must be implemented for market factor"""
        raise NotImplementedError(f'{self.factor_name} : fill history should not be implemented for stock factor')

    def calc_and_deploy(self , date : int , strict_validation = True , overwrite = False) -> bool:
        """store factor data after calculate"""
        if not overwrite and DB.path(self.db_src , self.db_key , date).exists(): 
            return False

        df = self(date)
        validate_cross_section(df, self.factor_name, date)
        df = self.validate_value(df , date , strict = strict_validation)
        
        self._df = df
        self._date = date

        with output_lock(DB.path(self.db_src, self.db_key, date)):
            if not overwrite and DB.path(self.db_src, self.db_key, date).exists():
                return False
            return DB.save(df , self.db_src , self.db_key , date , indent = self.indent + 1 , vb_level = 'max')

    def validate_value(self , df : pd.DataFrame , date : int , strict = False) -> pd.DataFrame:
        """
        validate factor value of a given date
        1. valid count should be >= UPDATE_MIN_VALID_COUNT_STRICT or UPDATE_MIN_VALID_COUNT_RELAX
        2. factor_value must not have infinite values
        """

        values = df.loc[:,self.factor_name]
        actual_valid_count = values.notna().sum()

        mininum_valid_count = self.UPDATE_MIN_VALID_COUNT_STRICT
        if date in self.UPDATE_RELAX_DATES or not strict:
            mininum_valid_count = self.UPDATE_MIN_VALID_COUNT_RELAX

        if actual_valid_count < mininum_valid_count:
            raise ValueError(f'{self.factor_name} at {date} must have at least {mininum_valid_count} valid values , but got {actual_valid_count}')
        
        if np.isinf(values).any():
            raise ValueError(f'{self.factor_name} at {date} must not have infinite values , but got {np.isinf(df).sum()} infs')
        return df

class AffiliateFactorCalculator(FactorCalculator):
    """
    base class of affiliate factor calculator (e.g. sellside factor / style factor that is directly loaded from database)
    no need to update as set target_dates an empty array
    """
    load_db_src : str = '' # 'models' / 'sellside'
    load_db_key : str = '' # 'tushare_cne5_exp' / 'dongfang.scores_v0' / 'huatai.master_combined' ...
    load_db_col : str = ''

    alternative_dbs : AlternativeDBs = () # ({'src' : 'sellside' , 'key' : 'huayuan.scores_v0'} ,)

    def calc_history(self , date : int) -> pd.DataFrame:
        """no need to validate value for affiliate factor"""
        raise NotImplementedError(f'{self.factor_name} factor history is not implemented')

    def calc_and_deploy(self , date : int , strict_validation = True , overwrite = False) -> bool:
        """store factor data after calculate"""
        return False

    def validate_value(self , df : pd.DataFrame , *args , **kwargs) -> pd.DataFrame:
        """no need to validate value for affiliate factor"""
        raise NotImplementedError(f'{self.factor_name} validate_value is not implemented')

    @classmethod
    def full_dbs(cls) -> AlternativeDBs:
        return ({'src':cls.load_db_src , 'key':cls.load_db_key , 'col':cls.load_db_col} , *cls.alternative_dbs)

    @classmethod
    def load_from_db(cls , src : str , key : str , date : int , col : str | None = None , closest = False) -> pd.DataFrame:
        df = DB.load(src , key , date , closest = closest , vb_level = 'never')
        if df.empty:
            return pd.DataFrame(columns = ['secid' , cls.factor_name])
        if not col:
            if key in df.columns:
                col = key
            else:
                colnames = df.columns.difference(['secid' , 'date']).tolist()
                assert len(colnames) == 1 , f'{src}@{key} at {date} has multiple columns : {colnames}'
                col = colnames[0]
        df = df.loc[:,['secid' , col]].rename(columns = {col : cls.factor_name})
        return df

    @classmethod
    def loads_from_db(
        cls , src : str , key : str , dates : Base.intDates , 
        col : str | None = None , closest = False
    ) -> pd.DataFrame:
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame(columns = ['secid' , 'date' , cls.factor_name])
        df = DB.loads(src , key , dates , override_existing_key = True , closest = closest , vb_level = 'max')
        if df.empty:
            return pd.DataFrame(columns = ['secid' , 'date' , cls.factor_name])
        if not col:
            if key in df.columns:
                col = key
            else:
                colnames = df.columns.difference(['secid' , 'date']).tolist()
                assert len(colnames) == 1 , f'{src}@{key} has multiple columns : {colnames}'
                col = colnames[0]
        df = df.loc[:,['secid' , 'date' , col]].rename(columns = {col : cls.factor_name})
        return df

    def load_factor(self , date : int , closest = False) -> pd.DataFrame:
        """load full factor value of a given date"""
        if closest and not self.has_date(date):
            stored_dates = self.stored_dates().slice(end = date)
            if stored_dates:
                date = stored_dates.max
        for db in self.full_dbs():
            df = self.load_from_db(**db , date = date)
            if not df.empty:
                break
        return df

    def eval_factor(self , date : int) -> pd.DataFrame:
        """get factor value of a given date , load if exist , calculate if not exist"""
        return self.load_factor(date)

    def stock_factor(
        self , dates : Base.intDates , normalize = True , 
        fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
        *args , **kwargs
    ) -> StockFactor:
        """get factor values of a given date range , load if exist , calculate if not exist"""
        dates = Dates(dates)
        if dates.empty: 
            return StockFactor(factor_names = [self.factor_name])
    
        factor = StockFactor(self.Loads(dates))
        if normalize: 
            factor.normalize(fill_method , inplace = True)
        return factor

    @classmethod
    def Loads(
        cls , dates : Base.intDates , normalize = False , closest = False,
        fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
    ) -> pd.DataFrame:
        """load factor values of a given date range"""
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame(columns = ['secid' , 'date' , cls.factor_name])
        min_date = dates.min
        stored_dates = cls.stored_dates()
        dates = dates.intersect(stored_dates)
        if closest and min_date not in dates:
            prev_dates = stored_dates.slice(end = min_date)
            if prev_dates:
                dates = dates.union(prev_dates[-1:])
        dfs : list[pd.DataFrame] = []
        for db in cls.full_dbs():
            df = cls.loads_from_db(**db , dates = dates , closest = False)
            if not df.empty:
                dfs.append(df)
                dates = dates.diff(df['date'])
            if dates.empty:
                break
        if dfs:
            df = pd.concat(dfs).drop_duplicates(subset = ['secid' , 'date'] , keep = 'last').\
                sort_values(['secid' , 'date']).reset_index(drop = True)
        else:
            df = pd.DataFrame(columns = ['secid' , 'date' , cls.factor_name])
        return df

    @classmethod
    def target_path(cls , date : int | None = None) -> Path:
        """full test of factor values of a given date range"""
        raise NotImplementedError(f'{cls.factor_name} target_path is not implemented')

    @classmethod
    def clear_stored_data(cls , date : int) -> bool:
        """clear stored data of factor"""
        raise NotImplementedError(f'{cls.factor_name} clear_stored_data is not implemented')

    @classmethod
    def missing_dates(cls , start : int | None = None , end : int | None = None , overwrite = False) -> Dates:
        """returntarget dates of factor updates"""
        return Dates()

    @classmethod
    def target_dates(cls , start : int | None = None , end : int | None = None , overwrite = False) -> Dates:
        """returntarget dates of factor updates"""
        return Dates()
    
    @classmethod
    def stored_dates(cls , start : int | None = None , end : int | None = None , step : int = 1) -> Dates:
        """return stored dates of factor data"""
        dates = Dates()
        for db in cls.full_dbs():
            dates = dates.union(DB.dates(db['src'] , db['key']))
        return dates.slice(cls.init_date).slice(start , end , step)

    @classmethod
    def get_min_date(cls) -> int:
        """return minimum date of stored factor data"""
        min_dates = [DB.min_date(db['src'] , db['key']) for db in cls.full_dbs()]
        return max(cls.init_date , min(min_dates))

    @classmethod
    def get_max_date(cls) -> int:
        """return maximum date of stored factor data"""
        max_dates = [DB.max_date(db['src'] , db['key']) for db in cls.full_dbs()]
        return min(cls.final_date , max(max_dates))
    
    @classmethod
    def has_date(cls , date : int) -> bool:
        """check if factor data exists for a given date"""
        for db in cls.full_dbs():
            if DB.path(db['src'] , db['key'] , date).exists():
                return True
        return False

    def update_all_factors(self , start : int | None = None , end : int | None = None , overwrite = False) -> None:
        """update all factor data until date"""
        return

    def update_day_factor(self , date : int , overwrite = False , show_warning = False , catch_errors : tuple[type[Exception],...] = ()) -> bool:
        """update factor data of a given date"""
        return True

class MarketFactorCalculator(FactorCalculator):
    """base class of market factor calculator"""

    def history_sources(self) -> tuple[Path, ...]:
        """Declare the files needed by the full-history calculation."""
        raise NotImplementedError(f'{self.factor_name} has no declared rollback sources')

    def history_config(self) -> dict[str, Any]:
        """Return non-database inputs used by the full-history calculation."""
        return {}
    @classmethod
    def recalculate(cls , date : int | None = None , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 'max') -> bool:
        """recalculate factor data of a given date"""
        calc_date = CALENDAR.updated() if date is None else int(date)
        instance = cls(indent = indent , vb_level = vb_level)
        with output_lock(instance.target_path()):
            return instance._publish_history(calc_date, vb_level)

    def _publish_history(self, date: int, vb_level: Base.lit.VerbosityLevel) -> bool:
        df = self.calc_history(date)
        validate_factor_dates(df, (date,), self.factor_name, exact=False)
        validate_factor_dates(df, df['date'], self.factor_name)
        df = self.validate_value(df, date, strict=True)
        return DB.save(df, self.db_src, self.db_key, vb_level=vb_level)

    def calc_and_deploy(self, date: int, strict_validation=True, overwrite=False) -> bool:
        """Validate the new rows and serialize replacement of the shared history."""
        path = DB.path(self.db_src, self.db_key)
        with output_lock(path):
            if not path.exists():
                return self._publish_history(date, self.vb_level)
            old_df = DB.load(self.db_src, self.db_key, vb_level='never')
            if not overwrite and not old_df.empty and old_df['date'].eq(date).any():
                return False
            df = self(date)
            validate_factor_dates(df, (date,), self.db_key, exact=False)
            validate_factor_dates(df, df['date'], self.db_key)
            df = self.validate_value(df, date, strict=strict_validation)
            combined = pd.concat([old_df, df], ignore_index=True).drop_duplicates(
                'date', keep='last' if overwrite else 'first',
            )
            combined = combined.sort_values('date').reset_index(drop=True)
            return DB.save(combined, self.db_src, self.db_key, indent=self.indent + 1, vb_level='max')

    def validate_value(self , df : pd.DataFrame , date : int , strict = False) -> pd.DataFrame:
        """
        validate market factor value of a given date
        1. factor_value must not have not finite values
        """
        values = df.loc[:,self.factor_name]
        if not np.isfinite(values).all():
            raise ValueError(f'factor_value must not have not finite values , but got {np.isfinite(values).sum()} not finite values')
        return df

    def update_daily_stats(self , dates : Base.alias.DateType , overwrite = False) -> None:
        """update factor daily stats is not implemented for market factor"""
        return None

    def update_weekly_stats(self , dates : Base.alias.DateType , overwrite = False) -> None:
        """update factor weekly stats is not implemented for market factor"""
        return None

    def stats_target_dates(self , *args , **kwargs) -> dict[str , Dates]:
        """return target dates of factor stats"""
        return {'daily' : Dates(), 'weekly' : Dates()}

    def stock_factor(self , *args , **kwargs) -> StockFactor:
        """get factor values of a given date range , load if exist , calculate if not exist"""
        raise NotImplementedError(f'{self.factor_name} : stock_factor should not be implemented for market factor')

    @classmethod
    def Loads(
        cls , start : int | None = None , end : int | None = None , 
        closest = False , fillna = False , 
        fill_method : Base.lit.FactorFillNanMethod = 'indus_median' 
    ) -> pd.DataFrame:
        """load factor values of a given date range"""
        df = DB.load(cls.db_src , cls.db_key , vb_level = 'never')
        if df.empty:
            return pd.DataFrame()
        
        if start is not None or end is not None:
            df = df.loc[df['date'].isin(CALENDAR.range(start , end , 'td'))].reset_index(drop = True)
        return df

    @classmethod
    def target_dates(cls , start : int | None = None , end : int | None = None , overwrite = False) -> Dates:
        """returntarget dates of factor updates"""
        return cls.missing_dates(start , end , overwrite)[-1:]
    
    @classmethod
    def stored_dates(cls , start : int | None = None , end : int | None = None , step : int = 1) -> Dates:
        """return stored dates of factor data"""
        df = DB.load(cls.db_src , cls.db_key , vb_level = 'never')
        dates = Dates(df['date'].to_numpy(int)) if not df.empty else Dates()
        return dates.slice(start , end , step)

    @classmethod
    def get_min_date(cls) -> int:
        """return minimum date of stored factor data"""
        return cls.stored_dates().min

    @classmethod
    def get_max_date(cls) -> int:
        """return maximum date of stored factor data"""
        return cls.stored_dates().max
    
    @classmethod
    def has_date(cls , date : int) -> bool:
        """check if factor data exists for a given date"""
        return date in cls.stored_dates()

    @classmethod
    def clear_stored_data(cls , date : int) -> bool:
        """clear stored data of factor"""
        path = cls.target_path(date)
        if not path.exists():
            return False
        else:
            df = Load.df(path)
            if df.empty:
                return False
            df = df.loc[df['date'] <= date]
            Save.df(df , path , overwrite = True , prefix = f'MarketFactor')
            return True

class PoolingCalculator(FactorCalculator):
    """base class of factor calculator"""
    sub_factors : list[str] = []
    
    def calc_history(self , date : int) -> pd.DataFrame:
        """update all factor history calculations, must be implemented for market factor"""
        raise NotImplementedError(f'{self.factor_name} : fill history should not be implemented for stock factor')

    def calc_and_deploy(self , date : int , strict_validation = True , overwrite = False) -> bool:
        """store factor data after calculate"""
        if not overwrite and DB.path(self.db_src , self.db_key , date).exists(): 
            return False

        df = self(date)
        validate_cross_section(df, self.factor_name, date)
        df = self.validate_value(df , date , strict = strict_validation)
        
        self._df = df
        self._date = date

        with output_lock(self.target_path(date)):
            if not overwrite and self.target_path(date).exists():
                return False
            return DB.save(df, self.db_src, self.db_key, date, indent=self.indent + 1, vb_level='max')

    def validate_value(self , df : pd.DataFrame , date : int , strict = False) -> pd.DataFrame:
        """
        validate factor value of a given date
        1. valid count should be >= UPDATE_MIN_VALID_COUNT_STRICT or UPDATE_MIN_VALID_COUNT_RELAX
        2. factor_value must not have infinite values
        """

        values = df.loc[:,self.factor_name]
        actual_valid_count = values.notna().sum()

        mininum_valid_count = self.UPDATE_MIN_VALID_COUNT_STRICT
        if date in self.UPDATE_RELAX_DATES or not strict:
            mininum_valid_count = self.UPDATE_MIN_VALID_COUNT_RELAX

        if actual_valid_count < mininum_valid_count:
            raise ValueError(f'{self.factor_name} at {date} must have at least {mininum_valid_count} valid values , but got {actual_valid_count}')
        
        if np.isinf(values).any():
            raise ValueError(f'{self.factor_name} at {date} must not have infinite values , but got {np.isinf(df).sum()} infs')
        return df

class QualityFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: fundamental , category1: quality"""
    category1 = 'quality'

class GrowthFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: fundamental , category1: growth"""
    category1 = 'growth'

class ValueFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: fundamental , category1: value"""
    category1 = 'value'

class EarningFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: fundamental , category1: earning"""
    category1 = 'earning'

class SurpriseFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: analyst , category1: surprise"""
    category1 = 'surprise'

class CoverageFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: analyst , category1: coverage"""
    category1 = 'coverage'

class ForecastFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: analyst , category1: forecast"""
    category1 = 'forecast'

class AdjustmentFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: analyst , category1: adjustment"""
    category1 = 'adjustment'

class HfMomentumFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: high_frequency , category1: hf_momentum"""
    category1 = 'hf_momentum'

class HfVolatilityFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: high_frequency , category1: hf_volatility"""
    category1 = 'hf_volatility'

class HfCorrelationFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: high_frequency , category1: hf_correlation"""
    category1 = 'hf_correlation'

class HfLiquidityFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: high_frequency , category1: hf_liquidity"""
    category1 = 'hf_liquidity'

class MomentumFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: behavior , category1: momentum"""
    category1 = 'momentum'

class VolatilityFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: behavior , category1: volatility"""
    category1 = 'volatility'

class CorrelationFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: behavior , category1: correlation"""
    category1 = 'correlation'

class LiquidityFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: behavior , category1: liquidity"""
    category1 = 'liquidity'

class HoldingFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: money_flow , category1: holding"""
    category1 = 'holding'

class TradingFactor(StockFactorCalculator):
    """Factor Calculator of meta_type: stock , category0: money_flow , category1: trading"""
    category1 = 'trading'

class StyleFactor(AffiliateFactorCalculator):
    """Factor Calculator of meta_type: affiliate , category0: risk , category1: style"""
    init_date = 20110101
    category1 = 'style'
    load_db_src = 'models'
    load_db_key = 'tushare_cne5_exp'
    update_step = 1
    preprocess = False

class SellsideFactor(AffiliateFactorCalculator):
    """Factor Calculator of meta_type: affiliate , category0: external , category1: sellside"""
    category1 = 'sellside'
    load_db_src = 'sellside'
    update_step = 1
    preprocess = False

    @classmethod
    def _valid_indexes(cls) -> list[tuple[dict[Literal['src' , 'key' , 'col'] , str] , np.ndarray]]:
        """Per-database valid dates; missing stats require an explicit update/backfill."""
        from src.data.quality.valid_dates import load_valid_dates
        indexed : list[tuple[dict[Literal['src' , 'key' , 'col'] , str] , np.ndarray]] = []
        for db in cls.full_dbs():
            valid = load_valid_dates(str(db['key']) , str(db['src']) , required = True)
            indexed.append((db , valid if valid is not None else np.array([] , dtype = np.int64)))
        return indexed

    @classmethod
    def Loads(
        cls , dates : Base.intDates , normalize = False , closest = False,
        fill_method : Base.lit.FactorFillNanMethod = 'drop' , *, max_age_months : int | None = None,
    ) -> pd.DataFrame:
        """Load the newest usable cross-section on or before each requested date."""
        del normalize , fill_method
        dates = Dates(dates)
        if dates.empty:
            return pd.DataFrame(columns = ['secid' , 'date' , cls.factor_name])
        indexed = cls._valid_indexes()
        if not indexed:
            return super().Loads(dates , closest = closest)
        from src.data.quality.valid_dates import load_asof_cross_sections

        def load(source : int , source_dates : np.ndarray) -> pd.DataFrame:
            return cls.loads_from_db(**indexed[source][0] , dates = source_dates , closest = False)

        return load_asof_cross_sections(dates.dates , [valid for _, valid in indexed] , load ,
                                        cls.factor_name , max_age_months = max_age_months)

    def load_factor(self , date : int , closest = False) -> pd.DataFrame:
        """Return the same as-of cross-section as a one-day batch."""
        return self.Loads(date , closest = closest).loc[:, ['secid' , self.factor_name]]

class MarketEventFactor(MarketFactorCalculator):
    """Factor Calculator of meta_type: market , category0: market , category1: market_event"""
    category1 = 'market_event'

class WeightedPoolingCalculator(PoolingCalculator):
    """Factor Calculator of meta_type: pooling , category0: pooling , category1: weighted"""
    category1 = 'weighted'

    @abstractmethod
    def calc_pooling_weight(self , start : int | None = None , end : int | None = None , dates : Base.alias.DateType = None , 
                            overwrite = False) -> pd.DataFrame:
        """calculate pooling weight of a given date range"""
        raise NotImplementedError(f'{self.factor_name} : calc_pooling_weight should not be implemented for weighted pooling')

    def load_pooling_weight(self) -> pd.DataFrame:
        """load pooling weight of a given date"""
        df = DB.load('pooling_weight' , self.db_key , vb_level = 'never')
        return df

    def drop_pooling_weight(self , after : int | None = None , overwrite = False):
        """trim pooling weight of a given date range"""
        if not overwrite:
            return
        if after is not None:
            self.logger.alert1(f'Dropping pooling weight of {self.factor_name} after {after}!', idt = 1)
            df = self.load_pooling_weight().query('date < @after')
            DB.save(df , 'pooling_weight' , self.db_key , indent = self.indent , vb_level = self.vb_level)
        else:
            self.purge_pooling_weight(confirm = True)

    def purge_pooling_weight(self , confirm : bool = False) -> None:
        """purge pooling weight of a given date"""
        if confirm:
            self.logger.alert1(f'Purging pooling weight of {self.factor_name}!')
            DB.path('pooling_weight' , self.db_key).unlink(missing_ok = True)

    def get_pooling_weight(self , date : int) -> pd.DataFrame:
        """get pooling weight of a given date"""
        weight = self.loaded_weight.query('date == @date').set_index('date')
        if weight.empty:
            self.logger.error(f'pooling weight is empty for {date} , has dates: {self.loaded_weight["date"].unique()}')
            self.logger.error(f'Call {self.__class__.__name__}.update_all_pooling_weight(date = {date}) to update pooling weight first')
            raise ValueError(f'pooling weight is empty for {date}')
        return weight
    
    def _prepare_planned_factors(self, start: int | None, end: int | None, overwrite: bool) -> None:
        self.update_all_pooling_weight(date=end, overwrite=overwrite, start=start if overwrite else None)

    def update_all_pooling_weight(
        self, date: int | None = None, overwrite: bool = False, *, start: int | None = None,
    ) -> None:
        """Publish calculated weights while retaining stored rows outside the target range."""
        target_dates = self.update_calendar.slice(start=start, end=date)
        if not len(target_dates):
            return
        old_weights = self.load_pooling_weight()
        if not overwrite and not old_weights.empty:
            target_dates = np.setdiff1d(target_dates, old_weights['date'])
        if not len(target_dates):
            return

        new_weight = self.calc_pooling_weight(dates=target_dates, overwrite=overwrite)
        if 'date' not in new_weight.columns:
            new_weight = new_weight.reset_index(drop=False)
        with output_lock(DB.path('pooling_weight', self.db_key)):
            old_weights = self.load_pooling_weight()
            required = set(getattr(self, 'sub_factors', ())) or (set(old_weights.columns) - {'date'})
            validate_pooling_weights(new_weight, map(int, target_dates), required,
                                     f'replacement weights for {self.factor_name}')
            if not old_weights.empty:
                if overwrite:
                    extra_columns = sorted(set(old_weights.columns) - set(new_weight.columns))
                    if extra_columns:
                        metadata = old_weights[['date', *extra_columns]].drop_duplicates('date', keep='last')
                        new_weight = new_weight.merge(metadata, on='date', how='left')
                    old_weights = old_weights.loc[~old_weights['date'].isin(target_dates)]
                else:
                    new_weight = new_weight.loc[~new_weight['date'].isin(old_weights['date'])]
            if not new_weight.empty:
                weights = pd.concat([old_weights, new_weight]).drop_duplicates('date', keep='last').sort_values('date')
                if not DB.save(weights, 'pooling_weight', self.db_key, indent=self.indent, vb_level=self.vb_level):
                    raise OSError(f'Could not publish pooling weights for {self.factor_name}')
        try:
            del self.loaded_weight
        except AttributeError:
            pass

    @cached_property
    def loaded_weight(self) -> pd.DataFrame:
        """loaded pooling weight"""
        return self.load_pooling_weight()

class NonlinearPoolingCalculator(PoolingCalculator):
    """Factor Calculator of meta_type: pooling , category0: pooling , category1: nonlinear"""
    category1 = 'nonlinear'
