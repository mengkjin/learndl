"""
High-level DataBlock and DataFrame loaders that bridge the database layer with
the DataBlock / factor pipeline.

Classes
-------
BlockLoader
    Loads one or multiple DB keys from a single ``db_src`` into a merged ``DataBlock``.
FrameLoader
    Loads a single DB key as a raw ``pd.DataFrame``.
FactorLoader
    Loads named factors via ``FactorCalculator`` and builds a ``DataBlock``.
FactorCategory1Loader
    Loads all factors in a given ``category1`` group via ``FactorCalculator``.
"""
from __future__ import annotations
import pandas as pd

from src.proj import DB , CALENDAR , Const , Base
from src.data.util import DataBlock

__all__ = ['BlockLoader' , 'FrameLoader' , 'FactorLoader' , 'FactorCategory1Loader']

class BlockLoader(Base.BoundLogger):
    """
    Loader for block data of db_src , db_key
    example:
        loader = BlockLoader(db_src = 'trade' , db_key = 'day')
        block = loader.load(start = 20250101 , end = 20250331)
    """
    def __init__(
        self , 
        db_src : str , 
        db_key : str | list | None = None , 
        feature : Base.alias.NamesType = None , 
        use_alt : bool = True , * , 
        indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.db_src = db_src
        self.db_key = db_key
        self.feature = Base.ensure_name_list(feature)
        self.use_alt = use_alt
        assert self.src_path.exists() , f'{self.src_path} not exists'
        for key in self.iter_keys():
            assert self.src_path.joinpath(key).exists() , f'{key} not exists in {self.src_path}'

    def __repr__(self):
        return f'{self.__class__.__name__}(db_src={self.db_src},db_key={self.db_key},' \
            f'feature={self.feature},use_alt={self.use_alt})'

    @property
    def src_path(self):
        """Filesystem path to the ``db_src`` database directory."""
        return DB.DBPath.Parent(self.db_src)

    def load(self , start : int | None = None , end : int | None = None , **kwargs) -> DataBlock:
        """Load all configured DB keys and merge them into a single DataBlock."""
        sub_blocks = []
        with self.logger.timer(f'{self.db_src} blocks reading {len(self.iter_keys())} DataBase' , enter_vb = 0):
            for db_key in self.iter_keys():
                with self.logger.timer(f'{self.db_src} blocks reading [{db_key}] DataBase' , idt = 1 , vb = 1):
                    blk = DataBlock.load_raw(self.db_src , db_key , start , end , feature = self.feature , use_alt = self.use_alt , vb_level = 'max')
                    sub_blocks.append(blk)
        with self.logger.timer(f'{self.db_src} blocks merging ({len(sub_blocks)})' , silent = len(sub_blocks) <= 1): 
            block = DataBlock.merge(sub_blocks , inplace = True)
        return block

    def iter_keys(self) -> list[str]:
        """Return the list of DB keys to iterate over during loading."""
        if self.db_key is None:
            return []
        elif isinstance(self.db_key , list):
            return self.db_key
        else:
            return [self.db_key]

class FrameLoader(Base.BoundLogger):
    """
    Loader for frame data of db_src , db_key
    example:
        loader = FrameLoader(db_src = 'trade' , db_key = 'day')
        df = loader.load(start = 20250101 , end = 20250331)
    """
    def __init__(
        self , db_src : str , db_key : str , reserved_src : Base.alias.NamesType = None , 
        use_alt : bool = True , * , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.db_src = db_src
        self.db_key = db_key
        self.reserved_src = Base.ensure_name_list(reserved_src)
        self.use_alt = use_alt

        table = DB.DBPath(self.db_src, self.db_key)
        assert table.by_date, f'{table} requires a date-indexed database'
        path = table.parent
        assert path.exists(), f'{path} not exists'

    def __repr__(self):
        return f'{self.__class__.__name__}(db_src={self.db_src},db_key={self.db_key},reserved_src={self.reserved_src},use_alt={self.use_alt})'
        
    def load(self , start : int | None = None , end : int | None = None , **kwargs) -> pd.DataFrame:
        """Load frame data from database"""
        df = DB.loads(self.db_src , self.db_key , start = start , end = end , use_alt = self.use_alt , indent = self.indent , vb_level = self.vb_level , **kwargs)
        return df
    
class FactorLoader(BlockLoader):
    """
    Loader for factor data given factor names
    example:
        loader = FactorLoader(names = ['df_scores_v0'])
        df = loader.load(start = 20250101 , end = 20250331)
    """
    def __init__(
        self , 
        names : Base.alias.NamesType , 
        normalize = False , 
        fill_method : Base.lit.FactorFillNanMethod = 'drop' , * ,
        indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1 ,
        notice_empty : bool = True , **factor_filters
    ):
        super().__init__('factor' , indent = indent , vb_level = vb_level)
        self.names = Base.ensure_name_list(names , [])
        self.normalize = normalize
        self.fill_method : Base.lit.FactorFillNanMethod = fill_method
        self.notice_empty = notice_empty
        self.factor_filters = factor_filters
        
    def load(self , start : int | None = None , end : int | None = None , **kwargs) -> DataBlock:
        """Load factor data , alias for load"""
        factors : list[pd.DataFrame] = []
        from src.res.factor.calculator import FactorCalculator
        with self.logger.timer(f'factor blocks reading [{len(self.names)} factors]'):
            dates = CALENDAR.range(start , end , 'td')
            for calc in FactorCalculator.iter(selected_factors = self.names , **self.factor_filters):
                df = calc.Loads(dates , normalize = self.normalize , fill_method = self.fill_method)
                df = df.rename(columns = {calc.factor_name:'value'}).assign(feature = calc.factor_name)
                factors.append(df)
        if not [fac for fac in factors if not fac.empty]:
            if self.notice_empty:
                self.logger.alert1(f'no factors found for {self.names} within {start} - {end}')
            return DataBlock()
        with self.logger.timer(f'factor blocks merging ({len(factors)} factors)' , silent = len(factors) <= 1): 
            df = pd.concat([fac for fac in factors if not fac.empty])
            df = df.pivot_table('value' , ['secid','date'] , 'feature')
            block = DataBlock.from_pandas(df)
        return block

class FactorCategory1Loader(BlockLoader):
    """
    Loader for factor data given category1
    example:
        loader = FactorCategory1Loader(category1 = 'quality')
        df = loader.load(start = 20250101 , end = 20250331)
    """
    def __init__(
        self , 
        category1 : Base.lit.FactorCategory1 , 
        normalize = False , 
        fill_method : Base.lit.FactorFillNanMethod = 'drop' , * ,
        indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 1 ,
        notice_empty : bool = True , **factor_filters
    ):
        super().__init__('factor' , indent = indent , vb_level = vb_level)
        self.category1 : Base.lit.FactorCategory1 = category1
        self.normalize = normalize
        self.fill_method : Base.lit.FactorFillNanMethod = fill_method
        self.notice_empty = notice_empty
        self.factor_filters = factor_filters
        
    def load(self , start : int | None = None , end : int | None = None , **kwargs) -> DataBlock:
        """Load factor data , alias for load"""
        from src.res.factor.calculator import FactorCalculator
        factors : list[pd.DataFrame] = []
        with self.logger.timer(f'factor blocks reading [{self.category0} , {self.category1}]'):
            dates = CALENDAR.range(start , end , 'td')
            for calc in FactorCalculator.iter(category0 = self.category0 , category1 = self.category1 , **self.factor_filters):
                df = calc.Loads(dates , normalize = self.normalize , fill_method = self.fill_method)
                df = df.rename(columns = {calc.factor_name:'value'}).assign(feature = calc.factor_name)
                factors.append(df)
        factors = [fac for fac in factors if not fac.empty]
        if not factors:
            if self.notice_empty:
                self.logger.alert1(f'no factors found for {self.category0} , {self.category1} within {start} - {end}')
            return DataBlock()
        with self.logger.timer(f'factor blocks merging ({len(factors)} factors)' , silent = len(factors) <= 1): 
            df = pd.concat([fac for fac in factors if not fac.empty])
            df = df.pivot_table('value' , ['secid','date'] , 'feature')
            block = DataBlock.from_pandas(df)
        return block

    @property
    def category0(self) -> str:
        """Get the category0 of the factor"""
        return Const.Factor.STOCK.cat1_to_cat0(self.category1)
