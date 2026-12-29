"""Read database keys as DataBlocks or pandas frames."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.data.util import DataBlock
from src.proj import Base, DB
from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.factor.loader.blocks import FactorCategory1Loader, FactorLoader

# Preserve the original entry points without importing research for raw table reads.
__getattr__, __dir__, _ = lazy_exports(globals(), {
    'src.res.factor.loader.blocks': ('FactorLoader', 'FactorCategory1Loader'),
})
__all__ = ['BlockLoader', 'FrameLoader', 'FactorLoader', 'FactorCategory1Loader']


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
