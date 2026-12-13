"""
Hierarchy of factor classes, use to get all factor classes or a specific factor class
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path
from collections.abc import Generator, Iterator

from src.proj import PATH , MACHINE , Base
from src.proj.util.functional.parallel import parallel

from .factor_calc import FactorCalculator

__all__ = ['StockFactorHierarchy']

class StockFactorHierarchy(Base.BoundLogger):
    """hierarchy of factor classes"""
    assert PATH.fac_def.exists() , f'{PATH.fac_def} does not exist'
    _instance = None
    pool = FactorCalculator.registry

    def __new__(cls , *args , **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        if getattr(self, '_inited', False):
            return
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.initialize()
        self._inited = True
        
    @classmethod
    def initialize(cls) -> None:
        """initialize the hierarchy of factor classes"""
        FactorCalculator.import_definitions()
        cls.hier : dict[str , list[type[FactorCalculator]]] = {}
        for obj in cls.pool.values():
            if obj.level not in cls.hier: 
                cls.hier[obj.level] = []
            cls.hier[obj.level].append(obj)
    
    def __repr__(self):
        str_level_factors = [','.join(f'{level}({len(factors)})' for level , factors in self.hier.items())]
        return f'StockFactorHierarchy({str_level_factors})'
    
    def __iter__(self):
        """return a generator of factor classes"""
        return self.iter_factors()
    
    def __getitem__(self , key : str):
        """return a list of factor classes in a given level / or a factor class by factor_name"""
        return self.pool[key] if key in self.pool else self.hier[key]

    @classmethod
    def load_factor_table(cls) -> pd.DataFrame:
        """export factor stats to csv"""
        if MACHINE.updatable:
            df = pd.read_csv(PATH.lc_share.joinpath('factor_list.csv'))
        elif PATH.share_folder is not None:
            df = pd.read_csv(PATH.share_folder.joinpath('factor_list.csv'))
        else:
            df = pd.DataFrame()
        return df

    @classmethod
    def factor_table_path(cls) -> Path:
        """return the factor table cache"""
        return PATH.lc_share.joinpath('factor_list.csv')
    
    @classmethod
    def factor_table_paths(cls) -> tuple[Path, ...]:
        """Return the configured local catalog and, if present, its shared copy."""
        local = cls.factor_table_path()
        share = PATH.share_folder
        return (local,) if share is None else tuple(dict.fromkeys((local, share / local.name)))

    @classmethod
    def export_factor_table(cls) -> Base.UpdateFlag:
        """Export the factor catalog to its configured destinations."""
        if MACHINE.updatable:
            df = cls.full_factor_table()
            for path in cls.factor_table_paths():
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)
            return Base.UpdateFlag.SUCCESS
        return Base.UpdateFlag.SKIPPED


    @classmethod
    def full_factor_table(cls) -> pd.DataFrame:
        """export factor stats to csv"""
        df = cls.factor_df().merge(cls.factor_stats(), on = 'factor_name' , how = 'left')
        return df

    @classmethod
    def factor_df(cls , **kwargs) -> pd.DataFrame:
        """
        return a DataFrame of all factors with given attributes
        factor_name : str | None = None
        level : str | None = None 
        file_name : str | None = None
        meta_type : Base.lit.FactorMetaType | None = None
        category0 : str | None = None 
        category1 : str | None = None 
        """
        attr_list = ['meta_type' , 'level' , 'factor_name' , 'init_date' , 'final_date' , 
        'file_name' , 'category0' , 'category1' , 'description' , 'min_date' , 'max_date']
        df_datas = []
        for calc in FactorCalculator.iter(**kwargs): 
            attrs = [getattr(calc , a) for a in attr_list]
            df_datas.append(attrs)
        df = pd.DataFrame(df_datas, columns = pd.Index(attr_list))
        return df

    @classmethod
    def factor_stats(cls , **kwargs) -> pd.DataFrame:
        """
        return a DataFrame of all factors with given attributes
        factor_name : str | None = None
        level : str | None = None 
        file_name : str | None = None
        meta_type : Base.lit.FactorMetaType | None = None
        category0 : str | None = None 
        category1 : str | None = None 
        """
        dfs = []
        for calc in FactorCalculator.iter(**kwargs): 
            daily_stats = calc.daily_stats()
            weekly_stats = calc.weekly_stats()
            if daily_stats.empty and weekly_stats.empty:
                continue
            df = pd.DataFrame({
                'factor_name' : [calc.factor_name],
                **cls.factor_mean_stats(daily_stats , 'daily'),
                **cls.factor_mean_stats(weekly_stats , 'weekly'),
            })
            dfs.append(df)
        return pd.concat(dfs)

    @classmethod
    def factor_mean_stats(cls , stats_df : pd.DataFrame , stats_type : Base.lit.FactorStatsPeriod) -> dict[str , float]:
        """return a DataFrame of all factors with given attributes"""
        if stats_df.empty:
            return {
                f'{stats_type}_ic' : np.nan,
                f'{stats_type}_rankic' : np.nan,
                f'{stats_type}_long' : np.nan,
                f'{stats_type}_short' : np.nan,
            }
        ic = stats_df['ic'].mean()
        rankic = stats_df['rankic'].mean()
        gp = stats_df.filter(like='group@').sort_index(axis = 1 , key = lambda x: x.str.extract(r'group@(\d+)').astype(int)[0])
        gptop = gp.ffill(axis = 1).iloc[:,-1].mean()
        gpmid = gp.mean(axis = 1).mean()
        gpbot = gp.bfill(axis = 1).iloc[:,0].mean()
        stats = {
            f'{stats_type}_ic' : [ic],
            f'{stats_type}_rankic' : rankic,
            f'{stats_type}_long' : gptop - gpmid,
            f'{stats_type}_short' : gpmid - gpbot,
        }
        if stats_type == 'daily':
            stats['coverage'] = stats_df['coverage'].mean()
        return stats

    @classmethod
    def factor_names(cls) -> list[str]:
        """return a list of factor names"""
        return [obj.factor_name for obj in cls().pool.values()]

    @classmethod
    def iter_levels(cls) -> Iterator[str]:
        """return a list of levels"""
        return iter(cls().hier)
    
    @classmethod
    def iter_level_factors(cls , level : str) -> Generator[type[FactorCalculator] , None , None]: 
        """return a list of factor classes in a given level"""
        return (factor for factor in cls().hier[level])

    @classmethod
    def iter_factors(cls , **kwargs) -> Generator[type[FactorCalculator] , None , None]:
        """return a list of factor classes with given attributes"""
        return (factor for level in cls().iter_levels() for factor in cls().iter_level_factors(level))
    
    @classmethod
    def get_factor(cls , factor_name : str) -> type[FactorCalculator]:
        """
        return a factor class by factor_name
        e.g.
        factor_name = 'turn_12m'
        factor_cls = StockFactorHierarchy()[factor_name]
        """
        return cls().pool[factor_name]
    
    def test_calc_all_factors(self , date : int = 20241031 , check_variation = True , check_duplicates = True , 
                              multi_thread = True , ignore_error = True , **kwargs) -> dict[str , pd.Series]:
        """
        test calculation of all factors , if check_duplicates is True , check factors diffs' standard deviation and correlation
        factor_name : str | None = None
        level : str | None = None 
        file_name : str | None = None
        meta_type : Base.lit.FactorMetaType | None = 'stock'
        category0 : str | None = None 
        category1 : str | None = None 
        """
        
        def calculate_factor(obj : FactorCalculator) -> pd.Series:
            factor_value = obj.calc_factor(date)
            if not isinstance(factor_value , pd.Series):
                factor_value = factor_value.iloc[:,0]
            valid_ratio = len(factor_value.dropna()) / len(factor_value)
            if valid_ratio < 0.3: 
                self.logger.stdout(f'{obj.factor_name} calculated , valid_ratio is {valid_ratio :.2%}')
            return factor_value

        kwargs = kwargs
        func_calls = {obj:(calculate_factor , {'obj' : obj}) for obj in FactorCalculator.iter(**kwargs)}
        
        factor_values : dict[str , pd.Series] = \
            parallel(func_calls , method = multi_thread , ignore_error = ignore_error)
        self.calc_factor_values = factor_values

        if check_variation:
            abnormal_vars = {}

            for fn in factor_values.keys():
                std = factor_values[fn].std()
                box = factor_values[fn].quantile([0.01 , 0.99]).diff().dropna().astype(float).item()
                
                if std <= 1e-4 or abs(box) <= 1e-4: 
                    abnormal_vars[fn] = {'std':std , 'box':box}
            if len(abnormal_vars) == 0: 
                self.logger.stdout('no abnormal factor variation')
            else:
                self.logger.stdout(f'abnormal factor variation: {abnormal_vars}')

        if check_duplicates and len(factor_values) <= 100:
            abnormal_diffs = {}
            for fn1 , fn2 in combinations(factor_values.keys() , 2):
                f1 = (factor_values[fn1] - factor_values[fn1].mean()) / factor_values[fn1].std()
                f2 = (factor_values[fn2] - factor_values[fn2].mean()) / factor_values[fn2].std()

                diff = (f1 - f2).fillna(0).abs().std()
                corr = f1.corr(f2)
                if diff <= 0.01 or abs(corr) >= 0.999: 
                    abnormal_diffs[f'{fn1}.{fn2}'] = {'diff_std':diff , 'corr' : corr}
            if len(abnormal_diffs) == 0: 
                self.logger.stdout('no abnormal factor diffs')
            else:
                self.logger.stdout(f'abnormal factor diffs: {abnormal_diffs}')
        return factor_values

    
