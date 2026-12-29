"""
Universe class for Factor Model Portfolio
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from src.data import DATAVENDOR , DataBlock 
from src.proj import DB , CALENDAR , Save , Load , Base , Dates
from .portfolio import Portfolio
from .benchmark import Benchmark

__all__ = ['Universe', 'UniverseExclusions']

class Universe:
    """
    Universe for factor model portfolio
    Parameters:
        name : str
        -all : all stocks
        -top<num> : top <num> stocks
        -top-<num> : exclude bottom <num> stocks
        -benchmark : benchmark
        -<benchmark1>+<benchmark2>+... : combination of benchmarks
    """
    _cache_max_length : int = 5
    _cache_universes : dict[str , dict[int , pd.DataFrame]] = {}

    def __init__(self , name : str , exclusion : str = 'st_lowprice_bse_loser_warnst', *, prepared_root=None, prepared_mode='off'):
        if prepared_mode not in ('off', 'auto', 'required'):
            raise ValueError(prepared_mode)
        self.prepared_root = prepared_root
        self.prepared_mode = prepared_mode
        self.name = name
        self.exclusion = exclusion

        if len(self._cache_universes) <= self._cache_max_length and self.name not in self._cache_universes:
            self._cache_universes[self.name] = {}

    def __repr__(self):
        return f'Universe({self.name})'

    @classmethod
    def _combine_caches_with_exclusion(
        cls , dfs : list[pd.DataFrame] , 
        exclusions : str = 'st_lowprice_bse_loser_warnst'
    ) -> pd.DataFrame:
        dfs = [df for df in dfs if df is not None and not df.empty]
        if not dfs:
            return pd.DataFrame(columns = ['date' , 'secid' , 'weight'])
        df = pd.concat(dfs, ignore_index=True)
        requested = set(exclusions.split('_'))
        for exclusion in UniverseExclusions.get_possible_exclusions():
            if exclusion not in requested or exclusion not in df.columns:
                continue
            df = df.query(f'~{exclusion}').reset_index(drop = True)
        df['weight'] = 1.0 / df.groupby('date')['secid'].transform('size')
        df = df.loc[:,['date' , 'secid' , 'weight']]
        return df

    @classmethod
    def _get_cache_portfolio(
        cls , name : str , 
        exclusions : str = 'st_lowprice_bse_loser_warnst'
    ) -> Portfolio:
        if name in cls._cache_universes:
            dfs = [df.assign(date = date) for date , df in cls._cache_universes[name].items()]
            df = cls._combine_caches_with_exclusion(dfs , exclusions = exclusions)
            return Portfolio.from_dataframe(df , name = name)
        else:
            return Portfolio(name)

    def get_universe_df(self , date : int, *, rebuild=False, write_cache=True) -> pd.DataFrame:
        path = DB.path('universe' , self.name , date)
        if rebuild:
            self._cache_universes.get(self.name, {}).pop(date, None)
            UniverseExclusions.clear_date(date)
        if path.exists() and not rebuild:
            df = Load.df(path)
        else:
            if self.name == 'all':
                secid = DATAVENDOR.INFO.get_desc(date).index.unique()
                df = pd.DataFrame({'date' : date , 'secid' : secid})
            elif self.name.startswith('top'):
                secid = DATAVENDOR.INFO.get_desc(date).index
                top_num = int(self.name.split('.')[0].removeprefix('top'))
                df = DATAVENDOR.TRADE.get_val(DATAVENDOR.TRADE.closest_date('val' , date)).sort_values('circ_mv' , ascending=False)
                df = df.query('secid in @secid').iloc[:top_num].loc[:,['secid']].\
                    reset_index().assign(date = date).loc[:,['date' , 'secid']]
            elif self.name in Benchmark.AVAILABLES:
                df = Benchmark(self.name).get(date).to_dataframe().loc[:,['date' , 'secid']]
            elif '+' in self.name:
                dfs = [Benchmark(univ).get(date).to_dataframe().loc[:,['date' , 'secid']] for univ in self.name.split('+')]
                df = pd.concat(dfs, ignore_index=True)
            else:
                raise Exception(f'{self.name} is not a valid benchmark')
 
        old_columns = tuple(df.columns)
        df_new = UniverseExclusions.append_exclusions(df, date, write_cache=write_cache)
        if write_cache and (rebuild or not path.exists() or old_columns != tuple(df_new.columns)):
            Save.df(df_new , path)
        return df
    
    def get(
        self , dates : Base.alias.DateType | Base.ALL = None , 
        exclusions : str = 'st_lowprice_bse_loser_warnst', *, write_cache: bool = True
    ) -> Portfolio:
        if isinstance(dates , str) and dates == 'all':
            dates = Dates(list(self._cache_universes[self.name].keys()))
        else:
            dates = Dates(dates)

        if self.prepared_mode != 'off':
            from .prepared_universe import PreparedUniverse
            if self.prepared_root is None:
                raise ValueError('prepared_root is required')
            try:
                frame = PreparedUniverse(self.prepared_root, self.name).load(dates, exclusions)
            except (OSError, ValueError, KeyError) as exc:
                from .prepared_universe import StaleUniverse
                if isinstance(exc, StaleUniverse):
                    raise
                if self.prepared_mode == 'required':
                    raise
            else:
                frame = self._combine_caches_with_exclusion([frame], exclusions)
                return Portfolio.from_dataframe(frame, name=self.name)
        dfs : list[pd.DataFrame] = []
        for d in dates:
            if write_cache and self.name in self._cache_universes:
                if d not in self._cache_universes[self.name]:
                    self._cache_universes[self.name][d] = self.get_universe_df(d, write_cache=write_cache)
                universe_df = self._cache_universes[self.name][d]
            else:
                universe_df = self.get_universe_df(d, write_cache=write_cache)
            dfs.append(universe_df)
        df = self._combine_caches_with_exclusion(dfs , exclusions = exclusions)
        return Portfolio.from_dataframe(df , name = self.name)

class UniverseExclusions:
    """
    Exclusions for universe
    """
    _possible_exclusions: tuple[str, ...] = ('bse' , 'st' , 'lowprice' , 'loser' , 'warnst')
    _cache_exclusions: dict[str , dict[int , np.ndarray]] = {}
    _block_cache: dict[str , DataBlock] = {}
    @classmethod
    def clear_date(cls, date: int) -> None:
        """Discard derived exclusion flags for a corrected session."""
        for dates in cls._cache_exclusions.values():
            dates.pop(date, None)

    @classmethod
    def get_possible_exclusions(cls) -> list[str]:
        """
        Get the possible exclusions
        """
        return list(cls._possible_exclusions)

    @classmethod
    def append_exclusions(cls , df : pd.DataFrame , date : int, *, write_cache=True) -> pd.DataFrame:
        """
        Get the exclusion list for the given exclusion and date
        """
        assert 'secid' in df.columns or df.empty , f'secid column is required : {df.columns}'
        for exclusion in UniverseExclusions.get_possible_exclusions():
            if exclusion not in df.columns:
                df[exclusion] = df['secid'].isin(UniverseExclusions.get_exclusion_list(exclusion, date, write_cache=write_cache))
        return df

    @classmethod
    def get_exclusion_list(cls , exclusion : str , date : int, *, write_cache=True) -> np.ndarray:
        """
        Get the exclusion list for the given exclusion and date
        """
        assert exclusion in cls._possible_exclusions , f'{exclusion} is not a valid exclusion'
        if exclusion not in cls._cache_exclusions:
            cls._cache_exclusions[exclusion] = {}
        if date not in cls._cache_exclusions[exclusion]:
            if exclusion == 'bse':
                exc = cls.get_bse(date)
            elif exclusion == 'st':
                exc = cls.get_st(date)
            elif exclusion == 'lowprice':
                exc = cls.get_lowprice(date)
            elif exclusion == 'warnst':
                exc = cls.get_warnst(date, write_cache=write_cache)
            else:
                exc = cls.get_loser(date)
            cls._cache_exclusions[exclusion][date] = exc
        return cls._cache_exclusions[exclusion][date]

    @classmethod
    def prepare_warnst(cls, dates, *, refresh=False):
        """Batch the uncached 90-day announcement windows without writing sources.

        Only requested dates with a missing stored warning snapshot are prepared.
        Missing announcement coverage retains the legacy empty-result semantics;
        callers must not interpret this as proof of complete source coverage.
        """
        dates = sorted(set(map(int, dates)))
        cache = cls._cache_exclusions.setdefault('warnst', {})
        needed = [d for d in dates if refresh or (d not in cache and not
                  DB.path('exposure', 'warns_st_and_delist_90', d).exists())]
        if not needed:
            return
        starts = {d: int(CALENDAR.cd(d, -89)) for d in needed}
        days = CALENDAR.range(min(starts.values()), max(needed), 'cd')
        paths = [DB.path('crawler', f'announcement_{ex}', d)
                 for ex in ('bse', 'szse', 'sse') for d in days]
        frame = Load.df(paths, key_column=None)
        if frame.empty:
            for date in needed:
                cache[date] = np.array([], dtype=int)
            return
        matched = frame['title'].str.contains(
            r'可能.*(?:风险警示)|可能.*(?:退市)', regex=True, na=False)
        frame = frame.loc[matched]
        for date in needed:
            window = frame[(frame['date'] >= starts[date]) & (frame['date'] <= date)]
            cache[date] = window['secid'].astype(int).unique()

    @classmethod
    def get_bse(cls , date : int) -> np.ndarray:
        """
        Beijing Stock Exchange
        """
        desc = DATAVENDOR.INFO.get_desc(date)
        if desc.empty:
            return np.array([]) 
        return desc.reset_index().query('exchange_name == "BSE"')['secid'].to_numpy()
    @classmethod
    def get_st(cls , date : int) -> np.ndarray:
        """
        Suspended or ST stocks
        """
        st = DATAVENDOR.INFO.get_data_exclusions(date)
        if st.empty:
            return np.array([])
        return st['secid'].to_numpy()
    @classmethod
    def get_lowprice(cls , date : int) -> np.ndarray:
        """
        Low price stocks (less than 2.0)
        """
        val = DATAVENDOR.TRADE.get_val(date)
        if val.empty:
            return np.array([])
        return val.query('close < 2.0')['secid'].to_numpy()
    @classmethod
    def get_loser(cls , end : int) -> np.ndarray:
        """
        Loser stocks (in the last 50 weeks, never top 5% but at least twice bottom 5%)
        """
        df = DB.load('exposure' , 'week_rank_loser' , end)
        if df.empty:
            return np.array([])
        return df.query('loser')['secid'].to_numpy(int)
    @classmethod
    def get_warnst(cls , date : int , window: int = 90, *, write_cache=True) -> np.ndarray:
        """
        Warnst stocks
        """
        if DB.path('exposure' , f'warns_st_and_delist_{window}' , date).exists():
            df = DB.load('exposure' , f'warns_st_and_delist_{window}' , date)
            return df['secid'].astype(int).unique()
        start_date = CALENDAR.cd(date , -window + 1)
        
        dates = CALENDAR.range(start_date , date , 'cd')
        paths = [path for ex in ['bse','szse','sse'] for path in [DB.path('crawler' , f'announcement_{ex}' , date) for date in dates]]
        df = Load.df(paths , key_column = None)
        if df.empty:
            return np.array([])
        pats = [r"可能.*(?:风险警示)",r"可能.*(?:退市)"]
        cond = pd.concat([df["title"].str.contains(pat, regex=True, na=False) for pat in pats] , axis = 1).any(axis = 1)
        df = df.loc[cond].loc[:,['sec_name','secid','title','date']].sort_values('secid', ignore_index=True)
        if write_cache:
            Save.df(df , DB.path('exposure' , f'warns_st_and_delist_{window}' , date))
        return df['secid'].astype(int).unique()


