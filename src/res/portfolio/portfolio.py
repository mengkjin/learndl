"""
Multi-date securities portfolios and associated accounting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from copy import deepcopy
from pathlib import Path
from collections.abc import Iterable
from typing import Any, cast

from src.proj import CALENDAR, DB, Const, Base, Save, Load, Dates
from src.data import DataBlock, DATAVENDOR
from src.data.util.prices.adjusted import cached_listing_description, exclude_inactive
from .port import Port

__all__ = ['Portfolio', 'Benchmark']

class Portfolio:
    """
    A portfolio is a collection of ports for multiple days.
    methods:
    .__len__() : return the number of dates
    .__bool__() : return True if the portfolio is not empty
    .__getitem__(date) : return the port for the given date
    .__setitem__(date , port) : set the port for the given date
    .copy() : return a copy of the portfolio
    .empty : return True if the portfolio is empty
    .name : return the lower-case name of the portfolio
    .port_date : return the dates of the ports
    .port_secid : return the secids of the ports
    .random() : generate a random portfolio with 3 random ports
    .weight_block() : generate the weight of the portfolio as a DataBlock
    .append(port , override = False , ignore_name = False) : append a port to the portfolio
    .available_dates() : return the available dates of the portfolio
    .closest_avail_date(date : int = 99991231) : return the closest available date of the portfolio before the given date
    .has(date : int) : return True if the portfolio has the given date
    .get(date : int , closest = False) : return the port for the given date
    .from_dataframe(df : pd.DataFrame , name : str = 'default') : create a portfolio from a dataframe
    .to_dataframe() : convert the portfolio to a dataframe
    .load(path : Base.strPath) : load a portfolio from a path (dataframe)
    .save(path : Base.strPath , overwrite = False , append = True , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 2) : save the portfolio to a path (dataframe)
    .filter_secid(secid : Base.alias.SecidType , exclude = False , inplace = False) : filter the portfolio by secid , if exclude is True, filter out the secid, otherwise filter in the secid
    .filter_dates(dates : Base.alias.DateType , exclude = False , inplace = False) : filter the portfolio by dates , if exclude is True, filter out the dates, otherwise filter in the dates
    .replace(port : Port | Portfolio , inplace = False) : replace the portfolio with the given port or portfolio
    .rename(new_name : str) : rename the portfolio
    .from_ports(*ports : Port , name : str | None = None) : create a portfolio from a list of ports
    .activate_accountant() : activate the accountant for the portfolio
    .accounting(benchmark : Base.alias.SingleBenchmark = None , start : Base.intDate = -1 , end : Base.intDate = 99991231 , analytic = True , attribution = True , * , start_port : Portfolio | None = None , trade_engine : Base.lit.TradeEngine = 'default' , daily = False , cache = False , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1) : account the portfolio
    .save_account(path : Base.strPath , overwrite = False , append = True , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 2) : save the account to a path (a dir containing multiple dataframes)
    .load_account(path : Base.strPath) : load the account from a path (a dir containing multiple dataframes)
    .account : return the account of the portfolio
    .cached_accounts : return the cached accounts of the portfolio
    .activate_conditioner(name : str) : activate the conditioner for the portfolio
    .conditioned_portfolio(name : str) : return the conditioned portfolio
    .conditioned_pf_ret(name : str , plot = False) : return the conditioned portfolio return
    """

    def __init__(self , name : str | None = None) -> None:
        self._name = self.get_object_name(name)
        self.ports : dict[int,Port] = {}
        self.is_default = name is None
        self.weight_block_completed = False
        self._last_port : Port | None = None

    def __len__(self):
        """return the number of dates"""
        return len(self.port_date)
    def __bool__(self):
        """return True if the portfolio is not empty"""
        return len(self) > 0
    def __repr__(self):
        return f'<{self.name}> : {len(self.ports)} ports'
    def __getitem__(self , date):
        """return the port for the given date"""
        return self.get(date)
    def __setitem__(self , date , port):
        """set the port for the given date"""
        assert date == port.date , (date , port.date)
        self.append(port , True)
    def copy(self):
        """return a copy of the portfolio"""
        return deepcopy(self)
    def rescale(self , scale = 1. , inplace = False):
        if not inplace:
            self = self.copy()
        for port in self.ports.values():
            port.rescale(scale , inplace = True)
        return self
    @property
    def empty(self):
        """return True if the portfolio is empty"""
        return len(self) == 0
    @property
    def name(self):
        """return the lower-case name of the portfolio"""
        return self._name.lower()

    @property
    def port_date(self) -> np.ndarray:
        """return the dates of the ports"""
        return np.array(list(self.ports.keys()) , dtype=int)
    @property
    def port_secid(self):
        """return the secids of the ports"""
        return np.unique(np.concatenate([port.secid for port in self.ports.values()])) if self.ports else np.array([] , dtype = int)

    @classmethod
    def random(cls):
        """generate a random portfolio with 3 random ports"""
        rand_ps = cls('rand_port')
        dates = CALENDAR.range(20241201 , 20241207 , 'td')
        for date in dates:
            rand_ps.append(Port.rand_port(date) , override = True)
        return rand_ps

    def weight_block(self):
        """generate the weight of the portfolio as a DataBlock"""
        if not self.weight_block_completed:
            df = pd.concat([pf.df_with_date for pf in self.ports.values()] , axis = 0)
            self.weight = DataBlock.from_pandas(df.set_index(['secid' , 'date']))
            self.weight_block_completed = True
        return self.weight

    def append(self , port : Port , override = False , ignore_name = False):
        """append a port to the portfolio"""
        assert ignore_name or port.name in ['none' , 'empty'] or self.name == port.name , (self.name , port.name)
        assert override or (port.date not in self.ports) , f'port {port.name} {port.date} already exists , portfolio dates: {self.port_date}'
        self.ports[port.date] = port
        self.weight_block_completed = False
        self._last_port = port

    def available_dates(self) -> Dates:
        """return the available dates of the portfolio"""
        return Dates(self.port_date)

    def closest_avail_date(self , date : int = 99991231):
        """return the closest available date of the portfolio before the given date"""
        available_dates = self.available_dates()
        if date in available_dates:
            return date
        tar_dates = available_dates.dates[available_dates.dates < date]
        return max(tar_dates) if len(tar_dates) else -1
    def has(self , date : int):
        """return True if the portfolio has the given date"""
        return date in self.ports
    def get(self , date : int , closest = False , evolve = True):
        """return the port for the given date"""
        port = self.ports.get(date , None)
        if port is None:
            use_date = self.closest_avail_date(date) if closest else date
            port = self.ports.get(use_date , None)
        if port is None:
            return Port.none_port(date , self.name)
        return port.evolve_to_date(date) if evolve else port
    def item(self):
        """return the only port of the portfolio"""
        assert len(self.ports) == 1 , f'expect 1 port , but got {len(self.ports)}'
        return list(self.ports.values())[0]
    @classmethod
    def get_object_name(cls , obj : Any | None = None) -> str:
        """class method to get the name of the object (str , Portfolio , None)"""
        if obj is None:
            return 'none'
        elif isinstance(obj , cls):
            return obj.name
        elif isinstance(obj , str):
            return obj
        else:
            raise TypeError(obj)

    @classmethod
    def from_dataframe(cls , df : pd.DataFrame , name : str | None = None):
        """
        class method to create a portfolio from a dataframe
        df should have columns: name , date , secid , weight , can have value column
        """
        if df.empty:
            return cls(name)
        df = df.reset_index()
        if 'name' not in df.columns:
            assert name is not None , 'name is required when name column is not in dataframe'
            df['name'] = name.lower()
        if 'weight' not in df.columns:
            df['weight'] = 1.0
            df['weight'] = df['weight'] / df.groupby(['name' , 'date'])['weight'].transform('sum')
        assert all(col in df.columns for col in ['name' , 'date' , 'secid' , 'weight']) , \
            f'expect columns: name , date , secid , weight , got {df.columns.tolist()}'
        if 'value' not in df.columns:
            df['value'] = 1
        assert df['name'].str.lower().nunique() == df['name'].nunique() , \
            f'duplicate names in dataframe considering case: {df["name"].unique()}'
        df['name'] = df['name'].str.lower()

        if name is None:
            assert df['name'].nunique() == 1 , f'all ports must have the same name , got multiple names: {df["name"].unique()}'
            name = cast(str , df['name'].iloc[0])
        else:
            df = df.query('name == @name.lower()')

        portfolio = cls(name)
        for date , subdf in df.groupby('date'):
            portfolio.append(Port(subdf , cast(int , date) , name , subdf['value'].iloc[0]))
        return portfolio

    def to_dataframe(self) -> pd.DataFrame:
        """convert the portfolio to a dataframe"""
        if len(self.ports) == 0:
            return pd.DataFrame()
        else:
            df = pd.concat({(port.date , port.value) : port.port for port in self.ports.values()} , axis = 0 , names = ['date' , 'value']).\
                reset_index(['date' , 'value'] , drop=False).reset_index(drop=True).assign(name = self.name)
            return df

    @classmethod
    def load(cls , path : Base.strPath) -> Portfolio:
        """load a portfolio from a path (dataframe)"""
        path = Path(path)
        if path.exists():
            return cls.from_dataframe(Load.df(path))
        else:
            return cls(path.stem)

    def save(self , path : Base.strPath , overwrite = False , append = True , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 2):
        """save the portfolio to a path (dataframe)"""
        if self.empty:
            return
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f'{path} already exists')
        path.parent.mkdir(parents=True, exist_ok=True)
        if append:
            prev_port = Load.df(path)
            if not prev_port.empty:
                prev_port = prev_port.query('date < @self.port_date.min()')
            new_port = self.to_dataframe()
            port = pd.concat([prev_port , new_port], ignore_index=True).sort_values(
                by=['date' , 'secid'], ignore_index=True
            )
        else:
            port = self.to_dataframe()
        # A zero-weight row preserves the date and value of an all-cash rebalance.
        cash = [p.to_dataframe(preserve_cash=True).assign(name=self.name)
                for p in self.ports.values() if p.exists and p.emtpy]
        if cash:
            port = pd.concat([port, *cash], ignore_index=True)
        Save.df(port , path , overwrite = True , prefix = f'Portfolio' , indent = indent , vb_level = vb_level)

    def filter_secid(self , secid : Base.alias.SecidType , exclude = False , inplace = False):
        """filter the portfolio by secid , if exclude is True, filter out the secid, otherwise filter in the secid"""
        secid = Base.ensure_secid(secid)
        if secid is None or self.empty:
            return self
        if not inplace:
            self = self.copy()
        for port in self.ports.values():
            port.filter_secid(secid , exclude)
        return self

    def filter_dates(self , dates : Base.alias.DateType , exclude = False , inplace = False):
        """filter the portfolio by dates , if exclude is True, filter out the dates, otherwise filter in the dates"""
        dates = Base.ensure_date(dates)
        if dates is None or self.empty:
            return self
        if not inplace:
            self = self.copy()
        if exclude:
            self.ports = {date:port for date,port in self.ports.items() if date not in dates}
        else:
            self.ports = {date:port for date,port in self.ports.items() if date in dates}
        return self

    def replace(self , port : Port | Portfolio , inplace = False):
        """replace the portfolio with the given port or portfolio"""
        if not inplace:
            self = self.copy()
        if isinstance(port , Portfolio):
            self.ports = self.ports | port.ports
        else:
            self.ports[port.date] = port
        return self

    def rename(self , new_name : str):
        """rename the portfolio"""
        self._name = new_name
        for port in self.ports.values():
            port.rename(new_name)
        return self

    @classmethod
    def from_ports(cls , *ports : Port , name : str | None = None):
        """create a portfolio from a list of ports"""
        assert ports or name , 'expect at least one port or a name'
        portfolio = cls(name if name else ports[0].name)
        for port in ports:
            portfolio.append(port , override = True , ignore_name = bool(name))
        return portfolio

    @staticmethod
    def resolve_benchmark(value: Base.alias.SingleBenchmark) -> tuple[str, Portfolio]:
        """Resolve optional, named or explicit benchmarks at the portfolio boundary."""
        return Benchmark.get_benchmark_name(value), Benchmark.to_benchmark(value)

    def activate_accountant(self):
        """activate the accountant for the portfolio"""
        from .portfolio_accountant import PortfolioAccountant
        self.accountant = PortfolioAccountant(self)
        return self

    def accounting(
        self ,
        benchmark : Base.alias.SingleBenchmark = None ,
        start : int = -1 , end : int = 99991231 ,
        analytic = True , attribution = True , * ,
        trade_engine : Base.lit.TradeEngine = 'default' ,
        daily = False , cache = False , with_index = None ,
        resume_path : Base.strPath | None = None ,
        resume_end : Base.intDate | None = None , resume_drop_last = True , save_after = True ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1
    ):
        """account the portfolio"""
        if not hasattr(self , 'accountant'):
            self.activate_accountant()
        self.accountant.set_vb(vb_level , indent)
        self.accountant.accounting(
            benchmark , start , end , analytic , attribution ,
            trade_engine = trade_engine , daily = daily , cache = cache , with_index = with_index ,
            resume_path = resume_path , resume_end = resume_end ,
            resume_drop_last = resume_drop_last , save_after = save_after
        )
        return self

    @property
    def account(self):
        """return the account of the portfolio"""
        return self.accountant.account

    @property
    def cached_accounts(self):
        return self.accountant.cached_accounts

    def activate_conditioner(self , name : str):
        from .portfolio_conditioner import BaseConditioner
        if not hasattr(self , 'conditioners'):
            self.conditioners : dict[str , BaseConditioner] = {}
        if name not in self.conditioners.keys():
            conditioner = BaseConditioner.select_conditioner(name)(self)
            self.conditioners[name] = conditioner
        return self

    def conditioned_portfolio(self , name : str):
        assert hasattr(self , 'conditioners') and name in self.conditioners.keys() , (name , self.conditioners.keys())
        return self.conditioners[name].conditioned_portfolio()

    def conditioned_pf_ret(self , name : str , plot = False):
        assert hasattr(self , 'conditioners') and name in self.conditioners.keys() , (name , self.conditioners.keys())
        return self.conditioners[name].conditioned_pf_ret(plot = plot)


class Benchmark(Portfolio):
    """
    orthodox benchmark in AVAIL_BENCHMARK : csi300 , csi500 , csi800 , csi1000
    """
    _instance_dict = {}

    AVAILABLES = Const.Factor.BENCH.availables
    DEFAULTS   = Const.Factor.BENCH.defaults
    TESTS      = Const.Factor.BENCH.tests
    CATEGORIES = Const.Factor.BENCH.categories
    NONE       = Const.Factor.BENCH.none

    def __new__(cls , name : Base.alias.SingleBenchmark , *args , **kwargs):
        name = cls.get_object_name(name)
        if name in cls._instance_dict:
            return cls._instance_dict[name]
        elif name in cls.AVAILABLES + cls.NONE:
            instance = super().__new__(cls , *args , **kwargs)
            cls._instance_dict[name] = instance
            return instance
        else:
            raise ValueError(name , cls.AVAILABLES + cls.NONE)

    def __init__(self , name : Base.alias.SingleBenchmark) -> None:
        if getattr(self , 'ports' , None):
            return # avoid double initialization
        super().__init__(name)
        if name in self.NONE:
            self.benchmark_available_dates = Dates()
        else:
            self.benchmark_available_dates = DB.dates('benchmark' , self.name , use_alt = True)
        self.benchmark_attempted_dates : list[int] = []

    def __call__(self, input : Any):
        if isinstance(input , (DataBlock , pd.DataFrame)):
            return self.factor_mask(input)
        else:
            raise TypeError(input)

    def __bool__(self):
        return self.name not in self.NONE

    def available_dates(self) -> Dates:
        return self.benchmark_available_dates

    def clear(self):
        self.ports = {}
        self.benchmark_attempted_dates.clear()
        return self

    @staticmethod
    def _project_listed(port: Port, date: int) -> Port:
        """Project eligible weights, then reallocate the inactive sleeve at the target date."""
        eligible = exclude_inactive(port.port, date, description=cached_listing_description())
        if len(eligible) == len(port):
            return port.evolve_to_date(date) if date != port.date else port
        result = Port(eligible, port.date, port.name, port.value)
        if date != port.date:
            result.evolve_to_date(date, inplace=True)
        return result.rebalance(port.long_position, port.short_position)

    def get(self, date: int, closest=True, *, write_cache: bool = True):
        if self.name in self.NONE:
            return Port.none_port(date , self.name)
        port = self.ports.get(date , None)
        if port is not None:
            return port
        if not closest:
            return Port.none_port(date , self.name)
        if DB.path('benchmark' , f'{self.name}_projected' , date , use_alt = True).exists():
            port = self._project_listed(Port(DB.load('benchmark', f'{self.name}_projected', date, use_alt=True),
                                          date, self.name), date)
        else:
            use_date = self.closest_avail_date(date)
            if use_date in self.ports:
                port = self._project_listed(self.ports[use_date], date)
            elif use_date in self.available_dates():
                port = Port(DB.load('benchmark' , self.name , use_date , use_alt = True) , use_date , self.name)
                port = self._project_listed(port, use_date)
                if use_date != date:
                    if write_cache:
                        self.append(port)
                    port = self._project_listed(port, date)
                if write_cache:
                    self.benchmark_attempted_dates.append(use_date)
                if write_cache and not port.emtpy:
                    # The weight sort leaves row positions in the index; the portfolio keys are columns.
                    rows = port.to_dataframe().reset_index(drop=True)
                    DB.save(rows, 'benchmark', f'{self.name}_projected', date, vb_level='max')
            else:
                port = Port.none_port(date , self.name)
        assert port.date == date , (port.date , date)
        if write_cache:
            self.append(port)
        return port

    def get_dates(self , dates : Base.intDates):
        dates = Dates(dates).diff(self.benchmark_attempted_dates)
        for d in dates:
            self.get(d , closest = True)

    def sec_num(self , date : Base.intDates):
        dates = Base.ensure_date(date , [])
        if self:
            return np.array([self.get(d).size for d in dates])
        else:
            return np.array([DATAVENDOR.secid(d).size for d in dates])

    def universe(self , secid : np.ndarray , date : np.ndarray):
        assert self , 'No need of calculating universe for none benchmark'
        self.get_dates(date)
        weight = self.weight_block().align_secid_date(secid , date).fillna(0)
        weight.update(values = weight.values > 0 , feature = ['universe'])
        return weight

    def factor_mask(self , factor_val : DataBlock | pd.DataFrame):
        if not self:
            return factor_val
        if isinstance(factor_val , DataBlock):
            factor_val = factor_val.to_dataframe()
        factor_list = factor_val.columns.to_list()
        secid = factor_val.index.get_level_values('secid').unique().to_numpy()
        date  = factor_val.index.get_level_values('date').unique().to_numpy()
        self.get_dates(date)
        if not self.ports:
            return factor_val
        univ  = self.universe(secid , date).to_dataframe()
        factor_val = factor_val.join(univ)
        factor_val.loc[~factor_val['universe'] , factor_list] = np.nan
        factor_val = factor_val.drop(columns=['universe'])
        return factor_val.dropna(how = 'all')

    @classmethod
    def day_port(cls , bm : Port | Portfolio | str | dict | Any , model_date : int , default_config = None) -> Port:
        if bm is None:
            if default_config:
                return cls.day_port(default_config , model_date)
            else:
                return Port.none_port(model_date)
        elif isinstance(bm , Port):
            return bm
        elif isinstance(bm , Benchmark):
            return bm.get(model_date , closest=True)
        elif isinstance(bm , Portfolio):
            if bm.is_default and default_config and not bm.has(model_date):
                port = cls.day_port(default_config , model_date)
                bm.append(port , ignore_name = True)
            else:
                port = bm.get(model_date , closest=True)
            return port
        elif isinstance(bm , str):
            return cls(bm).get(model_date , closest=True)
        elif isinstance(bm , dict):
            name = str({(k if isinstance(k,(Portfolio,Port)) else str(k)):v for k,v in bm.items()})
            for i , (key , value) in enumerate(bm.items()):
                if isinstance(key,Portfolio):
                    sub_bm = key.get(model_date)
                elif isinstance(key,Port):
                    sub_bm = key
                else:
                    sub_bm = cls.day_port(key , model_date)
                port = sub_bm * value if i == 0 else port + sub_bm * value
            assert isinstance(port , Port) , port
            port.with_name(name)
            return port
        else:
            raise TypeError(bm)

    @classmethod
    def to_port(cls , benchmark : Base.alias.SingleBenchmark , date : int , evolve = True) -> Port:
        if benchmark is None:
            return Port.none_port(date)
        elif isinstance(benchmark , str):
            return cls(benchmark).get(date , closest = True)
        elif isinstance(benchmark , Portfolio):
            return benchmark.get(date , closest = True)
        elif isinstance(benchmark , Port):
            port = benchmark
            return port.evolve_to_date(date) if evolve else port.copy()
        elif hasattr(benchmark , 'benchmark') and isinstance(benchmark.benchmark , str):
            return cls(benchmark.benchmark).get(date , closest = True)
        else:
            raise TypeError(benchmark)

    @classmethod
    def to_benchmark(cls , benchmark : Base.alias.SingleBenchmark) -> Portfolio:
        if benchmark is None:
            return cls(None)
        elif isinstance(benchmark , str):
            return cls(benchmark)
        elif isinstance(benchmark , Portfolio):
            return benchmark
        elif isinstance(benchmark , Port):
            return Portfolio.from_ports(benchmark)
        elif hasattr(benchmark , 'benchmark') and isinstance(benchmark.benchmark , str):
            return cls(benchmark.benchmark)
        else:
            raise TypeError(benchmark)

    @classmethod
    def to_benchmarks(cls , benchmarks : Base.alias.MultipleBenchmark) -> list[Portfolio | Any]:
        if benchmarks is None or isinstance(benchmarks , str | Portfolio):
            benchmarks = [benchmarks]
        assert isinstance(benchmarks , Iterable) , benchmarks
        return [cls.to_benchmark(bm) for bm in benchmarks]

    @classmethod
    def get_benchmark_name(cls , benchmark : Base.alias.SingleBenchmark):
        if benchmark is None:
            return 'default'
        elif isinstance(benchmark , (Portfolio , Benchmark , Port)):
            return benchmark.name
        elif isinstance(benchmark , str):
            return benchmark
        elif hasattr(benchmark , 'benchmark') and isinstance(benchmark.benchmark , str):
            return benchmark.benchmark
        else:
            raise ValueError(f'Unknown benchmark type: {type(benchmark)}')

    @classmethod
    def defaults(cls):
        return [cls(bm) for bm in cls.DEFAULTS]

    @classmethod
    def as_category(cls , bm : Any):
        new_bm = np.setdiff1d(bm , cls.CATEGORIES).tolist()
        return pd.Categorical(bm , categories = cls.CATEGORIES + new_bm , ordered=True)

    def accounting(self , **kwargs):
        """Benchmark cannot be accounted"""
        raise NotImplementedError('Benchmark cannot be accounted')
