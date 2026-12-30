"""trading port class for the project"""

from __future__ import annotations

import pandas as pd
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import src.data as data
from src.res import factor, portfolio

from src.shared.class_property import class_property
from src.res.services import batch_outputs, services
from src.proj import PATH , CALENDAR , DB , Const , Base , Save , Load , Dates
from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .analysis import TASK_LIST as TASK_LIST

__getattr__, __dir__, _ = lazy_exports(globals(), {'src.res.trading.analysis': ('TASK_LIST',)})

__all__ = [
    'TradingPort', 'TrackingPort', 'BacktestPort', 'TradingPortCategory', 'WeightsType', 'TASK_LIST',
]

TradingPortCategory : TypeAlias = Literal['top' , 'screen' , 'reinforce']
WeightsType : TypeAlias = list[float] | Base.EQUAL | None


@dataclass
class TradingPort(Base.BoundLogger):
    """
    Trading port class for the project.
    """
    name          : str 
    alpha         : str | list[str]
    universe      : str = 'top-500'
    category      : TradingPortCategory = 'top'
    components    : Base.alias.NamesType = None
    weights       : WeightsType = None
    top_num       : int = 50
    freq          : int | Base.lit.FreqUpdate = 1
    init_value    : float = 1e6
    backtest      : bool = False
    test_start    : int = 20190101 # -1 for no backtest
    test_end      : int = -1
    benchmark     : str = 'csi500' # only used for accounting
    exclusion     : str = 'st_bse_lowprice_loser_warnst'
    sorter        : Base.alias.NamesType = None
    screener      : Base.alias.NamesType = None
    screen_ratio  : float = 0.5
    buffer_zone   : float = 0.8
    no_zone       : float = 0.5
    indus_control : float = 0.1

    def __post_init__(self):
        assert isinstance(self.freq , int) or self.freq in ['d' , 'w' , 'm'] , f'str freq must be d, w, or m : {self.freq}'
        self.step = self.freq if isinstance(self.freq , int) else {'d' : 1 , 'w' : 5 , 'm' : 20}[self.freq]

        assert self.step > 0 , 'step must be positive'
        if self.step == 1:
            self.turn_control = 0.1
        elif self.step <= 4:
            self.turn_control = 0.1
        elif self.step <= 10:
            self.turn_control = 0.2
        elif self.step <= 30:
            self.turn_control = 0.5
        else:
            self.turn_control = 1.0

        assert not self.backtest or self.test_start > 0 , f'test_start must be positive when backtest is True: {self.test_start}'
        
        assert self.category in ['top' , 'screen' , 'reinforce'] , f'category must be top or screen or reinforce: {self.category}'
        if self.category == 'screen':
            assert self.sorter is not None , 'sorter must be provided for screen category'
        elif self.category == 'reinforce':
            assert self.screener is not None , 'screener must be provided for reinforce category'
    
        self.test_start = max(self.test_start , 20170101) if self.test_start > 0 else -1
        self.test_end = 20991231 if self.test_end < 0 else self.test_end

        from src.res.portfolio.construction.signals import AlphaComposite

        self.Alpha = AlphaComposite(self.alpha, self.components, self.weights, alpha_source=factor.AlphaComponent)
        self.Universe = portfolio.Universe(self.universe)

        self.new_ports : dict[int , pd.DataFrame] = {}
        self.last_ports : dict[int , pd.DataFrame] = {}
    
    @classmethod
    def load(cls , name : str , * , vb_level : Base.lit.VerbosityLevel | None = None , indent : int | None = None) -> TradingPort:
        """
        Load a trading port from given name.
        """
        if name in TrackingPort.candidate_ports and name in BacktestPort.candidate_ports:
            raise ValueError(f'{name} is both tracking and backtest port, please use distinct name for tracking and backtest ports')
        elif name in TrackingPort.candidate_ports:
            return TrackingPort.load(name , vb_level = vb_level , indent = indent)
        elif name in BacktestPort.candidate_ports:
            return BacktestPort.load(name , vb_level = vb_level , indent = indent)
        else:
            raise ValueError(f'{name} is not in {TrackingPort.candidate_ports.keys()} or {BacktestPort.candidate_ports.keys()}')

    @property
    def result_dir(self) -> Path:
        """
        Result directory for the trading port.
        """
        raise NotImplementedError(f'{self.__class__.__name__} must implement result_dir in subclass')

    @property
    def portfolio_dir(self) -> Path:
        """
        Portfolio directory for the trading port.
        """
        raise NotImplementedError(f'{self.__class__.__name__} must implement portfolio_dir in subclass')

    def build(self , date : int | None = None , reset = False , export = True) -> TradingPort:
        """
        Build the trading port for a given date.
        """
        raise NotImplementedError(f'{self.__class__.__name__} must implement build in subclass')

    def rebuild(self , date : int | None = None , export = True) -> TradingPort:
        """
        Rebuild the trading port for a given date.
        """
        raise NotImplementedError(f'{self.__class__.__name__} must implement rebuild in subclass')
        
    def export_path(self , date : int) -> Path:
        """
        Export path for the trading port.
        """
        return self.portfolio_dir.joinpath(f'{self.name}.{date}.feather')

    @property
    def result_path_account(self) -> Path:
        """
        Result path for the trading port account.
        """
        return self.result_dir.joinpath('account.tar')

    @property
    def result_path_data(self) -> Path:
        """
        Result path for the trading port analytic data.
        """
        return self.result_dir.joinpath(f'{self.name}_analytic_data.xlsx')

    @property
    def result_path_plot(self) -> Path:
        """
        Result path for the trading port analytic plot.
        """
        return self.result_dir.joinpath(f'{self.name}_analytic_plot.pdf')

    @property
    def trading_portfolio_type(self):
        """
        Trading portfolio type for the trading port (tracking or backtest).
        """
        if self.backtest:
            return 'backtest'
        else:
            return 'tracking'
    
    def stored_dates(self , start : int | None = None , end : int | None = None) -> Dates:
        """
        Stored dates for the trading port.
        """
        return DB.flat_dates(self.portfolio_dir, prefix=f'{self.name}.', suffix='.feather').slice(start, end)
    
    def is_first_date(self , date : int) -> bool:
        """
        Check if the given date is the first date of the trading port.
        """
        return self.last_date(date) <= 0

    def last_date(self , date : int) -> int:
        """
        Last date for the trading port before the given date.
        """
        dates = self.stored_dates(end = date - 1)
        return dates.max if len(dates) > 0 else -1
        
    def start_date(self) -> int:
        """
        Start date for the trading port's saved portfolios.
        """
        dates = self.stored_dates()
        return dates.min if len(dates) > 0 else -1
    
    def end_date(self) -> int:
        """
        End date for the trading port's saved portfolios.
        """
        dates = self.stored_dates()
        return dates.max if len(dates) > 0 else -1
    
    def updatable(self , date : int , force = False) -> bool:
        """
        if the given date is updatable.
        """
        if force: 
            return True
        if self.backtest:
            if self.test_end > 0 and date > self.test_end: 
                return False
            if self.test_start > 0 and date < self.test_start:
                return False
        last_date = self.last_date(date)
        if last_date < 0: 
            return True
        else:
            return CALENDAR.td(last_date , self.step) <= date
    
    def load_port(self , date : int) -> pd.DataFrame:
        """
        Load the portfolio for the given date.
        """
        path = self.export_path(date)
        if path.exists():
            return Load.df(path).assign(date = date , name = self.name)
        else:
            return pd.DataFrame()

    def get_last_port(self , date : int , reset = False) -> portfolio.Portfolio:
        """
        Get the last portfolio for the given date.
        """
        if reset:
            self.logger.alert1(f'Reset port for new build! {self.name}')
            port = self.empty_pre_portfolio(date)
        else:
            if date in self.last_ports:
                port = portfolio.Portfolio.from_dataframe(self.last_ports[date])
            else:
                if (last_date := self.last_date(date)) > 0:
                    df = self.load_port(last_date)
                    self.last_ports[last_date] = df
                    port = portfolio.Portfolio.from_dataframe(df)
                else:
                    port = self.empty_pre_portfolio(date)
        assert port.empty or max(port.port_date) < date , f'last port date {max(port.port_date)} should be less than date {date}'
        return port

    def empty_pre_portfolio(self , date : int) -> portfolio.Portfolio:
        """
        Get an empty portfolio for the given date.
        """
        return portfolio.Portfolio.from_ports(portfolio.Port.none_port(CALENDAR.td(date , -1).td , self.name , self.init_value))
 
    def save_port(self , pf : pd.DataFrame , date : int):
        """
        Save the portfolio for the given date.
        """
        path = self.export_path(date)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = pf.loc[:, ['secid', 'weight', 'value']].reset_index(drop=True)
        saved = Save.df(rows , path , prefix = 'Portfolio' ,
                        indent = self.indent + 1 , vb_level = self.vb_level + 2)
        services().saved(path , saved)
    
    def load_portfolio(self , start : int | None = None , end : int | None = None):
        """
        Load the portfolio for the given start and end dates.
        """
        dates = self.stored_dates(start , end)
        df = Load.df({date:self.export_path(date) for date in dates}).assign(name = self.name)
        self.portfolio = portfolio.Portfolio.from_dataframe(df , name = self.name)
    
    def portfolio_account(
        self , 
        start : int = -1 , end : int = 99991231 ,
        analytic = False , attribution = False , 
        trade_engine : Base.lit.TradeEngine = 'yale'
    ) -> portfolio.PortfolioAccount:
        """
        Calculate the portfolio account for the given start and end dates.
        """
        self.load_portfolio(start , end)
        benchmark = portfolio.Benchmark(self.benchmark)
        index = {
            'factor_name' : self.portfolio.name ,
            'benchmark'   : benchmark.name ,
            'strategy'    : f'top{self.top_num}' ,
        }
        with data.delisted_price_grace(7 if self.step == 5 else None):
            self.portfolio.accounting(benchmark , start , end , analytic , attribution , trade_engine = trade_engine ,
                                      with_index = index , resume_path = self.result_path_account , resume_drop_last = True ,
                                      save_after = True , indent = self.indent + 1 , vb_level = self.vb_level + 2)
        return self.portfolio.account

    @batch_outputs()
    def analyze(
        self , start : int | None = None , end : int | None = None , 
        write_down = True , display_all = False , key_fig = 'perf_curve', 
        trade_engine : Base.lit.TradeEngine = 'yale' , **kwargs
    ) -> TradingPort:
        """
        Analyze the portfolio for the given start and end dates.
        """
        start = start if start is not None else -1
        end = end if end is not None else 99991231
        port_dates = self.stored_dates(start , end)
        if len(port_dates) == 0:
            self.logger.alert1(f'No portfolio dates found for {self.name} between {start} and {end} , call build(end_date) first!')
            return self

        self.logger.stdout(f'Analyze Portfolio [{self.name}] at {Dates(port_dates)} start ...' , vb = 1 , idt = 1)
        with self.logger.timer(f'Analyze Portfolio [{self.name}] at {Dates(port_dates)}' , vb = 1 , idt = 1 , enter_vb = 2):
            account_df = self.portfolio_account(start = start , end = end , trade_engine=trade_engine).df
            if len(account_df) <= 1:
                self.logger.stdout(f'Portfolio [{self.name}] just start accounting and has no record' , vb = 1 , idt = 1)
                return self
            
            from .analysis import TASK_LIST

            candidates = {task.task_name():task for task in TASK_LIST}
            self.tasks = {k:v(indent = self.indent + 1, vb_level = self.vb_level + 2, **kwargs) for k,v in candidates.items()}
            for task in self.tasks.values():
                task.calc(account_df) 
                task.plot(show = False)  

            rslts = {k:v.calc_rslt for k,v in self.tasks.items()}
            figs  = {f'{k}@{fig_name}':fig for k,v in self.tasks.items() for fig_name , fig in v.figs.items()}

            if write_down:
                data_saved = Save.dfs(
                    rslts , self.result_path_data , async_save = True ,
                    prefix=f'Portfolio Analysis of {self.name} Datas' , 
                    indent = self.indent + 1 , vb_level = self.vb_level + 2)
                plot_saved = Save.figs(
                    figs   , self.result_path_plot , async_save = True ,
                    prefix=f'Portfolio Analysis of {self.name} Plots' , 
                    indent = self.indent + 1 , vb_level = self.vb_level + 2)
                services().saved(self.result_path_data , data_saved)
                services().saved(self.result_path_plot , plot_saved)

            for name , fig in figs.items():
                if (key_fig and key_fig.lower() in name.lower()) or display_all:
                    self.logger.display(fig , title = f'Figure: {name.title()}:')

            self.analyze_results = rslts
            self.analyze_figs = figs
        return self

class TrackingPort(TradingPort):
    """
    Tracking port class for the project. It is a live portfolio tracked in production (daily rebalance suggestions).
    """
    @class_property
    def candidate_ports() -> dict[str, dict]:
        return Const.TradingPort.tracking_ports
    @classmethod
    def load(cls , name : str , * , vb_level : Base.lit.VerbosityLevel | None = None , indent : int | None = None) -> TrackingPort:
        """
        Load a tracking port from given name.
        """
        if name in cls.candidate_ports:
            kwargs : dict[str , Any] = {'name' : name , **cls.candidate_ports[name]} | {'backtest' : False}
            instance = cls(**kwargs)
            instance.set_vb(vb_level = vb_level , indent = indent)
            return instance
        else:
            raise ValueError(f'{name} is not a valid tracking port , find configs/setting/trading_port.yaml for available tracking ports')

    @property
    def result_dir(self) -> Path:
        return PATH.rslt_trade.joinpath('tracking' , self.name)

    @property
    def portfolio_dir(self) -> Path:
        return PATH.trade_port.joinpath(self.name)
    
    def build(self , date : int | None = None , reset = False , export = True):
        date = CALENDAR.updated(date)
        df = self.build_portfolio(date , reset = reset , export = export , alpha_details = True)
        self.new_ports[date] = df
        return self

    def rebuild(self , date : int | None = None , export = True):
        raise TypeError(f'tracking port cannot rebuild. if you truely want to rebuild a tracking port, manually delete the portfolio folder and run build(end_date) again.')
    
    def build_portfolio(
        self , date : int , reset = False , export = True , last_port = None ,
        alpha_details = False
    ) -> pd.DataFrame:
        """
        Build the tracking portfolio for the given date.
        """
        alpha = self.Alpha.get(date)
        if alpha.empty:
            return pd.DataFrame()
        with data.delisted_price_grace(7 if self.step == 5 else None):
            universe = self.Universe.get(date , self.exclusion)
            if last_port is None:
                last_port = self.get_last_port(date , reset)

            self.logger.stdout(f'Perform portfolio building for {self.name} at {Dates(date)}')
            from src.res.portfolio.construction import PortfolioBuilder

            builder = PortfolioBuilder(
                self.category , alpha , universe , build_on = last_port , alpha_source=factor.AlphaComponent,
                n_best = self.top_num , turn_control = self.turn_control ,
                buffer_zone = self.buffer_zone , no_zone = self.no_zone ,
                indus_control = self.indus_control , sorter = self.sorter , screener = self.screener ,
                screen_ratio = self.screen_ratio , indent = self.indent + 1 , vb_level = self.vb_level + 1
            ).setup()

            pf = builder.build(date).port.to_dataframe()

        if pf.empty: 
            return pf

        if export:
            self.save_port(pf , date)

        # add columns to include alpha and universe
        if True or alpha_details:
            alpha_model = alpha.item()
            pf['alpha'] = alpha_model.alpha_of(pf['secid'].tolist())
            pf['alpha_rank'] = alpha_model.alpha_of(pf['secid'].tolist() , rank = True)
            val_table = data.DATAVENDOR.TRADE.get_val(date).reset_index().set_index('secid')
            val_table['mv_rank'] = val_table['circ_mv'].rank()
            val_table = val_table[['circ_mv' , 'mv_rank']].loc[pf['secid']]
            pf['mv'] = val_table['circ_mv'].values
            pf['mv_rank'] = val_table['mv_rank'].values
            universe_df = self.Universe.get_universe_df(date)
            pf = pf.merge(universe_df , on = ['secid','date'] , how = 'left').drop(columns = ['name' , 'date'] , errors = 'ignore')
            # self.logger.display(pf)
        return pf.assign(name = self.name , date = date)
    
class BacktestPort(TradingPort):
    """
    Backtest port class for the project. It is a portfolio built from historical data (daily rebalance suggestions).
    """
    @class_property
    def candidate_ports() -> dict[str, dict]:
        return Const.TradingPort.backtest_ports
    @classmethod
    def load(cls , name : str , * , vb_level : Base.lit.VerbosityLevel | None = None , indent : int | None = None) -> BacktestPort:
        if name in cls.candidate_ports:
            kwargs : dict[str , Any] = {'name' : name , **cls.candidate_ports[name]} | {'backtest' : True}
            instance = cls(**kwargs)
            instance.set_vb(vb_level = vb_level , indent = indent)
            return instance
        else:
            raise ValueError(f'{name} is not a valid backtest port , find configs/setting/trading_port.yaml for available backtest ports')

    @property
    def result_dir(self) -> Path:
        return PATH.rslt_trade.joinpath('backtest' , self.name)

    @property
    def portfolio_dir(self) -> Path:
        return PATH.rslt_trade.joinpath('backtest' , self.name , 'portfolio')
    
    def build(self , date : int | None = None , reset = False , export = True):
        date = CALENDAR.updated(date)
        df = self.build_backward(date , reset = reset , export = export)
        self.new_ports[date] = df
        return self

    def rebuild(self , date : int | None = None , export = True):
        date = CALENDAR.updated(date)
        self.logger.stdout(f'Rebuild portfolio for {self.name} at {Dates(date)} start ...')
        df = self.build_backward(date , reset = True , export = export)
        self.new_ports[date] = df
        return self
    
    @batch_outputs()
    def build_backward(self , date : int , reset = False , export = True) -> pd.DataFrame:
        """
        Build the backtest portfolio up to the given date from the start date.
        """
        
        assert self.test_start > 0 , 'test_start must be positive'
        test_end = min(date , self.test_end)
        
        if test_end < self.test_start: 
            return pd.DataFrame()
        
        if reset:
            self.logger.alert1(f'Reset {self.trading_portfolio_type.title()} Portfolio [{self.name}] for new build!')
            shutil.rmtree(self.portfolio_dir , ignore_errors = True)
            self.portfolio_dir.mkdir(parents = True , exist_ok = True)
            self.result_path_account.unlink(missing_ok = True)

        date_list = CALENDAR.range(self.test_start , test_end , 'td' , step = self.step)
        date_list = date_list[date_list > self.end_date()]
        if len(date_list) == 0: 
            return pd.DataFrame()
        self.logger.stdout(f'Loading alpha for {self.name} at {Dates(date_list)}')
        alpha = self.Alpha.get(date_list)
        date_list = [day for day in date_list if not alpha.get(day , closest = False).empty]
        if not date_list:
            return pd.DataFrame()
        alpha = alpha.subset(date_list)
        self.logger.stdout(f'Loading universe for {self.name} at {Dates(date_list)}')
        with data.delisted_price_grace(7 if self.step == 5 else None):
            univ_port = self.Universe.get(date_list , self.exclusion)
            last_port = self.get_last_port(date_list[0])
            self.logger.stdout(f'Perform portfolio building for {self.name} at {Dates(date_list)}')
            from src.res.portfolio.construction import PortfolioBuilder

            builder = PortfolioBuilder(self.category , alpha , univ_port , build_on = last_port , alpha_source=factor.AlphaComponent,
                                       n_best = self.top_num , turn_control = self.turn_control ,
                                       buffer_zone = self.buffer_zone , no_zone = self.no_zone ,
                                       indus_control = self.indus_control , sorter = self.sorter , screener = self.screener ,
                                       screen_ratio = self.screen_ratio , indent = self.indent + 1 , vb_level = self.vb_level + 1).setup()

            for date in date_list:
                builder.build(date)
                if export:
                    df = builder.port.to_dataframe()
                    self.save_port(df , date)

        return builder.port.to_dataframe(preserve_cash=True)
