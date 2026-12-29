"""
Basic portfolio utilities for Factor Model Portfolio
"""
from __future__ import annotations

import enum
from typing import ClassVar
import pandas as pd
import numpy as np

from abc import abstractmethod
from functools import cached_property

from src.proj import Const , Logger , Base
from src.data.util.prices.adjusted import rebalance_candidates
from src.res.portfolio import Port
from src.res.core.alpha import AlphaModel, Amodel
from ..signals import AlphaComposite, AlphaScreener, AlphaSource
from ..port_creator import PortCreator, PortCreateResult

__all__ = ['BasicCreatorConfig' , 'BasicPortfolioCreator']

class _DefaultValue(enum.Enum):
    CONFIG = enum.auto()


class BasicCreatorConfig:
    """
    Config for Generator of Basic Portfolio
    """
    default_source: ClassVar[AlphaSource | None] = None
    _source: AlphaSource | None = None

    @property
    def alpha_source(self) -> AlphaSource | None:
        # Historical serialized objects have no instance-level source.
        return type(self).default_source if self._source is None else self._source

    slots = ['n_best' , 'turn_control' , 'buffer_zone' , 'no_zone' , 'indus_control' , 'sorter' , 'screener' , 'screen_ratio']

    def __init__(
        self ,
        sorter : Base.alias.NamesType = None ,
        screener : Base.alias.NamesType = None ,
        n_best : int | _DefaultValue = _DefaultValue.CONFIG ,
        turn_control : float | _DefaultValue = _DefaultValue.CONFIG ,
        buffer_zone : float | _DefaultValue = _DefaultValue.CONFIG ,
        no_zone : float | _DefaultValue = _DefaultValue.CONFIG ,
        indus_control : float | _DefaultValue = _DefaultValue.CONFIG ,
        screen_ratio : float | _DefaultValue = _DefaultValue.CONFIG ,
        alpha_source: AlphaSource | None = None,
        **kwargs
    ):
        self._source = alpha_source
        defaults = Const.Factor.FMP.creator['generator'] if _DefaultValue.CONFIG in (
            n_best, turn_control, buffer_zone, no_zone, indus_control, screen_ratio,
        ) else {}
        self.n_best = defaults['n_best'] if n_best is _DefaultValue.CONFIG else n_best
        self.turn_control = defaults['turn_control'] if turn_control is _DefaultValue.CONFIG else turn_control
        self.buffer_zone = defaults['buffer_zone'] if buffer_zone is _DefaultValue.CONFIG else buffer_zone
        self.no_zone = defaults['no_zone'] if no_zone is _DefaultValue.CONFIG else no_zone
        self.indus_control = defaults['indus_control'] if indus_control is _DefaultValue.CONFIG else indus_control
        self.kwargs = kwargs
        self.sorter : list[str] = Base.ensure_name_list(sorter , []) or ['self']
        self.screener : list[str] = Base.ensure_name_list(screener , [])
        self.screen_ratio : float = defaults['screen_ratio'] if screen_ratio is _DefaultValue.CONFIG else screen_ratio
        assert 'self' in (self.sorter + self.screener) , f'sorter or screener must contain "self" , but got {sorter} and {screener}'

    def __repr__(self):
        return f'{self.__class__.__name__}({", ".join([f"{k}={getattr(self, k)}" for k in self.slots])})'

    @classmethod
    def init_from(cls , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 3 , **kwargs):
        use_kwargs = {k: v for k, v in kwargs.items() if k in (*cls.slots, "alpha_source") and v is not None}
        drop_kwargs = {k: v for k, v in kwargs.items() if k not in (*cls.slots, "alpha_source")}
        if use_kwargs and drop_kwargs:
            kwargs_str = f'used kwargs: {use_kwargs}, dropped kwargs: {drop_kwargs}'
        elif use_kwargs:
            kwargs_str = f'used kwargs: {use_kwargs}'
        elif drop_kwargs:
            kwargs_str = f'dropped kwargs: {drop_kwargs}'
        else:
            kwargs_str = 'no kwargs used'
        Logger.stdout(f'init_from: {kwargs_str}' , indent = indent , vb_level = vb_level)
        return cls(**use_kwargs)

    @cached_property
    def alpha_sorter(self) -> AlphaComposite:
        return AlphaComposite([alpha for alpha in self.sorter if alpha != 'self'], alpha_source=self.alpha_source)
    @cached_property
    def alpha_screener(self) -> AlphaScreener:
        return AlphaScreener([alpha for alpha in self.screener if alpha != 'self'] , ratio=self.screen_ratio, alpha_source=self.alpha_source)

    def get_sorting_alpha(self , model_date : int , alpha_model : AlphaModel | Amodel) -> Amodel:
        alpha_composite = self.alpha_sorter.get(model_date , alpha_model if 'self' in self.sorter else None)
        sorting_alpha = alpha_composite.get_model(model_date)
        if sorting_alpha.empty:
            sorting_alpha = alpha_model.get_model(model_date)
        return sorting_alpha

    @staticmethod
    def rebalance_candidates(universe, model_date):
        return rebalance_candidates(universe, model_date)

    def get_candidate_pool(
        self ,
        model_date : int ,
        alpha_model : AlphaModel | Amodel ,
        bench_port : Port | None = None
    ) -> np.ndarray:
        alpha_model = alpha_model if isinstance(alpha_model , AlphaModel) else alpha_model.to_alpha_model()
        alpha_secid = alpha_model.get(model_date).secid
        universe = bench_port.secid if (bench_port and not bench_port.emtpy) else alpha_secid
        if universe is None:
            universe = alpha_secid
        universe = self.rebalance_candidates(universe, model_date)
        candidates = np.intersect1d(alpha_secid, universe)
        if not len(candidates):
            return candidates
        all_screened = self.alpha_screener.screened_pool(model_date , universe.astype(int) , other_models = alpha_model if 'self' in self.screener else None)
        screened = np.intersect1d(all_screened , candidates)
        secid = np.setdiff1d(candidates , screened)

        return secid

    @property
    def stay_num(self) -> float:
        return (1 - self.turn_control) * self.n_best

    @property
    def indus_slots(self) -> float:
        return self.n_best * self.indus_control

    def generate_top_stock_port(
        self ,
        model_date : int ,
        alpha_model : AlphaModel | Amodel ,
        init_port : Port | None = None,
        bench_port : Port | None = None,
    ) -> pd.DataFrame:
        candidates = self.get_candidate_pool(model_date , alpha_model , bench_port)
        if not len(candidates):
            return pd.DataFrame(columns=['secid', 'weight'])
        sorting_alpha = self.get_sorting_alpha(model_date , alpha_model).align(candidates)
        pool = sorting_alpha.to_dataframe(indus=True , na_indus_as = 'unknown')

        if init_port is None:
            init_port = Port.none_port(model_date)

        pool.loc[:, 'ind_rank']  = pool.groupby('indus')['alpha'].rank(method = 'first' , ascending = False)
        pool.loc[:, 'rankpct']   = pool['alpha'].rank(pct = True , method = 'first' , ascending = True)

        pool = pool.merge(init_port.port , on = 'secid' , how = 'left').sort_values('alpha' , ascending = False)
        pool.loc[:, 'selected'] = pool['weight'].astype(float).fillna(0) > 0
        pool.loc[:, 'buffered'] = (
            (pool['rankpct'] >= self.buffer_zone) + (pool['selected'].cumsum() <= self.stay_num) * (pool['rankpct'] >= self.no_zone))

        stay = pool.query('selected & buffered')

        remain = pool.query('secid not in @stay.secid')
        remain = remain.merge(stay.groupby('indus')['secid'].count().rename('ind_count') , on = 'indus' , how = 'left')
        remain['max_ind_rank'] = self.indus_slots - remain['ind_count'].fillna(0)

        entry = remain.query('ind_rank < max_ind_rank').sort_values('alpha' , ascending = False).head(self.n_best - stay.shape[0])

        df = pd.DataFrame({'secid' : np.union1d(stay['secid'] , entry['secid']) , 'weight' : 1})
        return df

class BasicPortfolioCreator(PortCreator):
    @abstractmethod
    def setup(self , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 3 , **kwargs):
        self.conf = BasicCreatorConfig.init_from(indent = indent , vb_level = vb_level , **kwargs)
        return self

    def parse_input(self):
        return self

    def solve(self):
        df = self.conf.generate_top_stock_port(
            model_date = self.model_date ,
            alpha_model = self.alpha_model ,
            init_port = self.init_port ,
            bench_port = self.bench_port
        )
        port = Port(df , date = self.model_date , name = self.name , value = self.value).rescale()
        self.create_result = PortCreateResult(port , len(df) == self.conf.n_best)

        return self

    def output(self):
        if self.detail_infos:
            self.create_result.analyze(self.bench_port , self.init_port)
        return self
