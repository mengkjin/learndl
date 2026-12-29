"""
Optimized portfolio input class for Factor Model Portfolio
"""

from __future__ import annotations
import numpy as np

from copy import deepcopy
from typing import Any
 
from src.proj import Const , Base
from src.data.util.prices.adjusted import rebalance_candidates
from src.res.factor.core import AlphaModel, Amodel
from src.res.portfolio import Port
from src.res.risk.risk_model import RISK_MODEL, Rmodel

from .solver_input import SolverInput
from .parser import (
    parse_config_benchmark , parse_config_board , parse_config_bound ,
    parse_config_component , parse_config_equity , parse_config_induspool ,
    parse_config_industry , parse_config_limitation , parse_config_pool ,
    parse_config_range , parse_config_short , parse_config_style ,
    parse_config_turnover , parse_config_utility
)
from .input_creator import (
    create_input_eq , create_input_benchmark , create_input_initial ,
    create_input_bnd_con , create_input_lin_con , create_input_turn_con ,
    create_input_cov_con ,  create_input_short_con
)

__all__ = ['OptimizedPortfolioInput']

class OptimizedPortfolioInput:
    def __init__(
        self , port_name : str = 'port' , given_config : dict = {} , **kwargs
    ) -> None:
        
        self.portfolio_name  = port_name
        self.update_given_config(given_config)

        self.cfg_equity     = parse_config_equity(self.config)
        self.cfg_benchmark  = parse_config_benchmark(self.config)
        self.cfg_utility    = parse_config_utility(self.config)
        self.cfg_pool       = parse_config_pool(self.config)
        self.cfg_induspool  = parse_config_induspool(self.config)
        self.cfg_range      = parse_config_range(self.config)
        self.cfg_limitation = parse_config_limitation(self.config)
        self.cfg_bound      = parse_config_bound(self.config)
        self.cfg_board      = parse_config_board(self.config)
        self.cfg_industry   = parse_config_industry(self.config)
        self.cfg_style      = parse_config_style(self.config)
        self.cfg_component  = parse_config_component(self.config)
        self.cfg_turnover   = parse_config_turnover(self.config)
        self.cfg_short      = parse_config_short(self.config)

    def update_given_config(self , given_config : dict):
        self.config = deepcopy(Const.Factor.OPTIM.default)
        for key in self.config:
            if not (given := given_config.get(key)): 
                continue
            assert isinstance(self.config[key] , dict) , self.config[key]
            if not isinstance(given , dict):
                assert len(self.config[key]) == 1 , f'If given is not dict, config must be of length 1'
                given = {next(iter(self.config[key])):given}
            self.config[key].update(given)

    def to_solver_input(
        self , model_date : int , alpha_model : AlphaModel | Amodel | Any = None , 
        benchmark : Base.alias.SingleBenchmark = None , init_port : Port | Any = None , * ,
        pool_additional : dict | None = None , **kwargs):

        self.model_date = model_date
        self.risk_model : Rmodel | Any = RISK_MODEL.get_model(model_date)
        self.alpha_model : Amodel | Any = alpha_model.get_model(model_date)
        assert self.risk_model is not None , f'risk_model is None at {model_date}'
        assert self.alpha_model is not None , f'alpha_model is None at {model_date}'
        self.alpha_model = self.alpha_model.pre_process()
        
        self.initial_port = init_port
        self.secid = rebalance_candidates(self.risk_model.universe, model_date)
        if not len(self.secid):
            return None

        self.cfg_pool.set_additional(pool_additional)

        self.benchmark = benchmark
        self.benchmark_port : Port | Any = None
        self.w0 : np.ndarray | Any = None
        self.wb : np.ndarray | Any = None

        self.eq     = create_input_eq(self)
        self.wb     = create_input_benchmark(self)
        self.w0     = create_input_initial(self)

        alpha       = self.alpha_model.alpha_of(self.secid , nan = 0)
        bnd_con     = create_input_bnd_con(self)
        lin_con     = create_input_lin_con(self)
        turn_con    = create_input_turn_con(self)
        cov_con     = create_input_cov_con(self)
        short_con   = create_input_short_con(self)

        solver_input = SolverInput(alpha , lin_con , bnd_con , turn_con , cov_con , short_con , self.w0 , self.wb)
        return solver_input
    
    def analytic(self , port , bench = None , init = None):
        return self.risk_model.analyze(port , bench , init)
    
    @property
    def initial_position(self) -> float | None: 
        return None if self.initial_port is None else self.initial_port.position

    @property
    def initial_value(self) -> float | None: 
        return None if self.initial_port is None else self.initial_port.value