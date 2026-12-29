"""
Optimized portfolio creator for factor portfolio optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.proj import MACHINE , Logger , Base
from src.res.portfolio.construction.port_creator import PortCreator, PortCreateResult
from src.res.portfolio import Port

from .interpreter import OptimizedPortfolioInput
from .solver import MosekSolver , CvxpySolver

__all__ = ['OptimizedPortfolioCreatorConfig' , 'OptimizedPortfolioCreator']

@dataclass(slots = True)
class OptimizedPortfolioCreatorConfig:
    prob_type : Base.PortOptimProblem | str = Base.PortOptimProblem.QUADPROG
    engine_type : Base.PortOptimEngine | str = Base.PortOptimEngine.MOSEK
    cvxpy_solver : Base.PortOptimCvxpySolver | str = Base.PortOptimCvxpySolver.MOSEK
    optim_config : str | None = None
    opt_relax : bool = True
    opt_turn  : bool = True
    opt_qobj  : bool = True
    opt_qcon  : bool = True
    opt_short : bool = True

    def __post_init__(self):
        self.prob_type = Base.PortOptimProblem(self.prob_type)
        self.engine_type = Base.PortOptimEngine(self.engine_type)
        self.cvxpy_solver = Base.PortOptimCvxpySolver(self.cvxpy_solver)

    @classmethod
    def init_from(cls , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 3 , **kwargs):
        use_kwargs = {k: v for k, v in kwargs.items() if k in cls.__slots__ and v != cls.__dataclass_fields__[k].default}
        drop_kwargs = {k: v for k, v in kwargs.items() if k not in cls.__slots__}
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

    @property
    def opt_config(self):
        return MACHINE.config.get(f'algo/opt_portfolio/{self.optim_config}') if self.optim_config else {}

    @property
    def opt_cond(self):
        return {'turn' : self.opt_turn , 'qobj' : self.opt_qobj , 'qcon' : self.opt_qcon , 'short' : self.opt_short}

class OptimizedPortfolioCreator(PortCreator):
    def setup(self , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 3 , **kwargs):
        self.conf = OptimizedPortfolioCreatorConfig.init_from(indent = indent , vb_level = vb_level , **kwargs)
        self.opt_input = OptimizedPortfolioInput(self.name , self.conf.opt_config)
        return self

    def parse_input(self):
        self.solver_input = self.opt_input.to_solver_input(self.model_date , self.alpha_model , self.bench_port , self.init_port)
        if self.solver_input is not None:
            self.solver_input = self.solver_input.rescale()
        return self

    def solve(self):
        if self.solver_input is None:
            port = Port.create([], [], date=self.model_date, name=self.name, value=self.value)
            self.create_result = PortCreateResult(port, True)
            return self
        if self.conf.engine_type == 'mosek':
            self.solver = MosekSolver(self.solver_input, self.conf.prob_type)
        elif self.conf.engine_type == 'cvxpy':
            self.solver = CvxpySolver(self.solver_input, self.conf.prob_type , cvxpy_solver = self.conf.cvxpy_solver)
        else:
            raise KeyError(self.conf.engine_type)

        while True:
            w, is_success, status = self.solver.solve(**self.conf.opt_cond)
            if is_success or not self.conf.opt_relax or self.solver_input.relaxable:
                break

        if not is_success and self.conf.opt_relax:
            self.logger.alert1(f'Failed optimization at {self.model_date} , status is {status}, even with relax, use w0 instead.')
            assert self.solver_input.w0 is not None , 'In this failed-with-relax case, w0 must not be None'
            w = self.solver_input.w0

        self._optimized_tuple = w, is_success, status
        port = Port.create(self.opt_input.secid , w , date = self.model_date , name = self.name , value = self.value)
        self.create_result = PortCreateResult(port , is_success , status)
        return self

    def output(self):
        if self.detail_infos and self.solver_input is not None:
            w, is_success, status = self._optimized_tuple
            self.create_result.utility  = self.solver_input.utility(w , self.conf.prob_type , **self.conf.opt_cond)
            self.create_result.accuracy = self.solver_input.accuracy(w)
            if not self.create_result.accuracy and is_success:
                self.logger.alert1(f'Not accurate but assessed as success at {self.model_date} for [{self.opt_input.alpha_model.name}]!')
                self.logger.stdout(self.create_result.accuracy)
            self.create_result.analyze(self.bench_port , self.init_port)
        return self

if __name__ == '__main__':
    from src.res.portfolio.optimizer.optim import OptimizedPortfolioCreator
    config_path = 'custom_opt_config.yaml'

    optim = OptimizedPortfolioCreator('test').setup(config_path = config_path , prob_type='socp')

    s = optim.create(20240606 , detail_infos = True)
    optim.logger.stdout(s)
