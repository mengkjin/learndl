"""
Top portfolio creator for Factor Model Portfolio
"""
from __future__ import annotations

from src.proj import Const , Base
from src.proj.bases import TestType
from src.res.portfolio.construction.generator.basic import BasicCreatorConfig, BasicPortfolioCreator, _DefaultValue

test_type = TestType.TOP

__all__ = [
    'TopStocksPortfolioCreatorConfig',
    'TopStocksPortfolioCreator',
    'test_type',
]

class TopStocksPortfolioCreatorConfig(BasicCreatorConfig):
    """
    Config for PortfolioGenerator (Top Portfolio Generator)
    kwargs:
        no additioanl kwargs
    """
    slots = ['n_best' , 'screener' , 'screen_ratio' , 'turn_control' , 'buffer_zone' , 'no_zone' , 'indus_control']
    def __init__(
        self ,
        n_best : int | _DefaultValue = _DefaultValue.CONFIG ,
        sorter : Base.SELF = 'self' ,
        **kwargs
    ):
        resolved = Const.Factor.FMP.creator[test_type.value]['n_best'] if isinstance(n_best, _DefaultValue) else n_best
        super().__init__(n_best = resolved , sorter = 'self' , **kwargs)

class TopStocksPortfolioCreator(BasicPortfolioCreator):
    config_type: type[BasicCreatorConfig] = TopStocksPortfolioCreatorConfig

    def setup(self , indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 'max' , **kwargs):
        self.conf = self.config_type.init_from(indent = indent , vb_level = vb_level , **kwargs)
        return self
