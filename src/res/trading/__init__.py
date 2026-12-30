"""Trading portfolios and their tracking and backtest managers."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .trading_port import TradingPort as TradingPort, TrackingPort as TrackingPort, BacktestPort as BacktestPort
    from .tracking import TrackingPortfolioManager as TrackingPortfolioManager
    from .backtest import BacktestPortfolioManager as BacktestPortfolioManager

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.trading_port': ('TradingPort', 'TrackingPort', 'BacktestPort'),
    '.tracking': ('TrackingPortfolioManager',),
    '.backtest': ('BacktestPortfolioManager',),
})
