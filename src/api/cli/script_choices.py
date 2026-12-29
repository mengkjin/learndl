"""Resolve dynamic script choices when an interactive caller needs them."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.proj.util.script.param_codec import ChoiceSource

__all__ = ['dynamic_choices', 'comparison_model_choices']


def dynamic_choices(source: ChoiceSource) -> list[str]:
    """Query the same domain data for legacy and current script headers."""
    if source == 'modules':
        from src.res.algo.registry import AVAILABLE_BOOSTS, AVAILABLE_NNS

        return [f'boost/{name}' for name in AVAILABLE_BOOSTS] + [f'nn/{name}' for name in AVAILABLE_NNS]
    if source == 'models':
        from src.res.model.identity.names import available_model_directories

        return available_model_directories()
    if source == 'factors':
        from src.api.pkgs.factor import available_test_factors

        return available_test_factors()
    if source in ('schedules', 'linear_schedules'):
        from src.proj.env.schedules import available_schedules

        if source == 'schedules':
            return available_schedules()
        from src.proj import PATH

        return available_schedules(roots=(PATH.sched_linear,))

    from src.proj import PATH

    if source == 'trackingports':
        directory = PATH.trade_port
    elif source == 'backtestports':
        directory = PATH.rslt_trade / 'backtest'
    else:
        raise ValueError(f'Unknown choice source: {source}')
    return [path.name for path in directory.glob('*') if not path.name.startswith('.')]


def comparison_model_choices() -> list[str]:
    """List selectable models with a detailed alpha report."""
    from src.proj import PATH
    from src.shared.model_report import resolve_report

    return [name for name in dynamic_choices('models')
            if resolve_report(PATH.model / name / 'results').is_file()]
