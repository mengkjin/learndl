"""Portfolio construction from alphas."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .builder import PortfolioBuilder as PortfolioBuilder, PortfolioGroupBuilder as PortfolioGroupBuilder
    from .factory import select_creator as select_creator
    from .fmp_basic import get_port_index as get_port_index, parse_full_name as parse_full_name

# Reading prepared inputs or composing signals does not need the builder stack.
__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.builder': ('PortfolioBuilder', 'PortfolioGroupBuilder'),
        '.factory': ('select_creator',),
        '.fmp_basic': ('get_port_index', 'parse_full_name'),
    },
)
