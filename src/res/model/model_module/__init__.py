"""Legacy application, predictor and utility modules."""
from __future__ import annotations

from typing import TYPE_CHECKING
from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import application as application, module as module, util as util

__getattr__, __dir__, __all__ = lazy_exports(globals(), {}, modules={
    'application': '.application', 'module': '.module', 'util': '.util',
})
