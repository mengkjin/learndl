"""Lazy application export used only by the historical FactorCalculator.FullTest method."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.api.pkgs.factor import test_stored_factor as test_stored_factor

__getattr__, __dir__, _exports = lazy_exports(globals(), {'src.api.pkgs.factor': ('test_stored_factor',)})
__all__ = ['test_stored_factor']
